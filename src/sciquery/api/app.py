from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from sciquery import __version__
from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.api.middleware import (
    CORRELATION_ID_HEADER,
    IdempotencyMiddleware,
    MetricsRegistry,
    RequestLoggingMiddleware,
    get_correlation_id,
)
from sciquery.api.routes import (
    chat,
    chat_tools,
    conversations,
    digest,
    evaluate,
    graph,
    highlights,
    ingest,
    notes,
    papers,
    search,
    status,
)
from sciquery.db import init_db
from sciquery.errors import (
    PROBLEM_CONTENT_TYPE,
    SciQueryError,
    code_for_status,
    problem_dict,
)
from sciquery.ingestion.digest import fetch_digest
from sciquery.ingestion.jobs import sweep_stale_jobs
from sciquery.ingestion.pipeline import process_paper_callback, rebuild_ingestion_indexes
from sciquery.ingestion.scheduler import IngestionScheduler
from sciquery.logging import configure_logging
from sciquery.synthesis.llm import normalize_provider_name

logger = logging.getLogger(__name__)

# Routers mounted under both the unversioned legacy paths and the /v1 prefix.
_VERSIONED_ROUTERS = (
    papers,
    highlights,
    notes,
    search,
    graph,
    ingest,
    evaluate,
    chat,
    conversations,
    digest,
)


def create_app(state: AppState | None = None) -> FastAPI:
    configure_logging()
    app_state = state or AppState()
    metrics = MetricsRegistry()
    app_state.metrics = metrics  # type: ignore[attr-defined]

    app = FastAPI(title="SciQuery", version=__version__, lifespan=_lifespan(app_state))
    app.state.settings = app_state.settings
    app.state.app_state = app_state
    # Added inner-first: logging stays the outermost middleware so it binds the
    # correlation id before idempotency replay and records every response.
    app.add_middleware(IdempotencyMiddleware)
    app.add_middleware(RequestLoggingMiddleware, metrics=metrics)

    @app.middleware("http")
    async def revalidate_frontend_assets(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        if request.url.path in ("/", "/static/css/app.css", "/static/js/app.js"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    _register_error_handlers(app)

    # /health and /metrics stay unversioned (operational endpoints). Domain
    # routers are mounted at both the legacy paths and the /v1 prefix so old
    # clients keep working while new clients use the versioned contract.
    app.include_router(status.router)
    app.include_router(chat_tools.router)
    for module in _VERSIONED_ROUTERS:
        app.include_router(module.router)
        app.include_router(module.router, prefix="/v1")

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    return app


def _correlation_id(request: Request) -> str:
    return (
        getattr(request.state, "correlation_id", None) or get_correlation_id() or uuid.uuid4().hex
    )


def _problem_response(
    request: Request,
    code: str,
    *,
    status: int,
    detail: str | None = None,
    retry_after_seconds: int | None = None,
    errors: list[dict[str, object]] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    correlation_id = _correlation_id(request)
    body = problem_dict(
        code,
        status=status,
        correlation_id=correlation_id,
        detail=detail,
        retry_after_seconds=retry_after_seconds,
        errors=errors,
    )
    headers = {CORRELATION_ID_HEADER: correlation_id}
    if retry_after_seconds is not None:
        headers["Retry-After"] = str(retry_after_seconds)
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(
        status_code=status,
        content=body,
        media_type=PROBLEM_CONTENT_TYPE,
        headers=headers,
    )


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ComponentUnavailable)
    async def _component_unavailable(request: Request, exc: ComponentUnavailable) -> JSONResponse:
        # Preserve the historical 503 status while adopting the problem scheme.
        return _problem_response(request, "DEPENDENCY_UNAVAILABLE", status=503, detail=str(exc))

    @app.exception_handler(SciQueryError)
    async def _sciquery_error(request: Request, exc: SciQueryError) -> JSONResponse:
        return _problem_response(
            request,
            exc.code,
            status=exc.spec.status,
            detail=exc.detail,
            retry_after_seconds=exc.retry_after_seconds,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else None
        return _problem_response(
            request,
            code_for_status(exc.status_code),
            status=exc.status_code,
            detail=detail,
            extra_headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "path": ".".join(str(part) for part in err.get("loc", ())),
                "message": err.get("msg", ""),
                "code": err.get("type", ""),
            }
            for err in exc.errors()
        ]
        return _problem_response(
            request,
            "VALIDATION_ERROR",
            status=422,
            detail="Request validation failed",
            errors=errors,
        )


def _digest_runner(app_state: AppState) -> Callable[[], None] | None:
    """The scheduler's digest tick, or None when the digest is off.

    Refilling the review queue ingests nothing, so it is safe to run unattended
    -- but it still takes both ``ingestion_scheduler_enabled`` (which gates the
    scheduler itself) and ``digest_enabled``.
    """
    if not app_state.settings.digest_enabled:
        return None

    def run() -> None:
        fetch_digest(app_state)

    return run


async def _warm_startup(app_state: AppState) -> None:
    started_at = time.perf_counter()
    tasks: list[Awaitable[object]] = [asyncio.to_thread(app_state.warm_retrieval)]
    if app_state.settings.synthesis_nli_enabled:
        tasks.append(asyncio.to_thread(app_state.warm_nli))
    if normalize_provider_name(app_state.settings.llm_provider) == "pi":
        tasks.append(asyncio.to_thread(app_state.warm_llm_provider))
        if app_state.settings.enable_pi_rpc_chat:
            tasks.append(app_state.start_pi_rpc_chat())
    await asyncio.gather(*tasks)
    logger.info(
        "startup_warmup_finished",
        extra={"duration_ms": round((time.perf_counter() - started_at) * 1000, 3)},
    )


def _lifespan(app_state: AppState):
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_db(app_state.settings)
        sweep_stale_jobs(
            app_state.session_factory,
            app_state.settings.ingestion_stale_job_seconds,
        )
        if app_state.settings.startup_warmup_enabled:
            await _warm_startup(app_state)
        task = None
        if app_state.settings.ingestion_scheduler_enabled:
            scheduler = IngestionScheduler(
                session_factory=app_state.session_factory,
                job_runner=app_state.job_runner,
                adapter_resolver=app_state.adapter_for,
                data_dir=Path(app_state.settings.data_dir),
                interval_seconds=app_state.settings.ingestion_scheduler_interval_seconds,
                process_paper=process_paper_callback(app_state),
                after_job=lambda: rebuild_ingestion_indexes(app_state),
                digest_runner=_digest_runner(app_state),
                digest_interval_seconds=app_state.settings.digest_interval_hours * 3600,
            )
            task = asyncio.create_task(scheduler.run_forever())
        try:
            yield
        finally:
            await app_state.close_pi_rpc_chat()
            await app_state.close_llm_provider()
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    return lifespan


app = create_app()
