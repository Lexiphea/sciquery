from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sciquery import __version__
from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.api.middleware import MetricsRegistry, RequestLoggingMiddleware
from sciquery.api.routes import evaluate, graph, ingest, papers, search, status
from sciquery.db import init_db
from sciquery.ingestion.pipeline import process_paper_callback, rebuild_ingestion_indexes
from sciquery.ingestion.scheduler import IngestionScheduler
from sciquery.logging import configure_logging


def create_app(state: AppState | None = None) -> FastAPI:
    configure_logging()
    app_state = state or AppState()
    metrics = MetricsRegistry()
    app_state.metrics = metrics  # type: ignore[attr-defined]

    app = FastAPI(title="SciQuery", version=__version__, lifespan=_lifespan(app_state))
    app.state.settings = app_state.settings
    app.state.app_state = app_state
    app.add_middleware(RequestLoggingMiddleware, metrics=metrics)

    @app.exception_handler(ComponentUnavailable)
    async def component_unavailable(
        _request: Request,
        exc: ComponentUnavailable,
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    app.include_router(status.router)
    app.include_router(papers.router)
    app.include_router(search.router)
    app.include_router(graph.router)
    app.include_router(ingest.router)
    app.include_router(evaluate.router)

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    return app


def _lifespan(app_state: AppState):
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_db(app_state.settings)
        task = None
        if app_state.settings.ingestion_scheduler_enabled:
            scheduler = IngestionScheduler(
                session_factory=app_state.session_factory,
                job_runner=app_state.job_runner,
                adapter_resolver=app_state.adapter_for,
                pdf_dir=Path(app_state.settings.data_dir) / "pdfs",
                interval_seconds=app_state.settings.ingestion_scheduler_interval_seconds,
                process_paper=process_paper_callback(app_state),
                after_job=lambda: rebuild_ingestion_indexes(app_state),
            )
            task = asyncio.create_task(scheduler.run_forever())
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    return lifespan

app = create_app()
