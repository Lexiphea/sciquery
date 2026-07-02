from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from sciquery import __version__
from sciquery.api import router
from sciquery.application import build_demo_services
from sciquery.config import get_settings

REQUESTS = Counter("sciquery_http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("sciquery_http_request_duration_seconds", "HTTP request latency", ["method", "path"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = get_settings()
    app.state.services = build_demo_services()
    yield


app = FastAPI(
    title="SciQuery API",
    version=__version__,
    description="Reference scaffold; see the implementation specifications for normative behavior.",
    lifespan=lifespan,
)


@app.middleware("http")
async def correlation_and_metrics(request: Request, call_next):
    correlation_id = request.headers.get("X-Correlation-ID", str(uuid4()))[:128]
    started = time.perf_counter()
    try:
        response: Response = await call_next(request)
    except Exception:
        REQUESTS.labels(request.method, request.url.path, "500").inc()
        raise
    response.headers["X-Correlation-ID"] = correlation_id
    REQUESTS.labels(request.method, request.url.path, str(response.status_code)).inc()
    LATENCY.labels(request.method, request.url.path).observe(time.perf_counter() - started)
    return response


@app.get("/health/live", include_in_schema=False)
async def live() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/health/ready", include_in_schema=False)
async def ready() -> dict[str, object]:
    return {
        "status": "ready",
        "components": {
            "reference_store": {"status": "ready"},
            "synthesis_fake": {"status": "ready"},
            "postgres": {"status": "disabled", "detail": "not wired in reference mode"},
            "pi_acp": {"status": "disabled", "detail": "use the separate agent gateway"},
        },
    }


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    correlation_id = request.headers.get("X-Correlation-ID", str(uuid4()))[:128]
    return JSONResponse(
        status_code=400,
        media_type="application/problem+json",
        content={
            "type": "about:blank",
            "title": "Validation error",
            "status": 400,
            "detail": str(exc),
            "code": "VALIDATION_ERROR",
            "correlation_id": correlation_id,
            "retryable": False,
        },
    )


app.include_router(router)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
