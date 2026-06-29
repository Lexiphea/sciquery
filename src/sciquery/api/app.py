"""FastAPI application factory."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sciquery import __version__
from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.api.middleware import MetricsRegistry, RequestLoggingMiddleware
from sciquery.api.routes import evaluate, graph, ingest, papers, search, status
from sciquery.logging import configure_logging


def create_app(state: AppState | None = None) -> FastAPI:
    """Build and configure the SciQuery FastAPI application."""
    configure_logging()
    app_state = state or AppState()
    metrics = MetricsRegistry()
    app_state.metrics = metrics  # type: ignore[attr-defined]

    app = FastAPI(title="SciQuery", version=__version__)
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


app = create_app()
