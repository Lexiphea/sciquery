"""FastAPI application factory."""

from __future__ import annotations

from fastapi import FastAPI

from sciquery import __version__
from sciquery.config import get_settings
from sciquery.logging import configure_logging


def create_app() -> FastAPI:
    """Build and configure the SciQuery FastAPI application.

    Routers for ingestion, search, and synthesis are registered by later waves.
    """
    configure_logging()
    settings = get_settings()

    app = FastAPI(title="SciQuery", version=__version__)
    app.state.settings = settings

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
