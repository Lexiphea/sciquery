from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text

from sciquery import __version__
from sciquery.api.container import AppState
from sciquery.api.middleware import MetricsRegistry
from sciquery.api.routes.deps import get_state

router = APIRouter()
StateDep = Annotated[AppState, Depends(get_state)]


@router.get("/health")
def health(state: StateDep) -> dict[str, object]:
    return _readiness(state)


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    # Liveness: the process is up and serving. No dependency checks.
    return {"status": "ok", "version": __version__}


@router.get("/health/ready")
def health_ready(state: StateDep) -> dict[str, object]:
    # Readiness: dependency/component summary used to gate traffic.
    return _readiness(state)


def _readiness(state: AppState) -> dict[str, object]:
    db_status = "ok"
    try:
        with state.session_factory() as session:
            session.execute(text("select 1"))
    except Exception as exc:  # pragma: no cover - depends on deployment DB state
        db_status = f"error: {exc}"

    indexes = state.index_status()
    graph = state.graph_status()
    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "version": __version__,
        "components": {
            "db": db_status,
            "index": indexes,
            "graph": graph,
        },
    }


@router.get("/metrics")
def metrics(state: StateDep) -> dict[str, object]:
    registry: MetricsRegistry = state.metrics  # type: ignore[attr-defined]
    return {"routes": registry.snapshot()}
