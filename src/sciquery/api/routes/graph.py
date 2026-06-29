from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state

router = APIRouter(prefix="/graph", tags=["graph"])
StateDep = Annotated[AppState, Depends(get_state)]


@router.post("/rebuild")
def rebuild_graph(state: StateDep) -> dict[str, int]:
    graph = state.rebuild_graph()
    return {
        "nodes": graph.graph.number_of_nodes(),
        "edges": graph.graph.number_of_edges(),
    }
