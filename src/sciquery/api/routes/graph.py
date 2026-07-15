from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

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


@router.get("/co-citing")
def co_citing(
    *,
    papers: Annotated[str, Query(min_length=1)],
    state: StateDep,
) -> list[dict[str, object]]:
    paper_ids = [paper_id.strip() for paper_id in papers.split(",") if paper_id.strip()]
    graph = state.active_graph
    if graph is None:
        return []
    return [
        {
            "paper_id": paper_id,
            "metadata": state.metadata_lookup(paper_id),
        }
        for paper_id in graph.co_citing_papers(paper_ids)
    ]
