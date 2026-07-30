"""Shared "similar papers" fusion used by the public and internal endpoints.

Fuses three independent similarity signals for one paper -- paper-level vector
ANN neighbours, semantic graph edges, and citation edges in both directions --
into a single ranked list. ``GET /papers/{id}/similar`` returns it directly;
``POST /internal/chat-tools/similar-papers`` projects it onto the older key
names the pi harness expects.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from sciquery.api.container import AppState
from sciquery.graph import CITES, SEMANTICALLY_SIMILAR_TO
from sciquery.schemas import SimilarPaperOut, SimilarRelation

# Precedence when several signals point at the same neighbour: the more specific
# signal wins, so an explicit semantic edge outranks a citation edge and a
# citation edge outranks a bare vector neighbour.
_RELATION_PRECEDENCE: dict[SimilarRelation, int] = {
    "vector": 0,
    "cites": 1,
    "cited_by": 1,
    "semantic": 2,
}
# ANN candidates fetched beyond ``limit`` so the paper itself and neighbours that
# also arrive over a graph edge do not eat into the returned slice.
_ANN_OVERFETCH = 3
# Score a citation neighbour ranks at when no vector similarity is available:
# high enough to outrank an unscored semantic edge, below a real ANN hit.
_CITATION_RANK_SCORE = 0.9


def find_similar_papers(state: AppState, paper_id: str, limit: int) -> list[SimilarPaperOut]:
    """Rank the papers most related to ``paper_id``. 404s when it is unknown."""
    if state.metadata_lookup(paper_id) is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    candidates: dict[str, SimilarPaperOut] = {}
    vector = state.index_manager.get_vector("papers", paper_id)
    if vector is not None:
        for neighbor, similarity in state.index_manager.search_papers(
            vector, limit + _ANN_OVERFETCH
        ):
            if neighbor == paper_id:
                continue
            candidates[neighbor] = SimilarPaperOut(
                paper_id=neighbor,
                relation="vector",
                score=round(float(similarity), 6),
            )

    graph = state.active_graph
    if graph is not None and paper_id in graph.graph:
        incident_edges = [
            *graph.graph.out_edges(paper_id, keys=True, data=True),
            *graph.graph.in_edges(paper_id, keys=True, data=True),
        ]
        for source, target, edge_type, attrs in incident_edges:
            neighbor = target if source == paper_id else source
            if neighbor == paper_id:
                continue
            if edge_type == SEMANTICALLY_SIMILAR_TO:
                _merge_candidate(candidates, neighbor, "semantic", _edge_score(attrs))
            elif edge_type == CITES:
                relation: SimilarRelation = "cites" if source == paper_id else "cited_by"
                _merge_candidate(candidates, neighbor, relation, None)

    ranked = sorted(
        candidates.values(),
        key=lambda item: (-_rank_score(item), item.paper_id),
    )[:limit]
    metadata = state.metadata_batch_lookup([item.paper_id for item in ranked])
    return [_hydrated(item, metadata.get(item.paper_id, {})) for item in ranked]


def _merge_candidate(
    candidates: dict[str, SimilarPaperOut],
    paper_id: str,
    relation: SimilarRelation,
    score: float | None,
) -> None:
    existing = candidates.get(paper_id)
    if existing is not None:
        if existing.score is not None:
            score = max(existing.score, score if score is not None else float("-inf"))
        if _RELATION_PRECEDENCE[existing.relation] > _RELATION_PRECEDENCE[relation]:
            relation = existing.relation
    candidates[paper_id] = SimilarPaperOut(
        paper_id=paper_id,
        relation=relation,
        score=round(score, 6) if score is not None else None,
    )


def _edge_score(attrs: dict[str, object]) -> float | None:
    for key in ("score", "weight", "confidence"):
        value = attrs.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def _rank_score(item: SimilarPaperOut) -> float:
    if item.score is not None:
        return item.score
    return _CITATION_RANK_SCORE if item.relation in {"cites", "cited_by"} else 0.0


def _hydrated(item: SimilarPaperOut, metadata: dict[str, Any]) -> SimilarPaperOut:
    authors = metadata.get("authors")
    return item.model_copy(
        update={
            "title": metadata.get("title"),
            "authors": list(authors) if isinstance(authors, list) else [],
            "year": metadata.get("year"),
            "venue": metadata.get("venue"),
        }
    )
