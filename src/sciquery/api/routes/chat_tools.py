from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.graph.knowledge_graph import CITES, SEMANTICALLY_SIMILAR_TO
from sciquery.retrieval.base import RetrievalMode, RetrievedItem
from sciquery.synthesis.chat import deduplicate_corpus_results

router = APIRouter(prefix="/internal/chat-tools", tags=["internal-chat-tools"])
StateDep = Annotated[AppState, Depends(get_state)]


class SearchPaperRequest(BaseModel):
    paper_id: str
    query: str
    top_k: int = Field(default=6, ge=1, le=100)


class SearchCorpusRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=100)


class SimilarPapersRequest(BaseModel):
    paper_id: str


@router.post("/search-paper")
def search_paper(
    request: SearchPaperRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    metadata = _require_metadata(state, request.paper_id)
    results = state.retriever.retrieve(
        request.query,
        mode=RetrievalMode.ablation_no_graph,
        top_k=request.top_k,
        filters={"paper_id": request.paper_id},
    )
    passages = [
        _passage_source(result, metadata) for result in results if result.chunk_id is not None
    ]
    passages = state.chat_source_registry.register_active(passages)
    return {"passages": passages}


@router.post("/search-corpus")
def search_corpus(
    request: SearchCorpusRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    results = state.retriever.retrieve(
        request.query,
        mode=RetrievalMode.hybrid,
        top_k=max(request.top_k, 10),
    )
    corpus_results = deduplicate_corpus_results(results)
    metadata = state.metadata_batch_lookup([result.paper_id for result in corpus_results])
    papers = [
        _passage_source(result, metadata.get(result.paper_id, {})) for result in corpus_results
    ]
    papers = state.chat_source_registry.register_active(papers)
    return {"papers": papers}


@router.post("/similar-papers")
def similar_papers(
    request: SimilarPapersRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    _require_metadata(state, request.paper_id)
    candidates: dict[str, dict[str, object]] = {}
    vector = state.index_manager.get_vector("papers", request.paper_id)
    if vector is not None:
        for paper_id, similarity in state.index_manager.search_papers(vector, 11):
            if paper_id == request.paper_id:
                continue
            candidates[paper_id] = {
                "paper_id": paper_id,
                "similarity": round(float(similarity), 6),
                "relation": "vector",
            }

    graph = state.active_graph
    if graph is not None and request.paper_id in graph.graph:
        incident_edges = [
            *graph.graph.out_edges(request.paper_id, keys=True, data=True),
            *graph.graph.in_edges(request.paper_id, keys=True, data=True),
        ]
        for source, target, edge_type, attrs in incident_edges:
            neighbor = target if source == request.paper_id else source
            if neighbor == request.paper_id:
                continue
            if edge_type == SEMANTICALLY_SIMILAR_TO:
                _merge_candidate(candidates, neighbor, "semantic", _edge_score(attrs))
            elif edge_type == CITES:
                relation = "cites" if source == request.paper_id else "cited_by"
                _merge_candidate(candidates, neighbor, relation, None)

    ranked = sorted(
        candidates.values(),
        key=lambda item: (
            -_rank_score(item),
            str(item.get("paper_id")),
        ),
    )[:8]
    metadata = state.metadata_batch_lookup([str(candidate["paper_id"]) for candidate in ranked])
    papers = []
    for candidate in ranked:
        paper = metadata.get(str(candidate["paper_id"]), {})
        authors = paper.get("authors")
        papers.append(
            {
                **candidate,
                "title": paper.get("title"),
                "authors": list(authors) if isinstance(authors, list) else [],
                "year": paper.get("year"),
            }
        )
    papers = state.chat_source_registry.register_active(papers)
    return {"papers": papers}


def _passage_source(result: RetrievedItem, metadata: dict[str, object]) -> dict[str, object]:
    authors = metadata.get("authors")
    return {
        "paper_id": result.paper_id,
        "title": metadata.get("title"),
        "authors": list(authors) if isinstance(authors, list) else [],
        "year": metadata.get("year"),
        "chunk_id": result.chunk_id,
        "text": " ".join(result.text.split())[:1200],
        "score": round(float(result.score), 6),
        "page_start": result.page_start,
        "page_end": result.page_end,
    }


def _require_metadata(state: AppState, paper_id: str) -> dict[str, object]:
    metadata = state.metadata_lookup(paper_id)
    if metadata is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return metadata


def _require_internal_token(state: AppState, supplied: str | None) -> None:
    if supplied is None or not secrets.compare_digest(supplied, state.internal_token):
        raise HTTPException(status_code=403, detail="Forbidden")


def _merge_candidate(
    candidates: dict[str, dict[str, object]],
    paper_id: str,
    relation: str,
    similarity: float | None,
) -> None:
    existing = candidates.get(paper_id, {})
    vector_similarity = existing.get("similarity")
    if isinstance(vector_similarity, int | float):
        similarity = max(float(vector_similarity), similarity or float("-inf"))
    existing_relation = str(existing.get("relation") or "")
    relation_priority = {"vector": 0, "cites": 1, "cited_by": 1, "semantic": 2}
    if relation_priority.get(existing_relation, -1) > relation_priority.get(relation, -1):
        relation = existing_relation
    candidates[paper_id] = {
        "paper_id": paper_id,
        "similarity": round(similarity, 6) if similarity is not None else None,
        "relation": relation,
    }


def _edge_score(attrs: dict[str, object]) -> float | None:
    for key in ("score", "weight", "confidence"):
        value = attrs.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def _rank_score(item: dict[str, object]) -> float:
    similarity = item.get("similarity")
    if isinstance(similarity, int | float):
        return float(similarity)
    return 0.9 if item.get("relation") in {"cites", "cited_by"} else 0.0
