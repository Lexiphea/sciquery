from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.api.similar import find_similar_papers
from sciquery.retrieval.base import RetrievalMode, RetrievedItem
from sciquery.synthesis.chat import deduplicate_corpus_results

router = APIRouter(prefix="/internal/chat-tools", tags=["internal-chat-tools"])
StateDep = Annotated[AppState, Depends(get_state)]
# Fixed neighbour budget for the harness tool; the public endpoint takes ``limit``.
SIMILAR_PAPERS_LIMIT = 8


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
    # The harness contract predates the public endpoint: it names the fused score
    # ``similarity`` and carries no venue, so project instead of passing through.
    papers: list[dict[str, object]] = [
        {
            "paper_id": item.paper_id,
            "similarity": item.score,
            "relation": item.relation,
            "title": item.title,
            "authors": item.authors,
            "year": item.year,
        }
        for item in find_similar_papers(state, request.paper_id, SIMILAR_PAPERS_LIMIT)
    ]
    return {"papers": state.chat_source_registry.register_active(papers)}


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
