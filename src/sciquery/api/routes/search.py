from __future__ import annotations

import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.retrieval.base import RetrievalMode, RetrievedItem
from sciquery.schemas import SearchRequest, SynthesizeRequest, SynthesizeResponse

router = APIRouter(tags=["retrieval"])
StateDep = Annotated[AppState, Depends(get_state)]


class SearchApiRequest(SearchRequest):
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    top_k: int | None = Field(default=None, ge=1, le=100)
    filters: dict[str, Any] | None = None
    year_min: int | None = None
    year_max: int | None = None
    max_hops: int = Field(default=2, ge=0, le=5)


class RetrieveRequest(BaseModel):
    query: str
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    top_k: int = Field(default=10, ge=1, le=100)
    expand_citations: bool = True
    max_hops: int = Field(default=2, ge=0, le=5)
    year_min: int | None = None
    year_max: int | None = None
    include_citation_contexts: bool = True


@router.post("/search")
def search(
    request: SearchApiRequest,
    state: StateDep,
) -> dict[str, object]:
    top_k = request.top_k or request.max_results
    mode = _mode(request.retrieval_mode, expand_citations=True)
    items = state.retriever.retrieve(
        request.query,
        mode=mode,
        top_k=top_k,
        filters=_filters(
            request.filters,
            source=request.source,
            year_min=request.year_min,
            year_max=request.year_max,
        ),
        max_hops=request.max_hops,
    )
    return {"query": request.query, "mode": mode, "results": items}


@router.post("/retrieve", response_model=list[RetrievedItem])
def retrieve(
    request: RetrieveRequest,
    state: StateDep,
) -> list[RetrievedItem]:
    return _retrieve_items(state, request)


@router.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(
    request: SynthesizeRequest,
    state: StateDep,
) -> SynthesizeResponse:
    retrieval_start = time.perf_counter()
    items = _retrieve_items(state, request)
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

    synthesis_start = time.perf_counter()
    result = state.synthesizer.synthesize(request.query, items, request.output_format)
    synthesis_ms = (time.perf_counter() - synthesis_start) * 1000

    debug = {
        **result.retrieval_debug,
        "retrieved_count": len(items),
        "mode": str(_mode(request.retrieval_mode, request.expand_citations)),
        "retrieval_ms": round(retrieval_ms, 3),
        "synthesis_ms": round(synthesis_ms, 3),
    }
    return SynthesizeResponse(**result.model_copy(update={"retrieval_debug": debug}).model_dump())


def _retrieve_items(
    state: AppState,
    request: RetrieveRequest | SynthesizeRequest,
) -> list[RetrievedItem]:
    return state.retriever.retrieve(
        request.query,
        mode=_mode(request.retrieval_mode, request.expand_citations),
        top_k=request.top_k,
        filters=_filters(
            None,
            source=None,
            year_min=request.year_min,
            year_max=request.year_max,
        ),
        max_hops=request.max_hops,
    )


def _mode(mode: RetrievalMode, expand_citations: bool) -> RetrievalMode:
    if expand_citations and mode == RetrievalMode.semantic_only:
        return RetrievalMode.graph_expanded
    if not expand_citations and mode in {
        RetrievalMode.citation_only,
        RetrievalMode.graph_expanded,
        RetrievalMode.hybrid,
    }:
        return RetrievalMode.semantic_only
    return mode


def _filters(
    filters: dict[str, Any] | None,
    *,
    source: str | None,
    year_min: int | None,
    year_max: int | None,
) -> dict[str, Any] | None:
    compact = dict(filters or {})
    if source is not None:
        compact["source"] = source
    if year_min is not None:
        compact["year_min"] = year_min
    if year_max is not None:
        compact["year_max"] = year_max
    return compact or None
