from __future__ import annotations

import hashlib
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import SearchRun
from sciquery.retrieval.base import (
    OperatingMode,
    RetrievalMode,
    RetrievalReport,
    RetrievedItem,
    policy_for,
)
from sciquery.schemas import (
    SearchDiagnostics,
    SearchFilters,
    SearchRequest,
    SearchResponse,
    SearchRevisions,
    SynthesizeRequest,
    SynthesizeResponse,
)

router = APIRouter(tags=["retrieval"])
StateDep = Annotated[AppState, Depends(get_state)]

QUERY_MIN_LENGTH = 3
QUERY_MAX_LENGTH = 2000


class SearchApiRequest(SearchRequest):
    query: str = Field(min_length=QUERY_MIN_LENGTH, max_length=QUERY_MAX_LENGTH)
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    mode: OperatingMode = OperatingMode.balanced
    top_k: int | None = Field(default=None, ge=1, le=100)
    filters: SearchFilters | None = None
    expand_citations: bool = True
    year_min: int | None = None
    year_max: int | None = None
    venue: str | None = None
    categories: list[str] | None = None
    max_hops: int = Field(default=2, ge=0, le=5)

    @field_validator("query")
    @classmethod
    def _query_within_bounds(cls, value: str) -> str:
        stripped = value.strip()
        if not (QUERY_MIN_LENGTH <= len(stripped) <= QUERY_MAX_LENGTH):
            msg = f"query must be between {QUERY_MIN_LENGTH} and {QUERY_MAX_LENGTH} characters"
            raise ValueError(msg)
        return value


class RetrieveRequest(BaseModel):
    query: str
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    top_k: int = Field(default=10, ge=1, le=100)
    expand_citations: bool = True
    max_hops: int = Field(default=2, ge=0, le=5)
    year_min: int | None = None
    year_max: int | None = None
    source: str | None = None
    venue: str | None = None
    categories: list[str] | None = None
    include_citation_contexts: bool = True


@router.post("/search", response_model=SearchResponse)
def search(
    request: SearchApiRequest,
    state: StateDep,
) -> SearchResponse:
    top_k = request.top_k or request.max_results
    mode = _mode(request.retrieval_mode, request.expand_citations)
    policy = policy_for(request.mode)
    items, report = state.retriever.retrieve_with_diagnostics(
        request.query,
        mode=mode,
        top_k=top_k,
        filters=_filters(
            request.filters,
            source=request.source,
            year_min=request.year_min,
            year_max=request.year_max,
            venue=request.venue,
            categories=request.categories,
        ),
        max_hops=request.max_hops,
        policy=policy,
    )
    revisions = SearchRevisions(
        embedding_model=getattr(state.embedder, "model_name", None),
        index_revision=_index_revision(state),
    )
    diagnostics = SearchDiagnostics(
        stage_timings_ms=report.stage_timings_ms,
        candidate_counts=report.candidate_counts,
        degradations=report.degradations,
    )
    search_run_id = _persist_search_run(
        state,
        query=request.query,
        operating_mode=str(request.mode),
        retrieval_mode=str(mode),
        top_k=top_k,
        report=report,
        result_count=len(items),
        revisions=revisions,
    )
    return SearchResponse(
        query=request.query,
        mode=str(mode),
        operating_mode=str(request.mode),
        search_run_id=search_run_id,
        diagnostics=diagnostics,
        revisions=revisions,
        results=items,
    )


def _index_revision(state: AppState) -> str | None:
    reader = getattr(state, "_read_index_token", None)
    if callable(reader):
        try:
            return reader()
        except Exception:  # noqa: BLE001 - provenance is best-effort
            return None
    return None


def _persist_search_run(
    state: AppState,
    *,
    query: str,
    operating_mode: str,
    retrieval_mode: str,
    top_k: int,
    report: RetrievalReport,
    result_count: int,
    revisions: SearchRevisions,
) -> str | None:
    run = SearchRun(
        query_hash=hashlib.sha256(query.encode("utf-8")).hexdigest(),
        operating_mode=operating_mode,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        result_count=result_count,
        stage_timings_ms=dict(report.stage_timings_ms),
        diagnostics={
            "candidate_counts": dict(report.candidate_counts),
            "degradations": list(report.degradations),
        },
        embedding_model=revisions.embedding_model,
        index_revision=revisions.index_revision,
    )
    try:
        with state.session_factory() as session:
            session.add(run)
            session.commit()
            return run.search_run_id
    except Exception:  # noqa: BLE001 - never fail a search on provenance write
        return None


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
            source=getattr(request, "source", None),
            year_min=request.year_min,
            year_max=request.year_max,
            venue=getattr(request, "venue", None),
            categories=getattr(request, "categories", None),
        ),
        max_hops=request.max_hops,
    )


def _mode(mode: RetrievalMode, expand_citations: bool) -> RetrievalMode:
    if not expand_citations and mode == RetrievalMode.hybrid:
        return RetrievalMode.ablation_no_graph
    return mode


def _filters(
    filters: SearchFilters | dict[str, Any] | None,
    *,
    source: str | None,
    year_min: int | None,
    year_max: int | None,
    venue: str | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any] | None:
    if isinstance(filters, SearchFilters):
        compact = filters.to_filter_dict()
    else:
        compact = dict(filters or {})
    # Top-level request fields override/augment the structured filter block.
    if source is not None:
        compact["source"] = source
    if year_min is not None:
        compact["year_min"] = year_min
    if year_max is not None:
        compact["year_max"] = year_max
    if venue is not None:
        compact["venue"] = venue
    if categories:
        compact["categories"] = list(categories)
    return compact or None
