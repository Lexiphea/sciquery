from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Protocol, runtime_checkable

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.api.sse import SSE_HEADERS, sse_event
from sciquery.errors import ComponentUnavailable, SciQueryError
from sciquery.models import SearchRun, SynthesisJob
from sciquery.retrieval.base import (
    ModePolicy,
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
from sciquery.synthesis.base import SynthesisResult
from sciquery.synthesis.service import Synthesizer

router = APIRouter(tags=["retrieval"])
StateDep = Annotated[AppState, Depends(get_state)]

QUERY_MIN_LENGTH = 3
QUERY_MAX_LENGTH = 2000

# A job left in ``running`` past this window without reaching a terminal state is
# treated as abandoned (e.g. a worker crash) and marked failed when next
# observed by the GET handler -- there is no separate sweeper for synthesis jobs.
SYNTHESIS_STALE_SECONDS = 15 * 60
SYNTHESIS_COMMIT_ATTEMPTS = 3
SYNTHESIS_COMMIT_RETRY_SECONDS = 0.1


@runtime_checkable
class _DiagnosticsRetriever(Protocol):
    def retrieve_with_diagnostics(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
        policy: ModePolicy | None = None,
        include_citation_contexts: bool = True,
    ) -> tuple[list[RetrievedItem], RetrievalReport]: ...


class SearchApiRequest(SearchRequest):
    query: str = Field(min_length=QUERY_MIN_LENGTH, max_length=QUERY_MAX_LENGTH)
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    mode: OperatingMode = OperatingMode.balanced
    top_k: int | None = Field(default=None, ge=1, le=100)
    filters: SearchFilters | None = None
    paper_id: str | None = None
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
    mode: OperatingMode | None = None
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
            paper_id=request.paper_id,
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
            revision = reader()
            return revision if isinstance(revision, str) else None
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
    items, report = _retrieve_items_with_diagnostics(state, request)
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
    search_run_id = _persist_synthesis_search_run(state, request, items, report)

    synthesis_start = time.perf_counter()
    result = _synthesize_with_provenance(state, request, items, search_run_id)
    synthesis_ms = (time.perf_counter() - synthesis_start) * 1000

    payload = _augment_debug(
        result,
        items,
        request,
        retrieval_ms,
        synthesis_ms,
        search_run_id=search_run_id,
    )
    return SynthesizeResponse(**payload.model_dump())


def _augment_debug(
    result: SynthesisResult,
    items: list[RetrievedItem],
    request: SynthesizeRequest,
    retrieval_ms: float,
    synthesis_ms: float,
    *,
    search_run_id: str | None = None,
) -> SynthesisResult:
    debug = {
        **result.retrieval_debug,
        "retrieved_count": len(items),
        "mode": str(_mode(request.retrieval_mode, request.expand_citations)),
        "retrieval_ms": round(retrieval_ms, 3),
        "synthesis_ms": round(synthesis_ms, 3),
    }
    return result.model_copy(update={"retrieval_debug": debug, "search_run_id": search_run_id})


# ---- Async synthesis job resource (FR-031/FR-040) --------------------------
#
# The synchronous /synthesize above is kept as-is for the demo path. The job
# resource is additive: create returns 202 + a job_id, the job runs the exact
# same synthesis code path under a FastAPI BackgroundTask, and the client polls
# GET for status/result. Cancellation is cooperative: a pending job is cancelled
# immediately; a running job is flagged and the runner honours the flag between
# retrieval and the provider call and again before persisting. A provider call
# already in flight cannot be interrupted.


class SynthesisJobOut(BaseModel):
    job_id: str
    status: str
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    failure_code: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None


@router.post("/synthesize/jobs", status_code=202)
def create_synthesis_job(
    request: SynthesizeRequest,
    background_tasks: BackgroundTasks,
    state: StateDep,
) -> dict[str, str]:
    with state.session_factory() as session:
        job = SynthesisJob(
            status="pending",
            query_hash=hashlib.sha256(request.query.encode("utf-8")).hexdigest(),
            query_text=request.query,
            params=request.model_dump(mode="json", exclude={"query"}),
        )
        session.add(job)
        session.commit()
        job_id = job.job_id
    background_tasks.add_task(_run_synthesis_job, state, job_id)
    return {"job_id": job_id}


@router.post("/synthesize/jobs/{job_id}/stream")
def stream_synthesis_job(job_id: str, state: StateDep) -> StreamingResponse:
    initial = get_synthesis_job(job_id, state)

    async def events():
        job = initial
        previous_status: str | None = None
        while True:
            if job.status != previous_status:
                yield sse_event("job", job.model_dump(mode="json"))
                previous_status = job.status
            if job.status not in {"pending", "running"}:
                return
            await asyncio.sleep(0.25)
            job = await asyncio.to_thread(get_synthesis_job, job_id, state)

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.get("/synthesize/jobs/{job_id}", response_model=SynthesisJobOut)
def get_synthesis_job(job_id: str, state: StateDep) -> SynthesisJobOut:
    with state.session_factory() as session:
        job = session.get(SynthesisJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Synthesis job not found")
        # Fail a job stranded in ``running`` (e.g. a crashed worker) when it is
        # first observed stale, so it never appears permanently in-flight.
        if job.status == "running" and _is_stale(job.started_at):
            job.status = "failed"
            job.failure_code = "INTERNAL_ERROR"
            job.error = "Synthesis job abandoned while running; marked stale."
            job.finished_at = _now()
            job.query_text = None
            session.commit()
        return _synthesis_job_out(job)


@router.post("/synthesize/jobs/{job_id}/cancel", response_model=SynthesisJobOut)
def cancel_synthesis_job(job_id: str, state: StateDep) -> SynthesisJobOut:
    with state.session_factory() as session:
        job = session.get(SynthesisJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Synthesis job not found")
        if job.status == "pending":
            # Not started: cancel immediately; the runner refuses non-pending rows.
            job.status = "cancelled"
            job.finished_at = _now()
            job.query_text = None
            session.commit()
        elif job.status == "running":
            # Best-effort: flag it; the runner checks the flag between retrieval
            # and the provider call and before persisting. A provider call in
            # flight cannot be interrupted.
            job.cancel_requested = True
            session.commit()
        # Terminal jobs (completed/failed/cancelled) are left unchanged.
        return _synthesis_job_out(job)


def _run_synthesis_job(state: AppState, job_id: str) -> None:
    with state.session_factory() as session:
        job = session.get(SynthesisJob, job_id)
        if job is None or job.status != "pending":
            # Cancelled while pending, or already claimed: do not run.
            return
        request = SynthesizeRequest(query=job.query_text or "", **(job.params or {}))
        job.status = "running"
        job.started_at = _now()
        session.commit()

    try:
        retrieval_start = time.perf_counter()
        items, report = _retrieve_items_with_diagnostics(state, request)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        search_run_id = _persist_synthesis_search_run(state, request, items, report)

        if _cancel_requested(state, job_id):
            _mark_cancelled(state, job_id)
            return

        synthesis_start = time.perf_counter()
        result = _synthesize_with_provenance(state, request, items, search_run_id)
        synthesis_ms = (time.perf_counter() - synthesis_start) * 1000
        payload = _augment_debug(
            result,
            items,
            request,
            retrieval_ms,
            synthesis_ms,
            search_run_id=search_run_id,
        )
    except Exception as exc:  # noqa: BLE001 - surface as a failed job, not a crash
        _mark_failed(state, job_id, exc)
        return

    def complete(job: SynthesisJob) -> None:
        if job.cancel_requested:
            job.status = "cancelled"
        else:
            job.status = "completed"
            job.result = payload.model_dump(mode="json")
        job.finished_at = _now()
        job.query_text = None

    try:
        _commit_synthesis_job(state, job_id, complete)
    except Exception as exc:  # noqa: BLE001 - persist a terminal failure after retry exhaustion
        _mark_failed(state, job_id, exc)


def _cancel_requested(state: AppState, job_id: str) -> bool:
    with state.session_factory() as session:
        job = session.get(SynthesisJob, job_id)
        return bool(job is not None and job.cancel_requested)


def _commit_synthesis_job(
    state: AppState,
    job_id: str,
    update: Callable[[SynthesisJob], None],
) -> None:
    for attempt in range(SYNTHESIS_COMMIT_ATTEMPTS):
        try:
            with state.session_factory() as session:
                job = session.get(SynthesisJob, job_id)
                if job is None:
                    return
                update(job)
                session.commit()
                return
        except Exception:  # noqa: BLE001 - SQLite lock and disconnect errors are retryable here
            if attempt + 1 == SYNTHESIS_COMMIT_ATTEMPTS:
                raise
            time.sleep(SYNTHESIS_COMMIT_RETRY_SECONDS)


def _mark_cancelled(state: AppState, job_id: str) -> None:
    def cancel(job: SynthesisJob) -> None:
        job.status = "cancelled"
        job.finished_at = _now()
        job.query_text = None

    _commit_synthesis_job(state, job_id, cancel)


def _mark_failed(state: AppState, job_id: str, exc: Exception) -> None:
    def fail(job: SynthesisJob) -> None:
        job.status = "failed"
        job.failure_code = _failure_code(exc)
        job.error = str(exc)
        job.finished_at = _now()
        job.query_text = None

    _commit_synthesis_job(state, job_id, fail)


def _failure_code(exc: Exception) -> str:
    """The stable code the sync /synthesize path would surface for ``exc``."""
    if isinstance(exc, SciQueryError):
        return exc.code
    if isinstance(exc, ComponentUnavailable):
        return "DEPENDENCY_UNAVAILABLE"
    return "INTERNAL_ERROR"


def _synthesis_job_out(job: SynthesisJob) -> SynthesisJobOut:
    return SynthesisJobOut(
        job_id=job.job_id,
        status=job.status,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        failure_code=job.failure_code,
        error=job.error,
        result=job.result,
    )


def _now() -> datetime:
    return datetime.now(UTC)


def _is_stale(started_at: datetime | None) -> bool:
    if started_at is None:
        return False
    # SQLite may return a naive datetime; treat stored timestamps as UTC.
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=UTC)
    return _now() - started_at > timedelta(seconds=SYNTHESIS_STALE_SECONDS)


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
        include_citation_contexts=request.include_citation_contexts,
        **_policy_kwargs(request.mode),
    )


def _retrieve_items_with_diagnostics(
    state: AppState,
    request: SynthesizeRequest,
) -> tuple[list[RetrievedItem], RetrievalReport]:
    retriever = state.retriever
    if not isinstance(retriever, _DiagnosticsRetriever):
        return _retrieve_items(state, request), RetrievalReport()
    return retriever.retrieve_with_diagnostics(
        request.query,
        mode=_mode(request.retrieval_mode, request.expand_citations),
        top_k=request.top_k,
        filters=_filters(
            None,
            source=None,
            year_min=request.year_min,
            year_max=request.year_max,
            venue=request.venue,
            categories=request.categories,
        ),
        max_hops=request.max_hops,
        include_citation_contexts=request.include_citation_contexts,
        **_policy_kwargs(request.mode),
    )


def _persist_synthesis_search_run(
    state: AppState,
    request: SynthesizeRequest,
    items: list[RetrievedItem],
    report: RetrievalReport,
) -> str | None:
    return _persist_search_run(
        state,
        query=request.query,
        operating_mode=str(request.mode) if request.mode is not None else "legacy",
        retrieval_mode=str(_mode(request.retrieval_mode, request.expand_citations)),
        top_k=request.top_k,
        report=report,
        result_count=len(items),
        revisions=SearchRevisions(
            embedding_model=getattr(state.embedder, "model_name", None),
            index_revision=_index_revision(state),
        ),
    )


def _synthesize_with_provenance(
    state: AppState,
    request: SynthesizeRequest,
    items: list[RetrievedItem],
    search_run_id: str | None,
) -> SynthesisResult:
    synthesizer = state.synthesizer
    if isinstance(synthesizer, Synthesizer):
        return synthesizer.synthesize(
            request.query,
            items,
            request.output_format,
            search_run_id=search_run_id,
        )
    return synthesizer.synthesize(request.query, items, request.output_format)


def _policy_kwargs(mode: OperatingMode | None) -> dict[str, ModePolicy]:
    return {"policy": policy_for(mode)} if mode is not None else {}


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
    paper_id: str | None = None,
    venue: str | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any] | None:
    if isinstance(filters, SearchFilters):
        compact = filters.to_filter_dict()
    else:
        compact = dict(filters or {})
    # Top-level request fields override/augment the structured filter block.
    if paper_id is not None:
        compact["paper_id"] = paper_id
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
