from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.api.routes.deps import get_state
from sciquery.api.sse import SSE_HEADERS, sse_event
from sciquery.embedding import EmbeddingRegistry
from sciquery.embedding.chunker import build_paper_text, chunk_sections
from sciquery.errors import SciQueryError
from sciquery.identifiers import normalize_arxiv, normalize_doi
from sciquery.index import Bm25Index, TfidfKeywordIndex
from sciquery.ingestion import upsert_paper
from sciquery.ingestion._filenames import safe_filename
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.dedup import normalize_title
from sciquery.ingestion.digest import ingest_accepted
from sciquery.ingestion.enrich import can_enrich, enrich_metadata
from sciquery.ingestion.expand import (
    EXPANSION_SOURCE,
    ExpansionAdapter,
    discover_expansion_candidates,
    estimate_expansion,
    run_expansion_job,
)
from sciquery.ingestion.pipeline import (
    group_chunks_by_paper,
    paper_index_text,
    run_existing_source_job,
)
from sciquery.models import Chunk, Citation, IngestionJob, Paper, ScheduledQuery
from sciquery.parsing.base import CitationContext, ParsedPaper, RawReference, Section
from sciquery.parsing.pipeline import record_parser_run
from sciquery.parsing.references import MIN_UNRESOLVED_CITATION_CONFIDENCE, extract_arxiv_id
from sciquery.parsing.resolve import (
    AMBIGUITY_MARGIN,
    CONFIDENCE_ARXIV,
    CONFIDENCE_DOI,
    DISTINCTIVE_TITLE_MIN,
    HEURISTIC_MAX,
    HEURISTIC_MIN,
    RESOLVER_ARXIV,
    RESOLVER_DOI,
    RESOLVER_HEURISTIC,
    TITLE_MATCH_MIN,
    YEAR_TOLERANCE,
    author_overlap,
    title_similarity,
)
from sciquery.parsing.resolve import (
    normalize_title as normalize_reference_title,
)
from sciquery.schemas import JobStatus, PaperMetadata

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingest"])
StateDep = Annotated[AppState, Depends(get_state)]

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
PDF_TYPES = {"application/pdf", "application/x-pdf"}

# The vector namespaces ingestion derives from the corpus. ``notes`` (F14) is
# deliberately absent: it is written on the request path by ``api/notes.py`` from
# rows ingestion never reads, so a rebuild that saved its own copy would push a
# process-local -- and after a fresh load, empty -- snapshot over note vectors it
# never rebuilt, deleting them from disk.
CORPUS_NAMESPACES = ("chunks", "papers", "citation_contexts")
GENERAL_NAMESPACE = "general_papers"


# Reviewed arXiv category allowlist (ARXIV-SOURCE-SPEC.md). Category choice is
# part of research scope and must not be silently expanded.
ARXIV_CATEGORY_ALLOWLIST = frozenset(
    {"cs.AI", "cs.CL", "cs.CV", "cs.IR", "cs.LG", "cs.NE", "cs.RO", "stat.ML"}
)


class SourceIngestRequest(BaseModel):
    source: str
    query: str = ""
    max_results: int = Field(default=20, ge=1, le=200)
    categories: list[str] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None


class ArxivIngestRequest(BaseModel):
    """One arXiv identifier, in any form a reference list writes it."""

    arxiv_id: str


class ExpandRequest(BaseModel):
    """Reference-following expansion controls. Unset caps fall back to settings."""

    max_papers: int | None = Field(default=None, ge=1, le=500)
    min_citation_count: int | None = Field(default=None, ge=1)
    dry_run: bool = False


class JobStatusOut(JobStatus):
    stage: str | None = None
    attempt: int = 0
    failure_code: str | None = None
    retry_eligible: bool = False
    quarantined: bool = False
    cursor: int | None = None


class ScheduledQueryRequest(BaseModel):
    source: str
    query: str
    max_results: int = Field(default=20, ge=1, le=200)
    interval_hours: int = Field(default=24, ge=1)
    enabled: bool = True


class ScheduledQueryOut(BaseModel):
    id: str
    source: str
    query: str
    max_results: int
    interval_hours: int
    last_run_at: datetime | None = None
    enabled: bool
    created_at: datetime


@router.post("/ingest/upload")
def upload_pdf(
    file: Annotated[UploadFile, File()],
    *,
    title: Annotated[str | None, Form()] = None,
    abstract: Annotated[str | None, Form()] = None,
    authors: Annotated[str | None, Form()] = None,
    venue: Annotated[str | None, Form()] = None,
    year: Annotated[int | None, Form()] = None,
    doi: Annotated[str | None, Form()] = None,
    arxiv_id: Annotated[str | None, Form()] = None,
    source: Annotated[str | None, Form()] = "upload",
    state: StateDep,
) -> dict[str, object]:
    content = _validated_upload_bytes(file)
    filename = safe_filename(file.filename or "paper.pdf", default="paper.pdf")
    pdf_hash = state.blob_store.put(content)
    pdf_path = state.blob_store.path_for(pdf_hash)

    parsed = _parse_pdf(
        state,
        pdf_path,
        resolve_references=state.settings.resolve_references_on_upload,
    )
    metadata = _metadata_from_upload(
        parsed,
        filename=file.filename or filename,
        title=title,
        abstract=abstract,
        authors=authors,
        venue=venue,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        source=source,
    )
    metadata = _enrich_upload_metadata(
        state,
        metadata,
        title=title,
        abstract=abstract,
        authors=authors,
        venue=venue,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
    )
    result = process_ingested_paper(
        state,
        metadata,
        pdf_hash=pdf_hash,
        parsed=parsed,
        dedupe_identifiers=(_clean_upload_value(doi), _clean_upload_value(arxiv_id)),
        untrusted_title=_clean_upload_value(title) is None,
    )
    indexing = result["indexing"]
    assert isinstance(indexing, dict)
    indexed = indexing.get("indexed")
    assert isinstance(indexed, bool)
    return {
        "paper_id": result["paper_id"],
        "chunks": result["chunks"],
        "citations": result["citations"],
        "indexed": indexed,
        "indexing": indexing,
    }


@router.post("/ingest/upload/stream")
def upload_pdf_stream(
    file: Annotated[UploadFile, File()],
    *,
    title: Annotated[str | None, Form()] = None,
    abstract: Annotated[str | None, Form()] = None,
    authors: Annotated[str | None, Form()] = None,
    venue: Annotated[str | None, Form()] = None,
    year: Annotated[int | None, Form()] = None,
    doi: Annotated[str | None, Form()] = None,
    arxiv_id: Annotated[str | None, Form()] = None,
    source: Annotated[str | None, Form()] = "upload",
    state: StateDep,
) -> StreamingResponse:
    """Same pipeline as ``/ingest/upload``, reporting each stage over SSE.

    Validation and blob storage run before the response starts so bad uploads
    still get a real HTTP error; failures inside the pipeline become ``error``
    events because the headers are already committed by then.
    """
    content = _validated_upload_bytes(file)
    filename = safe_filename(file.filename or "paper.pdf", default="paper.pdf")
    pdf_hash = state.blob_store.put(content)
    pdf_path = state.blob_store.path_for(pdf_hash)
    upload_filename = file.filename or filename

    def events() -> Iterator[str]:
        try:
            yield sse_event("stage", {"stage": "parsing"})
            parsed = _parse_pdf(
                state,
                pdf_path,
                resolve_references=state.settings.resolve_references_on_upload,
            )
            yield sse_event("stage", {"stage": "metadata"})
            metadata = _metadata_from_upload(
                parsed,
                filename=upload_filename,
                title=title,
                abstract=abstract,
                authors=authors,
                venue=venue,
                year=year,
                doi=doi,
                arxiv_id=arxiv_id,
                source=source,
            )
            if state.settings.enrich_metadata_on_upload and can_enrich(metadata):
                yield sse_event("stage", {"stage": "enriching"})
                metadata = _enrich_upload_metadata(
                    state,
                    metadata,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    venue=venue,
                    year=year,
                    doi=doi,
                    arxiv_id=arxiv_id,
                )
            yield sse_event("stage", {"stage": "storing"})
            result = process_ingested_paper(
                state,
                metadata,
                pdf_hash=pdf_hash,
                parsed=parsed,
                refresh_indexes=False,
                dedupe_identifiers=(_clean_upload_value(doi), _clean_upload_value(arxiv_id)),
                untrusted_title=_clean_upload_value(title) is None,
            )
            paper_id = result["paper_id"]
            assert isinstance(paper_id, str)
            yield sse_event("stage", {"stage": "indexing"})
            indexing = _index_uploaded_chunks(state, paper_id)
            indexed = indexing.get("indexed")
            assert isinstance(indexed, bool)
            yield sse_event(
                "result",
                {
                    "paper_id": paper_id,
                    "chunks": result["chunks"],
                    "citations": result["citations"],
                    "indexed": indexed,
                    "indexing": indexing,
                },
            )
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else "Upload failed"
            yield sse_event("error", {"detail": detail})
        except Exception:
            logger.exception("Streaming upload of %s failed", upload_filename)
            yield sse_event("error", {"detail": "Ingestion failed while processing the PDF"})

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


def _validated_upload_bytes(file: UploadFile) -> bytes:
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in PDF_TYPES:
        raise HTTPException(status_code=422, detail="Uploaded file must be a PDF")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 50MB size limit")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail="Uploaded file does not have a PDF header")
    return content


def process_ingested_paper(
    state: AppState,
    metadata: PaperMetadata,
    *,
    pdf_hash: str | None = None,
    parsed: ParsedPaper | None = None,
    refresh_indexes: bool = True,
    dedupe_identifiers: tuple[str | None, str | None] | None = None,
    untrusted_title: bool = False,
) -> dict[str, object]:
    pdf_path = (
        state.blob_store.path_for(pdf_hash)
        if pdf_hash is not None and state.blob_store.exists(pdf_hash)
        else None
    )
    parsed_paper = parsed or (_parse_pdf(state, pdf_path) if pdf_path is not None else None)
    if parsed_paper is None:
        parsed_paper = _metadata_only_parsed(metadata)

    with state.session_factory() as session:
        paper = upsert_paper(
            session,
            metadata,
            pdf_hash=pdf_hash,
            dedupe_identifiers=dedupe_identifiers,
            untrusted_title=untrusted_title,
        )
        paper.language = parsed_paper.language
        paper.metadata_confidence = parsed_paper.parse_confidence or paper.metadata_confidence
        session.flush()
        if pdf_path is not None and parsed_paper.sections:
            record_parser_run(session, pdf_path, parsed_paper, paper.paper_id)
        session.execute(delete(Chunk).where(Chunk.paper_id == paper.paper_id))
        session.execute(delete(Citation).where(Citation.citing_paper_id == paper.paper_id))
        chunk_rows = _chunk_rows(parsed_paper, paper.paper_id, state)
        session.add_all(chunk_rows)
        session.flush()
        _store_citations(session, paper.paper_id, parsed_paper)
        session.commit()
        paper_id = paper.paper_id
        chunk_count = len(chunk_rows)
        citation_count = len(parsed_paper.references)

    indexing = _index_uploaded_chunks(state, paper_id) if refresh_indexes else {"indexed": False}
    return {
        "paper_id": paper_id,
        "chunks": chunk_count,
        "citations": citation_count,
        "indexing": indexing,
    }


def _parse_pdf(
    state: AppState,
    pdf_path: Path,
    *,
    resolve_references: bool = True,
) -> ParsedPaper:
    return state.parse_pdf(pdf_path, resolve_references=resolve_references)


def _metadata_only_parsed(metadata: PaperMetadata) -> ParsedPaper:
    text = build_paper_text(metadata.title, metadata.abstract, [])
    return ParsedPaper(sections=[Section(name="Metadata", text=text)])


def _chunk_rows(parsed: ParsedPaper, paper_id: str, state: AppState) -> list[Chunk]:
    if len(parsed.sections) == 1 and parsed.sections[0].name == "Metadata":
        text = parsed.sections[0].text
        return [
            Chunk(
                paper_id=paper_id,
                section_name="Metadata",
                chunk_index=0,
                text=text,
                token_count=len(text.split()),
            )
        ]
    return [
        Chunk(**chunk)
        for chunk in chunk_sections(
            parsed.sections,
            paper_id,
            state.settings.chunk_size_tokens,
            state.settings.chunk_overlap_tokens,
        )
    ]


@router.post("/ingest/source")
def ingest_source(
    request: SourceIngestRequest,
    background_tasks: BackgroundTasks,
    state: StateDep,
) -> dict[str, str]:
    try:
        adapter = state.adapter_for(request.source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    query = _compose_source_query(request)
    job_id = _create_ingestion_job(state, adapter.source_name, query, request.max_results)
    _enqueue_source_job(state, adapter, request.source, job_id, background_tasks)
    return {"job_id": job_id}


@router.post("/ingest/arxiv")
def ingest_arxiv_id(request: ArxivIngestRequest, state: StateDep) -> dict[str, object]:
    """Ingest a single arXiv paper by id and return it, synchronously.

    ``/ingest/source`` is the wrong shape for this: it enqueues a background
    *query* and hands back a job id, so a caller wanting one known paper would
    have to poll and then guess which of the results is theirs. This runs the
    same machinery the digest accept runs -- ``ingest_accepted``, i.e. the
    shared job runner against an ``id:`` query, so the arXiv throttle, retry
    taxonomy, PDF validation, parsing and incremental indexing all apply -- and
    blocks until there is a paper id to return.

    Idempotent: a paper the library already holds is returned as it stands,
    without a fetch, so a double click cannot ingest twice. Like the accept,
    failure is read off the *job*, never off the presence of a ``Paper`` row,
    and is reported honestly as a 502 rather than a paper id the caller cannot
    open.
    """
    extracted = extract_arxiv_id(request.arxiv_id.strip())
    arxiv_id = normalize_arxiv(extracted) if extracted else None
    if arxiv_id is None:
        raise HTTPException(status_code=422, detail="Not a usable arXiv id")

    with state.session_factory() as session:
        existing = session.scalar(select(Paper.paper_id).where(Paper.arxiv_id_key == arxiv_id))
    if existing is not None:
        return {"paper_id": existing, "arxiv_id": arxiv_id, "created": False}

    paper_id = ingest_accepted(state, arxiv_id)
    if paper_id is None:
        raise HTTPException(
            status_code=502,
            detail="Fetching this paper from arXiv failed; nothing was added.",
        )
    return {"paper_id": paper_id, "arxiv_id": arxiv_id, "created": True}


@router.post("/ingest/expand")
def ingest_expand(
    request: ExpandRequest,
    background_tasks: BackgroundTasks,
    state: StateDep,
) -> dict[str, object]:
    """Ingest the papers the corpus cites so dangling citations become resolvable.

    ``dry_run`` returns the ranked candidate report without writing anything.
    Otherwise, arXiv-identified candidates are enqueued as an ``expand``
    ingestion job; the job re-resolves older papers' citations against the new
    corpus members and rebuilds the graph as a post-step.
    """
    max_papers = request.max_papers or state.settings.expansion_max_papers
    min_citation_count = request.min_citation_count or state.settings.expansion_min_citation_count

    if request.dry_run:
        with state.session_factory() as session:
            return estimate_expansion(
                session,
                max_papers=max_papers,
                min_citation_count=min_citation_count,
            )

    with state.session_factory() as session:
        candidates = discover_expansion_candidates(session, min_citation_count=min_citation_count)
    arxiv_ids = [c.arxiv_id for c in candidates if c.arxiv_id is not None][:max_papers]
    doi_only = sum(1 for c in candidates if c.arxiv_id is None)
    if not arxiv_ids:
        return {
            "job_id": None,
            "candidate_count": len(candidates),
            "arxiv_candidate_count": 0,
            "doi_only_candidate_count": doi_only,
            "detail": "no arXiv-identified candidates to ingest",
        }

    if state.settings.task_queue != "background":
        raise HTTPException(
            status_code=422,
            detail="Corpus expansion requires SCIQUERY_TASK_QUEUE=background.",
        )

    job_id = _create_expansion_job(state, arxiv_ids, min_citation_count)
    adapter = ExpansionAdapter(arxiv_ids, state.adapter_for("arxiv"))
    background_tasks.add_task(_run_expand_job, state, adapter, job_id)
    return {
        "job_id": job_id,
        "arxiv_candidate_count": len(arxiv_ids),
        "doi_only_candidate_count": doi_only,
    }


def _create_expansion_job(
    state: AppState,
    arxiv_ids: list[str],
    min_citation_count: int,
) -> str:
    with state.session_factory() as session:
        job = IngestionJob(
            source=EXPANSION_SOURCE,
            status="pending",
            params={
                "query": "",
                "max_results": len(arxiv_ids),
                "arxiv_ids": arxiv_ids,
                "min_citation_count": min_citation_count,
            },
            error_log=[],
            papers_discovered=0,
            papers_downloaded=0,
            papers_processed=0,
            papers_failed=0,
        )
        session.add(job)
        session.commit()
        return job.job_id


def _run_expand_job(state: AppState, adapter: ExpansionAdapter, job_id: str) -> None:
    try:
        run_expansion_job(state, adapter, job_id)
    except Exception as exc:
        with state.session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                return
            job.status = "failed"
            job.completed_at = datetime.now(UTC)
            job.error_log = [*(job.error_log or []), str(exc)]
            session.commit()


@router.post("/jobs/{job_id}/retry", response_model=JobStatusOut)
def retry_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    state: StateDep,
) -> JobStatusOut:
    with state.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        # Only failed/interrupted, non-quarantined, retry-eligible jobs may be
        # retried. Running/pending jobs are already in flight; completed jobs
        # have nothing to resume.
        if (
            job.status in {"running", "pending", "completed"}
            or job.quarantined
            or not job.retry_eligible
        ):
            raise SciQueryError("JOB_NOT_RETRYABLE", detail="Job is not in a retryable state")
        previous_status = job.status
        source = job.source or ""

    # Resolve the adapter before flipping status (M2): a bad source must not
    # strand the job in ``pending``.
    try:
        adapter = state.adapter_for(source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Compare-and-swap the status so two concurrent retries cannot both proceed;
    # counters/cursor/attempt are preserved so the retry resumes.
    with state.session_factory() as session:
        result = session.execute(
            update(IngestionJob)
            .where(IngestionJob.job_id == job_id, IngestionJob.status == previous_status)
            .values(status="pending")
        )
        session.commit()
        assert isinstance(result, CursorResult)
        if result.rowcount != 1:
            raise SciQueryError("JOB_NOT_RETRYABLE", detail="Job is not in a retryable state")

    try:
        _enqueue_source_job(state, adapter, source, job_id, background_tasks)
    except Exception:
        # Enqueue failed: restore the prior status so the job is not stranded.
        with state.session_factory() as session:
            session.execute(
                update(IngestionJob)
                .where(IngestionJob.job_id == job_id, IngestionJob.status == "pending")
                .values(status=previous_status)
            )
            session.commit()
        raise

    with state.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _job_status(job)


def _enqueue_source_job(
    state: AppState,
    adapter: BaseSourceAdapter,
    source: str,
    job_id: str,
    background_tasks: BackgroundTasks,
) -> None:
    if state.settings.task_queue == "background":
        background_tasks.add_task(_run_source_job, state, adapter, job_id)
    elif state.settings.task_queue == "rq":
        from sciquery.worker import run_ingestion_job

        state.task_queue_client.enqueue(run_ingestion_job, source, job_id)
    else:
        raise ComponentUnavailable(
            "Unsupported SCIQUERY_TASK_QUEUE value. Use 'background' or 'rq'."
        )


def _compose_source_query(request: SourceIngestRequest) -> str:
    """Fold typed arXiv category/date filters into the source query expression.

    Categories are validated against the reviewed allowlist; other sources keep
    the free-form query unchanged.
    """
    if request.source != "arxiv":
        return request.query
    if request.date_from and request.date_to and request.date_from > request.date_to:
        raise HTTPException(
            status_code=422,
            detail="date_from must be on or before date_to",
        )
    clauses: list[str] = []
    if request.query:
        clauses.append(f"({request.query})" if request.categories else request.query)
    for category in request.categories:
        if category not in ARXIV_CATEGORY_ALLOWLIST:
            raise HTTPException(
                status_code=422,
                detail=f"Category {category!r} is outside the reviewed allowlist",
            )
    if request.categories:
        # Parenthesize the category OR-group so arXiv's AND-before-OR precedence
        # does not fold a later AND clause into the last category alone.
        category_group = " OR ".join(f"cat:{category}" for category in request.categories)
        clauses.append(f"({category_group})")
    if request.date_from or request.date_to:
        start = request.date_from.strftime("%Y%m%d0000") if request.date_from else "*"
        end = request.date_to.strftime("%Y%m%d2359") if request.date_to else "*"
        clauses.append(f"submittedDate:[{start} TO {end}]")
    return " AND ".join(clauses)


@router.post("/ingest/schedules", response_model=ScheduledQueryOut)
def create_schedule(request: ScheduledQueryRequest, state: StateDep) -> ScheduledQueryOut:
    try:
        state.adapter_for(request.source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    with state.session_factory() as session:
        schedule = ScheduledQuery(
            source=request.source,
            query=request.query,
            max_results=request.max_results,
            interval_hours=request.interval_hours,
            enabled=request.enabled,
        )
        session.add(schedule)
        session.commit()
        return _schedule_out(schedule)


@router.get("/ingest/schedules", response_model=list[ScheduledQueryOut])
def list_schedules(state: StateDep) -> list[ScheduledQueryOut]:
    with state.session_factory() as session:
        schedules = session.scalars(
            select(ScheduledQuery).order_by(ScheduledQuery.created_at)
        ).all()
        return [_schedule_out(schedule) for schedule in schedules]


@router.delete("/ingest/schedules/{schedule_id}")
def delete_schedule(schedule_id: str, state: StateDep) -> dict[str, str]:
    with state.session_factory() as session:
        schedule = session.get(ScheduledQuery, schedule_id)
        if schedule is None:
            raise HTTPException(status_code=404, detail="Schedule not found")
        session.delete(schedule)
        session.commit()
    return {"deleted": schedule_id}


@router.get("/jobs/{job_id}", response_model=JobStatusOut)
def get_job(job_id: str, state: StateDep) -> JobStatusOut:
    with state.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _job_status(job)


def _create_ingestion_job(
    state: AppState,
    source: str,
    query: str,
    max_results: int,
) -> str:
    with state.session_factory() as session:
        job = IngestionJob(
            source=source,
            status="pending",
            params={"query": query, "max_results": max_results},
            error_log=[],
            papers_discovered=0,
            papers_downloaded=0,
            papers_processed=0,
            papers_failed=0,
        )
        session.add(job)
        session.commit()
        return job.job_id


def _run_source_job(state: AppState, adapter: BaseSourceAdapter, job_id: str) -> None:
    try:
        run_existing_source_job(state, adapter, job_id)
    except Exception as exc:
        with state.session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                return
            job.status = "failed"
            job.completed_at = datetime.now(UTC)
            job.error_log = [*(job.error_log or []), str(exc)]
            session.commit()


def _metadata_from_upload(
    parsed: ParsedPaper,
    *,
    filename: str,
    title: str | None,
    abstract: str | None,
    authors: str | None,
    venue: str | None,
    year: int | None,
    doi: str | None,
    arxiv_id: str | None,
    source: str | None,
) -> PaperMetadata:
    title = _clean_upload_value(title)
    abstract = _clean_upload_value(abstract)
    authors = _clean_upload_value(authors)
    doi = _clean_upload_value(doi)
    arxiv_id = _clean_upload_value(arxiv_id)
    abstract_text = abstract or _section_text(parsed, "abstract")
    parsed_title = _upload_parsed_title(parsed, filename)
    return PaperMetadata(
        title=title or parsed_title or _inferred_title(parsed) or _upload_filename_stem(filename),
        abstract=abstract_text,
        authors=_split_authors(authors) if authors else parsed.authors,
        venue=venue,
        year=year,
        doi=doi or parsed.doi,
        arxiv_id=arxiv_id or parsed.arxiv_id,
        source=source,
    )


def _enrich_upload_metadata(
    state: AppState,
    metadata: PaperMetadata,
    *,
    title: str | None,
    abstract: str | None,
    authors: str | None,
    venue: str | None,
    year: int | None,
    doi: str | None,
    arxiv_id: str | None,
) -> PaperMetadata:
    if not state.settings.enrich_metadata_on_upload or not can_enrich(metadata):
        return metadata
    protected_fields = {
        field
        for field, value in (
            ("title", _clean_upload_value(title)),
            ("abstract", _clean_upload_value(abstract)),
            ("authors", _clean_upload_value(authors)),
            ("venue", _clean_upload_value(venue)),
            ("year", year),
            ("doi", _clean_upload_value(doi)),
            ("arxiv_id", _clean_upload_value(arxiv_id)),
        )
        if value is not None
    }
    enriched = enrich_metadata(
        metadata,
        state.adapter_for,
        protected_fields=protected_fields,
    )
    return enriched if enriched is not None else metadata


def _clean_upload_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _upload_parsed_title(parsed: ParsedPaper, filename: str) -> str | None:
    if parsed.title is None:
        return None
    filename_stem = _upload_filename_stem(filename)
    if parsed.title_source == "info" and parsed.title.casefold() == filename_stem.casefold():
        return None
    return parsed.title


def _upload_filename_stem(filename: str) -> str:
    stem = Path(filename.replace("\\", "/")).stem.strip()
    return stem if stem and stem.casefold() != ".pdf" else "paper"


def _store_citations(session: Session, paper_id: str, parsed: ParsedPaper) -> None:
    if not parsed.references:
        return
    contexts = _citation_contexts(parsed.citation_contexts)
    # Build and normalize the candidate corpus once per paper, not per reference
    # (references × corpus would otherwise be quadratic on ingestion).
    corpus = _build_resolver_corpus(session, paper_id)
    for reference in parsed.references:
        context = _context_for_reference(contexts, reference)
        cited_paper_id, resolution_confidence, resolution_method = corpus.resolve(reference)
        if (
            cited_paper_id is None
            and reference.extraction_confidence is not None
            and reference.extraction_confidence < MIN_UNRESOLVED_CITATION_CONFIDENCE
        ):
            continue
        session.add(
            Citation(
                citing_paper_id=paper_id,
                cited_paper_id=cited_paper_id,
                raw_reference=reference.raw_text,
                normalized_title=reference.title,
                normalized_authors=reference.authors,
                year=reference.year,
                doi=reference.doi,
                venue=reference.venue,
                citation_marker=reference.marker,
                context_sentence=_context_field(context, "sentence"),
                context_paragraph=_context_field(context, "paragraph"),
                section_name=_context_field(context, "section_name"),
                intent=_context_field(context, "intent"),
                extraction_confidence=reference.extraction_confidence,
                resolution_confidence=resolution_confidence or reference.resolution_confidence,
                resolution_method=resolution_method,
            )
        )


def _index_uploaded_chunks(state: AppState, paper_id: str) -> dict[str, object]:
    """Refresh indexes after a single-paper upload.

    By default only the newly uploaded paper is indexed incrementally: its
    chunk/paper/citation-context vectors are embedded and appended, the keyword
    indexes are rebuilt off live objects and atomically swapped, and the graph
    is extended with just this paper's edges. The full-rebuild path is kept for
    ``enable_incremental_upload_indexing=False`` and for batch ingestion jobs.
    """
    with state.session_factory() as session:
        chunk_count = session.query(Chunk).count()
    if not chunk_count:
        return {"indexed": False, "reason": "no chunks"}
    try:
        if state.settings.enable_incremental_upload_indexing:
            _index_paper_incrementally(state, paper_id)
        else:
            _rebuild_vector_indexes(state)
            _rebuild_keyword_indexes(state)
            _rebuild_general_baseline_index(state)
            state.rebuild_graph()
    except Exception as exc:
        return {"indexed": False, "reason": str(exc)}
    state.bump_index_generation()
    return {"indexed": True, "chunks": chunk_count}


def _index_paper_incrementally(state: AppState, paper_id: str) -> None:
    """Add only ``paper_id``'s vectors and graph edges, keeping keyword indexes atomic.

    Serialised by the AppState write lock so concurrent uploads cannot interleave
    their index writes. Keyword indexes are cheap to rebuild (< 0.1s at a few
    thousand chunks) and are swapped in atomically via ``set_bm25``/``set_tfidf``,
    so concurrent readers never observe an empty index.
    """
    with state.index_write_lock:
        with state.session_factory() as session:
            _add_paper_vectors(state, session, paper_id)
            session.commit()
        _save_namespaces(state, (*CORPUS_NAMESPACES, GENERAL_NAMESPACE))
        _rebuild_keyword_indexes(state)
        state.add_paper_to_graph(paper_id)
        state.refresh_retrieval()


def _add_paper_vectors(state: AppState, session: Session, paper_id: str) -> None:
    paper = session.get(Paper, paper_id)
    if paper is None:
        return
    chunk_rows = session.scalars(
        select(Chunk).where(Chunk.paper_id == paper_id).order_by(Chunk.chunk_id)
    ).all()
    citations = session.scalars(
        select(Citation)
        .where(
            Citation.citing_paper_id == paper_id,
            Citation.context_sentence.is_not(None),
        )
        .order_by(Citation.citation_id)
    ).all()

    registry = EmbeddingRegistry(state.settings.index_dir)
    paper_model = getattr(state.embedder, "model_name", state.settings.paper_embedding_model)

    if chunk_rows:
        chunk_vectors = state.embedder.embed_texts([chunk.text for chunk in chunk_rows])
        state.index_manager.add_chunks([chunk.chunk_id for chunk in chunk_rows], chunk_vectors)
        _assign_embedding_ids(session, chunk_rows, paper_model)
        _set_incremental_registry_entry(state, registry, "chunks", paper_model, chunk_vectors)

    paper_vectors = state.embedder.embed_texts([paper_index_text(paper, chunk_rows)])
    state.index_manager.add_papers([paper_id], paper_vectors)
    _set_incremental_registry_entry(state, registry, "papers", paper_model, paper_vectors)

    if citations:
        context_vectors = state.embedder.embed_texts(
            [citation.context_sentence or "" for citation in citations]
        )
        state.index_manager.add_contexts(
            [citation.citation_id for citation in citations], context_vectors
        )
        _set_incremental_registry_entry(
            state, registry, "citation_contexts", paper_model, context_vectors
        )

    if state.settings.enable_general_baseline_index:
        general_model = getattr(
            state.general_embedder, "model_name", state.settings.general_embedding_model
        )
        general_vectors = state.general_embedder.embed_texts(
            [f"{paper.title or ''} {paper.abstract or ''}".strip()]
        )
        state.index_manager.add_general_papers([paper_id], general_vectors)
        _set_incremental_registry_entry(
            state, registry, "general_papers", general_model, general_vectors
        )


def _assign_embedding_ids(session: Session, chunk_rows: Sequence[Chunk], model: str) -> None:
    max_existing = session.scalar(select(func.max(Chunk.embedding_id)))
    next_id = (max_existing or -1) + 1
    for offset, chunk in enumerate(chunk_rows):
        chunk.embedding_id = next_id + offset
        chunk.embedding_model = model


def _set_incremental_registry_entry(
    state: AppState,
    registry: EmbeddingRegistry,
    namespace: str,
    model: str,
    vectors: np.ndarray,
) -> None:
    registry.set_entry(
        namespace,
        model,
        int(vectors.shape[1]),
        count=state.index_manager.namespaces[namespace].index.count,
    )


def _rebuild_vector_indexes(state: AppState) -> None:
    with state.session_factory() as session:
        chunk_rows = session.scalars(select(Chunk).order_by(Chunk.chunk_id)).all()
        papers = session.scalars(select(Paper).order_by(Paper.paper_id)).all()
        citations = session.scalars(
            select(Citation)
            .where(Citation.context_sentence.is_not(None))
            .order_by(Citation.citation_id)
        ).all()

        chunk_vectors = _rebuild_namespace(
            state,
            "chunks",
            [chunk.chunk_id for chunk in chunk_rows],
            [chunk.text for chunk in chunk_rows],
        )
        chunks_by_paper = group_chunks_by_paper(chunk_rows)
        paper_vectors = _rebuild_namespace(
            state,
            "papers",
            [paper.paper_id for paper in papers],
            [paper_index_text(paper, chunks_by_paper.get(paper.paper_id, ())) for paper in papers],
        )
        context_vectors = _rebuild_namespace(
            state,
            "citation_contexts",
            [citation.citation_id for citation in citations],
            [citation.context_sentence or "" for citation in citations],
        )

        for embedding_id, chunk in enumerate(chunk_rows):
            chunk.embedding_id = embedding_id
            chunk.embedding_model = getattr(
                state.embedder,
                "model_name",
                state.settings.paper_embedding_model,
            )
        session.commit()
        # Same lock the incremental path holds: a rebuild and an upload must not
        # write the same namespace files concurrently.
        with state.index_write_lock:
            _save_namespaces(state, CORPUS_NAMESPACES)
        registry = EmbeddingRegistry(state.settings.index_dir)
        _set_registry_entry(state, registry, "chunks", chunk_vectors, len(chunk_rows))
        _set_registry_entry(state, registry, "papers", paper_vectors, len(papers))
        _set_registry_entry(state, registry, "citation_contexts", context_vectors, len(citations))
        state.refresh_retrieval()


def _save_namespaces(state: AppState, namespaces: Sequence[str]) -> None:
    """Persist exactly the namespaces the caller just rebuilt.

    Narrower than ``save_all`` on purpose -- see ``CORPUS_NAMESPACES``. Ingestion
    and the note-writing request path share these files, and each must only write
    what it owns.
    """
    index_dir = Path(state.settings.index_dir)
    for namespace in namespaces:
        state.index_manager.save_namespace(index_dir, namespace)


def _rebuild_namespace(
    state: AppState,
    namespace: str,
    ids: list[str],
    texts: list[str],
) -> np.ndarray | None:
    if not ids:
        state.index_manager.rebuild(namespace)
        return None
    vectors = state.embedder.embed_texts(texts)
    state.index_manager.rebuild(namespace, ids, vectors)
    return vectors


def _set_registry_entry(
    state: AppState,
    registry: EmbeddingRegistry,
    namespace: str,
    vectors: np.ndarray | None,
    count: int,
) -> None:
    if vectors is None:
        return
    registry.set_entry(
        namespace,
        getattr(state.embedder, "model_name", state.settings.paper_embedding_model),
        int(vectors.shape[1]),
        count=count,
    )


def _rebuild_keyword_indexes(state: AppState) -> None:
    with state.session_factory() as session:
        rows = list(session.execute(select(Chunk.chunk_id, Chunk.text).order_by(Chunk.chunk_id)))
    chunk_ids = [chunk_id for chunk_id, _text in rows]
    texts = [text for _chunk_id, text in rows]
    bm25 = Bm25Index()
    tfidf = TfidfKeywordIndex()
    bm25.build(chunk_ids, texts)
    tfidf.build(chunk_ids, texts)
    bm25.save(Path(state.settings.index_dir) / "bm25")
    tfidf.save(Path(state.settings.index_dir) / "tfidf")
    state.set_keyword_indexes(bm25, tfidf)


def _rebuild_general_baseline_index(state: AppState) -> None:
    if not state.settings.enable_general_baseline_index:
        return
    with state.session_factory() as session:
        papers = session.scalars(select(Paper).order_by(Paper.paper_id)).all()
        paper_ids = [paper.paper_id for paper in papers]
        texts = [f"{paper.title or ''} {paper.abstract or ''}".strip() for paper in papers]
        if not paper_ids:
            state.index_manager.rebuild(GENERAL_NAMESPACE)
            _save_namespaces(state, (GENERAL_NAMESPACE,))
            state.refresh_retrieval()
            return
        vectors = state.general_embedder.embed_texts(texts)
        state.index_manager.rebuild(GENERAL_NAMESPACE, paper_ids, vectors)
        _save_namespaces(state, (GENERAL_NAMESPACE,))
        EmbeddingRegistry(state.settings.index_dir).set_entry(
            GENERAL_NAMESPACE,
            getattr(state.general_embedder, "model_name", state.settings.general_embedding_model),
            int(vectors.shape[1]),
            count=len(paper_ids),
        )
        state.refresh_retrieval()


def _citation_contexts(
    contexts: list[CitationContext],
) -> dict[str, list[CitationContext]]:
    grouped: dict[str, list[CitationContext]] = defaultdict(list)
    for context in contexts:
        grouped[context.marker or ""].append(context)
    return grouped


def _context_for_reference(
    contexts: dict[str, list[CitationContext]],
    reference: RawReference,
) -> CitationContext | None:
    marker_contexts = contexts.get(reference.marker or "")
    if marker_contexts:
        return marker_contexts[0]
    if not reference.title:
        return None
    needle = normalize_title(reference.title)
    for candidates in contexts.values():
        for context in candidates:
            haystack = " ".join(value for value in (context.sentence, context.paragraph) if value)
            if needle and needle in normalize_title(haystack):
                return context
    return None


# Title tokens too common to narrow the heuristic prefilter usefully.
_TITLE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "with",
        "we",
        "our",
        "all",
        "you",
        "your",
    }
)


def _title_tokens(title: str | None) -> set[str]:
    """Non-stopword tokens of a normalized title (used to prefilter candidates)."""
    return {
        token for token in normalize_reference_title(title).split() if token not in _TITLE_STOPWORDS
    }


@dataclass(frozen=True)
class _ResolverCandidate:
    paper_id: str
    title: str | None
    year: int | None
    authors: list[str] | None


@dataclass
class _ResolverCorpus:
    """Candidate corpus normalized once for an ingestion run.

    DOI/arXiv identifiers are indexed for O(1) lookup and title tokens are
    indexed so the heuristic only scores papers sharing a distinctive token.
    """

    candidates: list[_ResolverCandidate] = field(default_factory=list)
    by_doi: dict[str, str] = field(default_factory=dict)
    by_arxiv: dict[str, str] = field(default_factory=dict)
    token_index: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def resolve(self, reference: RawReference) -> tuple[str | None, float | None, str | None]:
        """Cascade (ADR-009): exact DOI, exact arXiv, then a calibrated heuristic.

        Ambiguous heuristic matches stay unresolved so no false edge is created.
        """
        if reference.doi:
            doi_key = normalize_doi(reference.doi)
            if doi_key is not None:
                paper_id = self.by_doi.get(doi_key)
                if paper_id is not None:
                    return paper_id, CONFIDENCE_DOI, RESOLVER_DOI
        if reference.arxiv_id:
            arxiv_id_key = normalize_arxiv(reference.arxiv_id)
            if arxiv_id_key is not None:
                paper_id = self.by_arxiv.get(arxiv_id_key)
                if paper_id is not None:
                    return paper_id, CONFIDENCE_ARXIV, RESOLVER_ARXIV
        return self._resolve_heuristic(reference)

    def _heuristic_candidates(self, reference: RawReference) -> list[_ResolverCandidate]:
        tokens = _title_tokens(reference.title)
        if not tokens:
            return self.candidates
        indices: set[int] = set()
        for token in tokens:
            indices.update(self.token_index.get(token, ()))
        return [self.candidates[index] for index in indices]

    def _resolve_heuristic(
        self, reference: RawReference
    ) -> tuple[str | None, float | None, str | None]:
        if not reference.title:
            return None, None, None
        scored: list[tuple[float, _ResolverCandidate, float, bool]] = []
        for candidate in self._heuristic_candidates(reference):
            if not candidate.title:
                continue
            similarity = title_similarity(reference.title, candidate.title)
            if similarity < TITLE_MATCH_MIN:
                continue
            if (
                reference.year is not None
                and candidate.year is not None
                and abs(candidate.year - reference.year) > YEAR_TOLERANCE
            ):
                continue
            overlap = author_overlap(reference.authors, candidate.authors)
            # Require author overlap unless the title is exceptionally distinctive.
            if reference.authors and overlap == 0.0 and similarity < DISTINCTIVE_TITLE_MIN:
                continue
            year_match = reference.year is not None and candidate.year == reference.year
            score = similarity + 0.3 * overlap + (0.1 if year_match else 0.0)
            scored.append((score, candidate, overlap, year_match))

        if not scored:
            return None, None, None
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best, best_overlap, best_year_match = scored[0]
        # Ambiguity guard: require a clear margin over the runner-up.
        if len(scored) > 1 and best_score - scored[1][0] < AMBIGUITY_MARGIN:
            return None, None, None

        quality = (
            0.5 * min(title_similarity(reference.title, best.title), 1.0)
            + 0.3 * best_overlap
            + 0.2 * (1.0 if best_year_match else 0.0)
        )
        confidence = HEURISTIC_MIN + (HEURISTIC_MAX - HEURISTIC_MIN) * quality
        return best.paper_id, round(min(confidence, HEURISTIC_MAX), 4), RESOLVER_HEURISTIC


def _build_resolver_corpus(session: Session, citing_paper_id: str) -> _ResolverCorpus:
    corpus = _ResolverCorpus()
    for paper in session.scalars(select(Paper)).all():
        if paper.paper_id == citing_paper_id:
            continue
        index = len(corpus.candidates)
        corpus.candidates.append(
            _ResolverCandidate(paper.paper_id, paper.title, paper.year, paper.authors)
        )
        for token in _title_tokens(paper.title):
            corpus.token_index[token].append(index)
        for doi in (paper.doi_key, *(paper.external_ids or {}).values()):
            if doi:
                doi_key = normalize_doi(str(doi))
                if doi_key is not None:
                    corpus.by_doi.setdefault(doi_key, paper.paper_id)
        for arxiv_id in _paper_arxiv_ids(paper):
            corpus.by_arxiv.setdefault(arxiv_id, paper.paper_id)
    return corpus


def _resolve_reference(
    session: Session,
    citing_paper_id: str,
    reference: RawReference,
) -> tuple[str | None, float | None, str | None]:
    """Resolve a single reference against the whole corpus (test/entry helper).

    Production ingestion builds the corpus once via :func:`_build_resolver_corpus`
    and calls ``corpus.resolve`` per reference instead.
    """
    return _build_resolver_corpus(session, citing_paper_id).resolve(reference)


def _paper_arxiv_ids(paper: Paper) -> set[str]:
    external_ids = paper.external_ids or {}
    candidates = [
        paper.arxiv_id_key,
        external_ids.get("arxiv_id"),
        external_ids.get("ArXiv"),
        external_ids.get("arxiv"),
    ]
    return {
        normalized
        for candidate in candidates
        if candidate and (normalized := normalize_arxiv(str(candidate))) is not None
    }


def _job_status(job: IngestionJob) -> JobStatusOut:
    return JobStatusOut(
        job_id=job.job_id,
        source=job.source,
        status=job.status,
        papers_discovered=job.papers_discovered,
        papers_downloaded=job.papers_downloaded,
        papers_processed=job.papers_processed,
        papers_failed=job.papers_failed,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_log=job.error_log or [],
        stage=job.stage,
        attempt=job.attempt or 0,
        failure_code=job.failure_code,
        retry_eligible=bool(job.retry_eligible),
        quarantined=bool(job.quarantined),
        cursor=job.cursor,
    )


def _schedule_out(schedule: ScheduledQuery) -> ScheduledQueryOut:
    return ScheduledQueryOut(
        id=schedule.id,
        source=schedule.source,
        query=schedule.query,
        max_results=schedule.max_results,
        interval_hours=schedule.interval_hours,
        last_run_at=schedule.last_run_at,
        enabled=schedule.enabled,
        created_at=schedule.created_at,
    )


def _section_text(parsed: ParsedPaper, name: str) -> str | None:
    for section in parsed.sections:
        if section.name.lower() == name:
            return section.text
    return None


def _inferred_title(parsed: ParsedPaper) -> str | None:
    for section in parsed.sections:
        first = section.text.strip().splitlines()[0] if section.text.strip() else ""
        if first and len(first) <= 160:
            return first
    return None


def _split_authors(authors: str | None) -> list[str]:
    if not authors:
        return []
    return [author.strip() for author in authors.split(",") if author.strip()]


def _context_field(context: CitationContext | None, field: str) -> str | None:
    return getattr(context, field) if context is not None else None
