from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.embedding import EmbeddingRegistry
from sciquery.embedding.chunker import chunk_sections
from sciquery.index import Bm25Index
from sciquery.ingestion import upsert_paper
from sciquery.ingestion.dedup import normalize_title
from sciquery.models import Chunk, Citation, IngestionJob, Paper
from sciquery.parsing.base import CitationContext, ParsedPaper, RawReference
from sciquery.schemas import JobStatus, PaperMetadata

router = APIRouter(tags=["ingest"])
StateDep = Annotated[AppState, Depends(get_state)]

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
PDF_TYPES = {"application/pdf", "application/x-pdf"}


class SourceIngestRequest(BaseModel):
    source: str
    query: str = ""
    max_results: int = Field(default=20, ge=1, le=200)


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
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in PDF_TYPES:
        raise HTTPException(status_code=422, detail="Uploaded file must be a PDF")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 50MB size limit")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail="Uploaded file does not have a PDF header")

    upload_dir = Path(state.settings.data_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4()}-{_safe_filename(file.filename or 'paper.pdf')}"
    pdf_path = upload_dir / filename
    pdf_path.write_bytes(content)

    parsed = state.parser(pdf_path)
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

    with state.session_factory() as session:
        paper = upsert_paper(
            session,
            metadata,
            pdf_path=pdf_path,
            pdf_hash=hashlib.sha256(content).hexdigest(),
        )
        paper.language = parsed.language
        paper.metadata_confidence = parsed.parse_confidence or paper.metadata_confidence
        session.flush()
        session.execute(delete(Chunk).where(Chunk.paper_id == paper.paper_id))
        session.execute(delete(Citation).where(Citation.citing_paper_id == paper.paper_id))
        chunk_rows = [
            Chunk(**chunk)
            for chunk in chunk_sections(
                parsed.sections,
                paper.paper_id,
                state.settings.chunk_size_tokens,
                state.settings.chunk_overlap_tokens,
            )
        ]
        session.add_all(chunk_rows)
        session.flush()
        _store_citations(session, paper.paper_id, parsed)
        session.commit()
        paper_id = paper.paper_id
        chunk_payload = [(chunk.chunk_id, chunk.text) for chunk in chunk_rows]

    indexing = _index_uploaded_chunks(state, chunk_payload)
    state.rebuild_graph()
    return {
        "paper_id": paper_id,
        "chunks": len(chunk_payload),
        "citations": len(parsed.references),
        "indexed": indexing["indexed"],
        "indexing": indexing,
    }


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

    with state.session_factory() as session:
        job = IngestionJob(
            source=adapter.source_name,
            status="pending",
            params={"query": request.query, "max_results": request.max_results},
            error_log=[],
            papers_discovered=0,
            papers_downloaded=0,
            papers_processed=0,
            papers_failed=0,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    background_tasks.add_task(_run_source_job, state, adapter, job_id)
    return {"job_id": job_id}


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str, state: StateDep) -> JobStatus:
    with state.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _job_status(job)


def _run_source_job(state: AppState, adapter: object, job_id: str) -> None:
    try:
        state.job_runner.reprocess_failed(
            job_id,
            adapter,
            state.session_factory,
            Path(state.settings.data_dir) / "pdfs",
        )
        _rebuild_bm25(state)
        state.rebuild_graph()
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
    abstract_text = abstract or _section_text(parsed, "abstract")
    return PaperMetadata(
        title=title or _inferred_title(parsed) or Path(filename).stem,
        abstract=abstract_text,
        authors=_split_authors(authors),
        venue=venue,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        source=source,
    )


def _store_citations(session: object, paper_id: str, parsed: ParsedPaper) -> None:
    contexts = _citation_contexts(parsed.citation_contexts)
    for reference in parsed.references:
        context = _context_for_reference(contexts, reference)
        cited_paper_id, resolution_confidence = _resolve_reference(session, paper_id, reference)
        session.add(
            Citation(
                citing_paper_id=paper_id,
                cited_paper_id=cited_paper_id,
                raw_reference=reference.raw_text,
                normalized_title=reference.title,
                normalized_authors=reference.authors,
                year=reference.year,
                doi=reference.doi,
                citation_marker=reference.marker,
                context_sentence=_context_field(context, "sentence"),
                context_paragraph=_context_field(context, "paragraph"),
                section_name=_context_field(context, "section_name"),
                intent=_context_field(context, "intent"),
                extraction_confidence=reference.extraction_confidence,
                resolution_confidence=resolution_confidence or reference.resolution_confidence,
            )
        )


def _index_uploaded_chunks(state: AppState, chunks: list[tuple[str, str]]) -> dict[str, object]:
    if not chunks:
        _rebuild_bm25(state)
        return {"indexed": False, "reason": "no chunks"}
    try:
        _rebuild_chunk_index(state)
        _rebuild_bm25(state)
    except Exception as exc:
        return {"indexed": False, "reason": str(exc)}
    return {"indexed": True, "chunks": len(chunks)}


def _rebuild_chunk_index(state: AppState) -> None:
    with state.session_factory() as session:
        chunk_rows = session.scalars(select(Chunk).order_by(Chunk.chunk_id)).all()
        chunk_ids = [chunk.chunk_id for chunk in chunk_rows]
        texts = [chunk.text for chunk in chunk_rows]
        if not chunk_ids:
            state.index_manager.rebuild("chunks")
            state.index_manager.save_all(Path(state.settings.index_dir))
            return
        vectors = state.embedder.embed_texts(texts)
        state.index_manager.rebuild("chunks", chunk_ids, vectors)
        for embedding_id, chunk in enumerate(chunk_rows):
            chunk.embedding_id = embedding_id
            chunk.embedding_model = getattr(
                state.embedder,
                "model_name",
                state.settings.paper_embedding_model,
            )
        session.commit()
        state.index_manager.save_all(Path(state.settings.index_dir))
        EmbeddingRegistry(state.settings.index_dir).set_entry(
            "chunks",
            getattr(state.embedder, "model_name", state.settings.paper_embedding_model),
            int(vectors.shape[1]),
            count=len(chunk_ids),
        )
        state.refresh_retrieval()


def _rebuild_bm25(state: AppState) -> None:
    with state.session_factory() as session:
        chunks = session.scalars(select(Chunk).order_by(Chunk.chunk_id)).all()
        bm25 = Bm25Index()
        bm25.build([chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks])
        bm25.save(Path(state.settings.index_dir) / "bm25")
        state.set_bm25(bm25)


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


def _resolve_reference(
    session: object,
    citing_paper_id: str,
    reference: RawReference,
) -> tuple[str | None, float | None]:
    if not hasattr(session, "scalars"):
        return None, None
    papers = [
        paper for paper in session.scalars(select(Paper)).all() if paper.paper_id != citing_paper_id
    ]
    if reference.doi:
        needle = _normalize_doi(reference.doi)
        for paper in papers:
            dois = [paper.doi, *(paper.external_ids or {}).values()]
            if any(_normalize_doi(str(doi)) == needle for doi in dois if doi):
                return paper.paper_id, 0.95
    if reference.arxiv_id:
        needle = reference.arxiv_id.strip().lower()
        for paper in papers:
            external_ids = paper.external_ids or {}
            candidates = [
                paper.arxiv_id,
                external_ids.get("arxiv_id"),
                external_ids.get("ArXiv"),
                external_ids.get("arxiv"),
            ]
            if any(
                str(candidate).strip().lower() == needle for candidate in candidates if candidate
            ):
                return paper.paper_id, 0.9
    if reference.title and reference.year is not None:
        needle_title = normalize_title(reference.title)
        for paper in papers:
            if paper.year == reference.year and paper.title:
                if normalize_title(paper.title) == needle_title:
                    return paper.paper_id, 0.75
    return None, None


def _normalize_doi(doi: str) -> str:
    return doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/").lower()


def _job_status(job: IngestionJob) -> JobStatus:
    return JobStatus(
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


def _safe_filename(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in ".-_" else "_" for char in value)
    return cleaned.strip("_") or "paper.pdf"
