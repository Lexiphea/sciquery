from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.orm.attributes import flag_modified

from sciquery.embedding.chunker import build_paper_text
from sciquery.models import IngestionJob
from sciquery.schemas import PaperMetadata

if TYPE_CHECKING:
    from sciquery.api.container import AppState
    from sciquery.ingestion.base import BaseSourceAdapter
    from sciquery.models import Chunk, Paper


def process_paper_callback(state: AppState, *, resolve_references: bool = True):
    def process_paper(
        metadata: PaperMetadata,
        pdf_path: Path | None,
        pdf_hash: str | None,
    ) -> None:
        from sciquery.api.routes.ingest import process_ingested_paper

        parsed = (
            state.parse_pdf(pdf_path, resolve_references=resolve_references)
            if pdf_path is not None
            else None
        )
        process_ingested_paper(
            state,
            metadata,
            pdf_hash=pdf_hash,
            parsed=parsed,
            refresh_indexes=False,
        )

    return process_paper


def rebuild_ingestion_indexes(state: AppState) -> None:
    from sciquery.api.routes.ingest import (
        _rebuild_general_baseline_index,
        _rebuild_keyword_indexes,
        _rebuild_vector_indexes,
    )

    _rebuild_vector_indexes(state)
    _rebuild_keyword_indexes(state)
    _rebuild_general_baseline_index(state)
    state.rebuild_graph()
    state.bump_index_generation()


def group_chunks_by_paper(chunks: Sequence[Chunk]) -> dict[str, list[Chunk]]:
    grouped: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.paper_id, []).append(chunk)
    return grouped


def paper_index_text(paper: Paper, chunks: Sequence[Chunk]) -> str:
    key_sections = [
        chunk.text
        for chunk in chunks
        if chunk.paper_id == paper.paper_id
        and (chunk.section_name or "").lower()
        in {"abstract", "introduction", "methods", "results", "conclusion"}
    ]
    return build_paper_text(paper.title, paper.abstract, key_sections)


def run_existing_source_job(state: AppState, adapter: BaseSourceAdapter, job_id: str) -> None:
    job = state.job_runner.reprocess_failed(
        job_id,
        adapter,
        state.session_factory,
        Path(state.settings.data_dir),
        process_paper=process_paper_callback(state),
    )
    # A terminal acquisition failure changed no searchable content. Avoid an
    # expensive model load/full rebuild, especially for failure-alert probes.
    if job.status != "completed":
        return
    try:
        rebuild_ingestion_indexes(state)
    except Exception as exc:
        # RQ records callable failures in Redis, but operators primarily inspect
        # SciQuery's durable job endpoint. Keep that record and its alert in sync
        # when post-ingestion indexing fails after the runner marked it complete.
        with state.session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is not None:
                job.status = "failed"
                job.stage = "failed"
                job.failure_code = "index_rebuild_failed"
                job.retry_eligible = True
                job.error_log = [*(job.error_log or []), f"index rebuild failed: {exc}"]
                flag_modified(job, "error_log")
                session.commit()
                state.job_runner.alert(job)
        raise
