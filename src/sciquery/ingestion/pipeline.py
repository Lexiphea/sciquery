from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from sciquery.embedding.chunker import build_paper_text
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
        _rebuild_bm25,
        _rebuild_general_baseline_index,
        _rebuild_tfidf,
        _rebuild_vector_indexes,
    )

    _rebuild_vector_indexes(state)
    _rebuild_bm25(state)
    _rebuild_tfidf(state)
    _rebuild_general_baseline_index(state)
    state.rebuild_graph()
    state.bump_index_generation()


def paper_index_text(paper: Paper, chunks: list[Chunk]) -> str:
    key_sections = [
        chunk.text
        for chunk in chunks
        if chunk.paper_id == paper.paper_id
        and (chunk.section_name or "").lower()
        in {"abstract", "introduction", "methods", "results", "conclusion"}
    ]
    return build_paper_text(paper.title, paper.abstract, key_sections)


def run_existing_source_job(state: AppState, adapter: BaseSourceAdapter, job_id: str) -> None:
    state.job_runner.reprocess_failed(
        job_id,
        adapter,
        state.session_factory,
        Path(state.settings.data_dir) / "pdfs",
        process_paper=process_paper_callback(state),
    )
    rebuild_ingestion_indexes(state)
