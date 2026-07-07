"""Store normalized ingestion metadata."""

from __future__ import annotations

import hashlib
from pathlib import Path

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sciquery.ingestion.dedup import find_duplicate
from sciquery.models import Paper
from sciquery.schemas import PaperMetadata


def upsert_paper(
    session: Session,
    meta: PaperMetadata,
    pdf_path: Path | str | None = None,
    pdf_hash: str | None = None,
) -> Paper:
    path = Path(pdf_path) if pdf_path else None
    resolved_hash = pdf_hash or (_sha256(path) if path else None)
    paper = find_duplicate(
        session,
        {
            "doi": meta.doi,
            "arxiv_id": meta.arxiv_id,
            "pdf_hash": resolved_hash,
            "title": meta.title,
            "year": meta.year,
        },
    )
    if paper is None:
        paper = Paper()
        session.add(paper)

    _apply_metadata(paper, meta)
    if path:
        paper.pdf_path = str(path)
    if resolved_hash:
        paper.pdf_hash = resolved_hash
    paper.metadata_confidence = metadata_confidence(meta, bool(path or resolved_hash))
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        paper = find_duplicate(
            session,
            {
                "doi": meta.doi,
                "arxiv_id": meta.arxiv_id,
                "pdf_hash": resolved_hash,
                "title": meta.title,
                "year": meta.year,
            },
        )
        if paper is None:
            raise
        _apply_metadata(paper, meta)
        if path:
            paper.pdf_path = str(path)
        if resolved_hash:
            paper.pdf_hash = resolved_hash
        paper.metadata_confidence = metadata_confidence(meta, bool(path or resolved_hash))
        session.flush()
    return paper


def metadata_confidence(meta: PaperMetadata, has_pdf: bool = False) -> float:
    present = [
        bool(meta.title),
        bool(meta.abstract),
        bool(meta.authors),
        bool(meta.year),
        bool(meta.doi or meta.arxiv_id or meta.external_ids),
        bool(meta.source),
        bool(meta.pdf_url or has_pdf),
    ]
    return sum(present) / len(present)


def _apply_metadata(paper: Paper, meta: PaperMetadata) -> None:
    for field in (
        "title",
        "abstract",
        "venue",
        "year",
        "doi",
        "arxiv_id",
        "source",
        "source_url",
        "pdf_url",
    ):
        value = getattr(meta, field)
        if value is not None:
            setattr(paper, field, value)
    if meta.authors:
        paper.authors = meta.authors
    if meta.external_ids:
        paper.external_ids = {**(paper.external_ids or {}), **meta.external_ids}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
