"""Deduplication helpers for ingested papers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.models import Paper
from sciquery.schemas import PaperMetadata

PUNCT_OR_SPACE_RE = re.compile(r"[\W_]+")


def find_duplicate(
    session: Session,
    meta_or_hashes: PaperMetadata | Mapping[str, Any],
) -> Paper | None:
    doi = _get(meta_or_hashes, "doi")
    arxiv_id = _get(meta_or_hashes, "arxiv_id")
    pdf_hash = _get(meta_or_hashes, "pdf_hash")
    title = _get(meta_or_hashes, "title")
    year = _get(meta_or_hashes, "year")

    if doi:
        paper = session.scalar(select(Paper).where(Paper.doi == _normalize_doi(doi)))
        if paper:
            return paper
        paper = session.scalar(select(Paper).where(Paper.doi == doi))
        if paper:
            return paper

    if arxiv_id:
        paper = session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))
        if paper:
            return paper

    if pdf_hash:
        paper = session.scalar(select(Paper).where(Paper.pdf_hash == pdf_hash))
        if paper:
            return paper

    if title and year:
        needle = normalize_title(title)
        papers = session.scalars(select(Paper).where(Paper.year == int(year))).all()
        for paper in papers:
            if paper.title and normalize_title(paper.title) == needle:
                return paper
    return None


def normalize_title(title: str) -> str:
    return PUNCT_OR_SPACE_RE.sub("", title.lower())


def _get(meta_or_hashes: PaperMetadata | Mapping[str, Any], key: str) -> Any:
    if isinstance(meta_or_hashes, PaperMetadata):
        return getattr(meta_or_hashes, key, None)
    return meta_or_hashes.get(key)


def _normalize_doi(doi: str) -> str:
    return doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/").lower()
