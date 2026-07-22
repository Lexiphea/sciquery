from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.identifiers import normalize_arxiv, normalize_doi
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
        doi_key = normalize_doi(doi)
        if doi_key is not None:
            paper = session.scalar(select(Paper).where(Paper.doi_key == doi_key))
            if paper:
                return paper

    if arxiv_id:
        arxiv_id_key = normalize_arxiv(arxiv_id)
        if arxiv_id_key is not None:
            paper = session.scalar(select(Paper).where(Paper.arxiv_id_key == arxiv_id_key))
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
