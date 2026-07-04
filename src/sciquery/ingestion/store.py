from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sciquery.ingestion.dedup import find_duplicate
from sciquery.models import Paper, PaperVersion, SourceRecord
from sciquery.schemas import PaperMetadata

VERSIONED_FIELDS = ("title", "abstract", "year", "venue", "authors", "doi")

# Cap on the serialized raw source payload persisted per ingest (FR-014).
_MAX_PAYLOAD_BYTES = 64 * 1024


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
    content_hash = resolved_hash or _existing_pdf_content_hash(paper) or _metadata_hash(meta)
    if paper is None:
        paper = Paper()
        session.add(paper)
        _initialize_version(paper, content_hash)
    else:
        _record_version_if_changed(session, paper, meta, content_hash)

    _apply_metadata(paper, meta)
    _record_source_version(paper, meta)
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
        content_hash = resolved_hash or _existing_pdf_content_hash(paper) or _metadata_hash(meta)
        _record_version_if_changed(session, paper, meta, content_hash)
        _apply_metadata(paper, meta)
        _record_source_version(paper, meta)
        if path:
            paper.pdf_path = str(path)
        if resolved_hash:
            paper.pdf_hash = resolved_hash
        paper.metadata_confidence = metadata_confidence(meta, bool(path or resolved_hash))
        session.flush()
    _record_source(session, paper, meta)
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
        "license",
        "source_updated_at",
    ):
        value = getattr(meta, field)
        if value is not None:
            setattr(paper, field, value)
    if meta.authors:
        paper.authors = meta.authors
    if meta.external_ids:
        paper.external_ids = {**(paper.external_ids or {}), **meta.external_ids}
    if meta.keywords:
        paper.keywords = meta.keywords


def _record_source_version(paper: Paper, meta: PaperMetadata) -> None:
    """Track the active arXiv source version and append version transitions.

    Identity keys on the base arXiv id (FR-013); this records the current source
    version on the paper and appends a ``{version, seen_at, source_updated_at}``
    entry to ``version_history`` the first time each distinct version is seen, so
    re-ingesting v2 over v1 updates in place while preserving the transition.
    """
    if not meta.arxiv_version:
        return
    history = list(paper.version_history or [])
    already_recorded = bool(history) and history[-1].get("version") == meta.arxiv_version
    if not already_recorded:
        history.append(
            {
                "version": meta.arxiv_version,
                "seen_at": datetime.now(UTC).isoformat(),
                "source_updated_at": (
                    meta.source_updated_at.isoformat() if meta.source_updated_at else None
                ),
            }
        )
        paper.version_history = history
    paper.arxiv_version = meta.arxiv_version


def _record_source(session: Session, paper: Paper, meta: PaperMetadata) -> None:
    """Persist the raw source response for this ingest (FR-014).

    Deduplicated on the payload hash so an identical re-ingest, or the
    metadata-then-PDF double upsert of a single fetch, records one row.
    """
    if meta.raw_source is None and meta.license is None:
        return
    source = meta.source or paper.source
    payload = _truncate_payload(meta.raw_source)
    payload_sha = _payload_sha(source, payload, meta.license)
    existing = session.scalar(
        select(SourceRecord.id).where(
            SourceRecord.paper_id == paper.paper_id,
            SourceRecord.payload_sha256 == payload_sha,
        )
    )
    if existing is not None:
        return
    session.add(
        SourceRecord(
            paper_id=paper.paper_id,
            source=source,
            adapter_revision=meta.adapter_revision,
            license=meta.license,
            source_updated_at=meta.source_updated_at,
            raw_payload=payload,
            payload_sha256=payload_sha,
        )
    )


def _truncate_payload(raw_source: dict | None) -> dict | None:
    if raw_source is None:
        return None
    encoded = json.dumps(raw_source, sort_keys=True, default=str)
    if len(encoded.encode("utf-8")) <= _MAX_PAYLOAD_BYTES:
        return raw_source
    return {
        "_truncated": True,
        "original_bytes": len(encoded.encode("utf-8")),
        "payload": encoded[:_MAX_PAYLOAD_BYTES],
    }


def _payload_sha(source: str | None, payload: dict | None, license_uri: str | None) -> str:
    encoded = json.dumps(
        {"source": source, "license": license_uri, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _initialize_version(paper: Paper, content_hash: str) -> None:
    paper.version = "1"
    paper.content_hash = content_hash


def _record_version_if_changed(
    session: Session,
    paper: Paper,
    meta: PaperMetadata,
    content_hash: str,
) -> None:
    if not paper.version:
        _initialize_version(paper, content_hash)
        return

    changed_fields = _changed_fields(paper, meta)
    if paper.content_hash != content_hash and _should_version_content_hash_change(paper, meta):
        changed_fields.append("content_hash")
    if not changed_fields:
        paper.content_hash = content_hash
        return

    version = str(_next_version(paper.version))
    paper.version = version
    paper.content_hash = content_hash
    session.add(
        PaperVersion(
            paper_id=paper.paper_id,
            version=version,
            changed_fields=changed_fields,
        )
    )


def _changed_fields(paper: Paper, meta: PaperMetadata) -> list[str]:
    changed: list[str] = []
    for field in VERSIONED_FIELDS:
        value = getattr(meta, field)
        if field == "authors" and not value:
            continue
        if value is None:
            continue
        if getattr(paper, field) != value:
            changed.append(field)
    return changed


def _should_version_content_hash_change(paper: Paper, meta: PaperMetadata) -> bool:
    if paper.pdf_hash or paper.pdf_path:
        return True
    return _changed_fields(paper, meta) != []


def _next_version(version: str) -> int:
    try:
        return int(version) + 1
    except ValueError:
        return 1


def _metadata_hash(meta: PaperMetadata) -> str:
    payload: dict[str, Any] = {
        "title": _normalize_scalar(meta.title),
        "abstract": _normalize_scalar(meta.abstract),
        "year": meta.year,
        "venue": _normalize_scalar(meta.venue),
        "authors": [_normalize_scalar(author) for author in meta.authors],
        "doi": _normalize_scalar(meta.doi),
        "arxiv_id": _normalize_scalar(meta.arxiv_id),
        "source": _normalize_scalar(meta.source),
        "external_ids": {
            str(key).lower(): _normalize_scalar(value)
            for key, value in sorted(meta.external_ids.items())
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _normalize_scalar(value: object) -> object:
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _existing_pdf_content_hash(paper: Paper | None) -> str | None:
    if paper is None or not paper.pdf_path:
        return None
    path = Path(paper.pdf_path)
    if not path.exists():
        return None
    return _sha256(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
