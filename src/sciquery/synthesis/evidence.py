"""Immutable evidence package (FR-032).

A package is frozen and persisted *before* any provider call. It fixes the
source set with stable ``S1..Sn`` ids, per-snippet ``S1-C1`` span ids, per-span
content hashes, and a manifest hash over the canonical JSON. Nothing in a frozen
package may change after construction, so a synthesis attempt can be reproduced
and audited, and retries reuse the same package.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from sciquery.synthesis.base import SourceRef

EVIDENCE_VERSION = "1"
EVIDENCE_OPEN = f'<SCIQUERY_EVIDENCE version="{EVIDENCE_VERSION}">'
EVIDENCE_CLOSE = "</SCIQUERY_EVIDENCE>"
# Neutralized token substituted for any literal close-delimiter found inside
# untrusted evidence text, so a snippet cannot terminate the evidence block.
_ESCAPED_CLOSE = "<\\/SCIQUERY_EVIDENCE_NEUTRALIZED>"


class _Group(Protocol):
    citation_id: str
    source: SourceRef
    chunks: list[Any]


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(frozen=True)

    span_id: str
    chunk_id: str
    text: str
    text_sha256: str
    char_len: int
    passage_score: float | None = None


class EvidenceSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_id: str
    paper_id: str
    title: str | None = None
    authors: tuple[str, ...] = ()
    year: int | None = None
    doi: str | None = None
    retrieval_score: float | None = None
    spans: tuple[EvidenceSpan, ...] = ()


class EvidencePackage(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_package_id: str = Field(default_factory=lambda: str(uuid4()))
    schema_version: str = "1.0"
    question: str
    intent: str
    sources: tuple[EvidenceSource, ...] = ()
    budget: dict[str, int] = Field(default_factory=dict)
    retrieval_configuration_hash: str = ""
    manifest_sha256: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def valid_span_ids(self) -> dict[str, set[str]]:
        """Map ``source_id -> {span_id, ...}`` for referential-integrity checks."""

        return {
            source.source_id: {span.span_id for span in source.spans}
            for source in self.sources
        }

    def span_text(self, source_id: str, span_id: str) -> str | None:
        for source in self.sources:
            if source.source_id != source_id:
                continue
            for span in source.spans:
                if span.span_id == span_id:
                    return span.text
        return None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_evidence_package(
    question: str,
    groups: list[_Group],
    *,
    intent: str,
    max_sources: int,
    max_spans_per_source: int,
    max_evidence_tokens: int,
) -> EvidencePackage:
    """Freeze ``groups`` into an immutable package with stable ids and hashes."""

    sources: list[EvidenceSource] = []
    for group in groups[:max_sources]:
        spans: list[EvidenceSpan] = []
        for span_index, chunk in enumerate(group.chunks[:max_spans_per_source], start=1):
            text = getattr(chunk, "text", "") or ""
            span_id = f"{group.citation_id}-C{span_index}"
            spans.append(
                EvidenceSpan(
                    span_id=span_id,
                    chunk_id=getattr(chunk, "chunk_id", None) or span_id,
                    text=text,
                    text_sha256=_sha256(text),
                    char_len=len(text),
                    passage_score=getattr(chunk, "score", None),
                )
            )
        source = group.source
        sources.append(
            EvidenceSource(
                source_id=group.citation_id,
                paper_id=source.paper_id,
                title=source.title,
                authors=tuple(source.authors),
                year=source.year,
                doi=source.doi,
                retrieval_score=source.retrieval_score,
                spans=tuple(spans),
            )
        )

    budget = {
        "max_sources": max_sources,
        "max_spans_per_source": max_spans_per_source,
        "max_evidence_tokens": max_evidence_tokens,
        "used_sources": len(sources),
        "used_spans": sum(len(source.spans) for source in sources),
    }
    config_hash = _sha256(
        json.dumps(
            {"sources": [source.source_id for source in sources], "budget": budget},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    manifest_payload = json.dumps(
        {
            "question": question,
            "intent": intent,
            "budget": budget,
            "sources": [source.model_dump(mode="json") for source in sources],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return EvidencePackage(
        question=question,
        intent=intent,
        sources=tuple(sources),
        budget=budget,
        retrieval_configuration_hash=config_hash,
        manifest_sha256=_sha256(manifest_payload),
    )


def evidence_json(package: EvidencePackage) -> str:
    """Canonical JSON array of sources and spans, with close-delimiter escaping."""

    payload = [
        {
            "source_id": source.source_id,
            "title": source.title,
            "authors": list(source.authors),
            "year": source.year,
            "doi": source.doi,
            "spans": [
                {
                    "span_id": span.span_id,
                    "text": span.text.replace(EVIDENCE_CLOSE, _ESCAPED_CLOSE),
                }
                for span in source.spans
            ],
        }
        for source in package.sources
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def render_evidence_envelope(package: EvidencePackage) -> str:
    """Wrap the canonical evidence JSON in delimited, clearly-untrusted markers."""

    return f"{EVIDENCE_OPEN}\n{evidence_json(package)}\n{EVIDENCE_CLOSE}"
