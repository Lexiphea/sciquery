from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    paper_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    title: Mapped[str | None] = mapped_column(Text)
    abstract: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list | None] = mapped_column(JSON)
    venue: Mapped[str | None] = mapped_column(String)
    year: Mapped[int | None] = mapped_column(Integer)
    doi: Mapped[str | None] = mapped_column(String)
    doi_key: Mapped[str | None] = mapped_column(String)
    arxiv_id: Mapped[str | None] = mapped_column(String)
    arxiv_id_key: Mapped[str | None] = mapped_column(String)
    source: Mapped[str | None] = mapped_column(String)
    source_url: Mapped[str | None] = mapped_column(String)
    pdf_url: Mapped[str | None] = mapped_column(String)
    external_ids: Mapped[dict | None] = mapped_column(JSON)
    keywords: Mapped[list | None] = mapped_column(JSON)
    pdf_hash: Mapped[str | None] = mapped_column(String)
    language: Mapped[str | None] = mapped_column(String)
    field_of_study: Mapped[str | None] = mapped_column(String)
    version: Mapped[str | None] = mapped_column(String)
    metadata_confidence: Mapped[float | None] = mapped_column(Float)
    content_hash: Mapped[str | None] = mapped_column(String)
    # Ingestion lineage (FR-013/FR-014): source-provided license and update
    # timestamp, the active arXiv source version, and an append-only history of
    # observed versions ({version, seen_at, source_updated_at}).
    license: Mapped[str | None] = mapped_column(String)
    source_updated_at: Mapped[datetime | None] = mapped_column()
    arxiv_version: Mapped[str | None] = mapped_column(String)
    version_history: Mapped[list | None] = mapped_column(JSON)
    # Local reading state, owned by the reader rather than by any source: where
    # the paper sits in the unread/reading/read cycle and the page last opened.
    reading_status: Mapped[str] = mapped_column(String, default="unread", server_default="unread")
    last_page: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        default=_now, onupdate=_now, server_default=func.now()
    )

    __table_args__ = (
        Index("ix_papers_doi", "doi"),
        Index("ix_papers_doi_key", "doi_key", unique=True),
        Index("ix_papers_arxiv_id", "arxiv_id"),
        Index("ix_papers_arxiv_id_key", "arxiv_id_key", unique=True),
        Index("ix_papers_pdf_hash", "pdf_hash"),
        Index("ix_papers_content_hash", "content_hash"),
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str | None] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    # Multi-paper comparison scope: the 2-3 papers a comparison conversation is
    # pinned to. Mutually exclusive with paper_id — a comparison is corpus-wide
    # in the sense that no single paper owns it, with a declared focus instead.
    paper_ids: Mapped[list | None] = mapped_column(JSON)
    title: Mapped[str] = mapped_column(String(80), default="New conversation")
    pi_session_id: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        default=_now, onupdate=_now, server_default=func.now(), index=True
    )
    archived: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id"), index=True)
    role: Mapped[str] = mapped_column(String)
    text: Mapped[str] = mapped_column(Text)
    sources: Mapped[list | None] = mapped_column(JSON)
    steps_summary: Mapped[list | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class Highlight(Base):
    """A reader's tagged passage in a paper's PDF (F13).

    Anchored by text quote, never by byte offset: the PDF is a content-addressed
    blob that is never rewritten, so a highlight lives beside the file instead of
    inside it. ``prefix``/``suffix`` are short slices of the surrounding text,
    used only to pick the right occurrence when the quote appears more than once
    on the page. A quote the reader can no longer find (a re-parse, a replaced
    PDF) is orphaned — still listed, simply not painted.
    """

    __tablename__ = "highlights"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    page: Mapped[int] = mapped_column(Integer)
    quote: Mapped[str] = mapped_column(Text)
    prefix: Mapped[str | None] = mapped_column(String)
    suffix: Mapped[str | None] = mapped_column(String)
    tag: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class Note(Base):
    """A reader's own written note on a paper, or on one of its highlights (F14).

    Notes are the reader thinking, not evidence the corpus produced, so they are
    embedded into their *own* index namespace (``notes``). Chat may retrieve and
    cite them through ``search_my_notes``; ``/search`` and ``/synthesize`` have no
    path into that namespace, which is what keeps a formal report from citing the
    reader back at themselves.

    ``highlight_id`` is nullable: a note either annotates one highlight or stands
    alone on the paper. It is never a second copy of the quote -- the highlight
    still owns the passage.
    """

    __tablename__ = "notes"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    highlight_id: Mapped[str | None] = mapped_column(ForeignKey("highlights.id"), index=True)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        default=_now, onupdate=_now, server_default=func.now()
    )


class PaperVersion(Base):
    __tablename__ = "paper_versions"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    version: Mapped[str] = mapped_column(String)
    changed_fields: Mapped[list | None] = mapped_column(JSON)
    recorded_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class Chunk(Base):
    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    section_name: Mapped[str | None] = mapped_column(String)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    chunk_index: Mapped[int | None] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int | None] = mapped_column(Integer)
    embedding_id: Mapped[int | None] = mapped_column(Integer, index=True)
    embedding_model: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class Citation(Base):
    __tablename__ = "citations"

    citation_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    citing_paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    cited_paper_id: Mapped[str | None] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    raw_reference: Mapped[str | None] = mapped_column(Text)
    normalized_title: Mapped[str | None] = mapped_column(Text)
    normalized_authors: Mapped[list | None] = mapped_column(JSON)
    year: Mapped[int | None] = mapped_column(Integer)
    doi: Mapped[str | None] = mapped_column(String)
    venue: Mapped[str | None] = mapped_column(String)
    citation_marker: Mapped[str | None] = mapped_column(String)
    context_sentence: Mapped[str | None] = mapped_column(Text)
    context_paragraph: Mapped[str | None] = mapped_column(Text)
    section_name: Mapped[str | None] = mapped_column(String)
    intent: Mapped[str | None] = mapped_column(String)
    extraction_confidence: Mapped[float | None] = mapped_column(Float)
    resolution_confidence: Mapped[float | None] = mapped_column(Float)
    resolution_method: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class GraphEdge(Base):
    __tablename__ = "graph_edges"

    edge_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    source_node_id: Mapped[str] = mapped_column(String, index=True)
    target_node_id: Mapped[str] = mapped_column(String, index=True)
    edge_type: Mapped[str] = mapped_column(String, index=True)
    weight: Mapped[float | None] = mapped_column(Float)
    evidence: Mapped[dict | list | None] = mapped_column(JSON)
    confidence: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"

    job_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    source: Mapped[str | None] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="pending")
    params: Mapped[dict | None] = mapped_column(JSON)
    started_at: Mapped[datetime | None] = mapped_column()
    heartbeat_at: Mapped[datetime | None] = mapped_column()
    completed_at: Mapped[datetime | None] = mapped_column()
    papers_discovered: Mapped[int] = mapped_column(Integer, default=0)
    papers_downloaded: Mapped[int] = mapped_column(Integer, default=0)
    papers_processed: Mapped[int] = mapped_column(Integer, default=0)
    papers_failed: Mapped[int] = mapped_column(Integer, default=0)
    error_log: Mapped[list | None] = mapped_column(JSON)
    stage: Mapped[str | None] = mapped_column(String)
    attempt: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    failure_code: Mapped[str | None] = mapped_column(String)
    retry_eligible: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    quarantined: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    cursor: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class ScheduledQuery(Base):
    __tablename__ = "scheduled_queries"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    source: Mapped[str] = mapped_column(String)
    query: Mapped[str] = mapped_column(Text)
    max_results: Mapped[int] = mapped_column(Integer, default=20)
    interval_hours: Mapped[int] = mapped_column(Integer, default=24)
    last_run_at: Mapped[datetime | None] = mapped_column()
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class DigestItem(Base):
    """One recent arXiv listing awaiting a human verdict (F15).

    The digest is a review queue, not an ingestion path: a row here means the
    paper was *seen* near the corpus, scored for closeness to it, and is waiting
    for an explicit accept. ``arxiv_id`` is the normalized base id and is unique,
    which is what keeps a later fetch from re-surfacing a dismissed candidate.
    """

    __tablename__ = "digest_items"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    arxiv_id: Mapped[str] = mapped_column(String)
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[list | None] = mapped_column(JSON)
    year: Mapped[int | None] = mapped_column(Integer)
    abstract: Mapped[str | None] = mapped_column(Text)
    categories: Mapped[list | None] = mapped_column(JSON)
    # None when the corpus has no paper-level vectors to compare against yet.
    score: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String, default="pending", server_default="pending")
    fetched_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())

    __table_args__ = (
        Index("ix_digest_items_arxiv_id", "arxiv_id", unique=True),
        Index("ix_digest_items_status", "status"),
    )


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    run_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    benchmark_name: Mapped[str] = mapped_column(String)
    retrieval_mode: Mapped[str | None] = mapped_column(String)
    embedding_model: Mapped[str | None] = mapped_column(String)
    index_version: Mapped[str | None] = mapped_column(String)
    metrics: Mapped[dict | None] = mapped_column(JSON)
    code_commit: Mapped[str | None] = mapped_column(String)
    code_dirty: Mapped[bool | None] = mapped_column(Boolean)
    dataset_hash: Mapped[str | None] = mapped_column(String)
    config_hash: Mapped[str | None] = mapped_column(String)
    random_seed: Mapped[int | None] = mapped_column(Integer)
    hardware: Mapped[dict | None] = mapped_column(JSON)
    corpus_snapshot_id: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class SnapshotSealedError(RuntimeError):
    """Raised when attempting to mutate a sealed corpus snapshot."""


def compute_corpus_manifest(member_ids: Sequence[str]) -> tuple[str, int]:
    """SHA-256 over sorted, de-duplicated member identifiers plus their count.

    Returns ``(manifest_sha256, member_count)``. Deterministic for a given set
    of members regardless of input ordering or duplicates.
    """
    import hashlib
    import json as _json

    unique_sorted = sorted({str(member) for member in member_ids})
    payload = _json.dumps(
        {"members": unique_sorted, "count": len(unique_sorted)},
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest, len(unique_sorted)


class CorpusSnapshot(Base):
    __tablename__ = "corpus_snapshots"

    snapshot_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String)
    member_ids: Mapped[list] = mapped_column(JSON, default=list)
    member_count: Mapped[int] = mapped_column(Integer, default=0)
    manifest_sha256: Mapped[str | None] = mapped_column(String)
    sealed: Mapped[bool] = mapped_column(Boolean, default=False)
    sealed_at: Mapped[datetime | None] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())

    def set_members(self, member_ids: Sequence[str]) -> None:
        """Replace the member list and recompute the manifest. Rejects sealed."""
        if self.sealed:
            msg = f"corpus snapshot {self.snapshot_id} is sealed and cannot be modified"
            raise SnapshotSealedError(msg)
        ids = sorted({str(member) for member in member_ids})
        self.member_ids = ids
        self.manifest_sha256, self.member_count = compute_corpus_manifest(ids)

    def seal(self) -> None:
        """Freeze the manifest and mark the snapshot immutable."""
        if self.sealed:
            msg = f"corpus snapshot {self.snapshot_id} is already sealed"
            raise SnapshotSealedError(msg)
        self.manifest_sha256, self.member_count = compute_corpus_manifest(self.member_ids or [])
        self.sealed = True
        self.sealed_at = _now()


class EvidencePackageRecord(Base):
    """Immutable evidence package frozen before a synthesis provider call.

    Persisting the frozen source/span set with content hashes and a manifest
    hash (FR-032) makes each synthesis attempt reproducible and auditable, and
    lets retries reuse the exact same evidence.
    """

    __tablename__ = "evidence_packages"

    evidence_package_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    search_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("search_runs.search_run_id"), index=True
    )
    schema_version: Mapped[str] = mapped_column(String, default="1.0")
    question: Mapped[str] = mapped_column(Text)
    intent: Mapped[str | None] = mapped_column(String)
    sources: Mapped[list | None] = mapped_column(JSON)
    budget: Mapped[dict | None] = mapped_column(JSON)
    retrieval_configuration_hash: Mapped[str | None] = mapped_column(String)
    manifest_sha256: Mapped[str | None] = mapped_column(String, index=True)
    source_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class SearchRun(Base):
    """Provenance for a single /search request.

    Stores a query hash (never the raw text), the operating and ablation modes,
    per-stage timings, degradation diagnostics, and the model/index revisions
    used, so a result set can be reproduced and audited.
    """

    __tablename__ = "search_runs"

    search_run_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    query_hash: Mapped[str] = mapped_column(String, index=True)
    operating_mode: Mapped[str] = mapped_column(String)
    retrieval_mode: Mapped[str | None] = mapped_column(String)
    top_k: Mapped[int | None] = mapped_column(Integer)
    result_count: Mapped[int] = mapped_column(Integer, default=0)
    stage_timings_ms: Mapped[dict | None] = mapped_column(JSON)
    diagnostics: Mapped[dict | None] = mapped_column(JSON)
    embedding_model: Mapped[str | None] = mapped_column(String)
    index_revision: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class SourceRecord(Base):
    """Raw source API response captured per paper ingest (FR-014).

    Preserves the unnormalized payload (truncated to a sane cap), the source
    license URI/code, the source update timestamp, and the adapter revision so
    a paper's provenance can be audited and re-normalized after an adapter
    change. Deduplicated on ``payload_sha256`` so re-ingesting an identical
    response (or the metadata-then-PDF double upsert) records a single row.
    """

    __tablename__ = "source_records"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id"), index=True)
    source: Mapped[str | None] = mapped_column(String)
    adapter_revision: Mapped[str | None] = mapped_column(String)
    license: Mapped[str | None] = mapped_column(String)
    source_updated_at: Mapped[datetime | None] = mapped_column()
    raw_payload: Mapped[dict | None] = mapped_column(JSON)
    payload_sha256: Mapped[str | None] = mapped_column(String, index=True)
    fetched_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class ParserRun(Base):
    """Provenance for a single PDF parse (FR-018).

    Records the parser name/revision, input and normalized-output hashes,
    warnings, duration, quality flags, confidence, and whether the fallback
    (non-structured) path produced the output, so a parse can be reproduced and
    re-run after a parser revision. ``paper_id`` is nullable because a parse may
    run before its paper row is linked.
    """

    __tablename__ = "parser_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    paper_id: Mapped[str | None] = mapped_column(String, index=True)
    parser_name: Mapped[str] = mapped_column(String)
    parser_revision: Mapped[str | None] = mapped_column(String)
    input_sha256: Mapped[str | None] = mapped_column(String, index=True)
    output_hash: Mapped[str | None] = mapped_column(String)
    warnings: Mapped[list | None] = mapped_column(JSON)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    quality_flags: Mapped[dict | None] = mapped_column(JSON)
    confidence: Mapped[float | None] = mapped_column(Float)
    fallback: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())


class SynthesisJob(Base):
    """Async synthesis job resource (FR-031/FR-040).

    Backs ``POST /synthesize/jobs`` so a long synthesis runs off the request
    path. Provenance parity with :class:`SearchRun` keeps a durable
    ``query_hash`` (never the raw text at rest). ``query_text`` is a transient
    execution input held only while the job is ``pending``/``running`` and
    nulled on any terminal transition, so no full query survives in the durable
    record -- matching PRIVACY-AND-LOGGING-POLICY.md's "default persistence
    stores a SHA-256 query hash". ``params`` holds the non-sensitive request
    fields; ``result`` is the same payload the sync ``/synthesize`` returns.
    ``cancel_requested`` is the cooperative-cancel flag checked by the runner.
    """

    __tablename__ = "synthesis_jobs"

    job_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    status: Mapped[str] = mapped_column(String, default="pending")
    query_hash: Mapped[str] = mapped_column(String, index=True)
    query_text: Mapped[str | None] = mapped_column(Text)
    params: Mapped[dict | None] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    failure_code: Mapped[str | None] = mapped_column(String)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column()
    finished_at: Mapped[datetime | None] = mapped_column()


class IdempotencyRecord(Base):
    """Durable ``Idempotency-Key`` record shared across API and worker processes.

    The primary key ``(key, method, path)`` scopes a key to a single endpoint. A
    replay returns the cached ``status_code``/``response_body``; a reuse with a
    different ``body_sha256`` is a conflict (409). Rows older than the middleware
    TTL are treated as absent and cleaned up opportunistically.
    """

    __tablename__ = "idempotency_records"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    method: Mapped[str] = mapped_column(String, primary_key=True)
    path: Mapped[str] = mapped_column(String, primary_key=True)
    body_sha256: Mapped[str] = mapped_column(String)
    status_code: Mapped[int] = mapped_column(Integer)
    response_body: Mapped[bytes] = mapped_column(LargeBinary)
    content_type: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
