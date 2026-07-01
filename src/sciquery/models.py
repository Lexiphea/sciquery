from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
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
    arxiv_id: Mapped[str | None] = mapped_column(String)
    source: Mapped[str | None] = mapped_column(String)
    source_url: Mapped[str | None] = mapped_column(String)
    pdf_url: Mapped[str | None] = mapped_column(String)
    external_ids: Mapped[dict | None] = mapped_column(JSON)
    keywords: Mapped[list | None] = mapped_column(JSON)
    pdf_path: Mapped[str | None] = mapped_column(String)
    pdf_hash: Mapped[str | None] = mapped_column(String)
    language: Mapped[str | None] = mapped_column(String)
    field_of_study: Mapped[str | None] = mapped_column(String)
    version: Mapped[str | None] = mapped_column(String)
    metadata_confidence: Mapped[float | None] = mapped_column(Float)
    content_hash: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        default=_now, onupdate=_now, server_default=func.now()
    )

    __table_args__ = (
        Index("ix_papers_doi", "doi", unique=True),
        Index("ix_papers_arxiv_id", "arxiv_id", unique=True),
        Index("ix_papers_pdf_hash", "pdf_hash"),
        Index("ix_papers_content_hash", "content_hash"),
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
    completed_at: Mapped[datetime | None] = mapped_column()
    papers_discovered: Mapped[int] = mapped_column(Integer, default=0)
    papers_downloaded: Mapped[int] = mapped_column(Integer, default=0)
    papers_processed: Mapped[int] = mapped_column(Integer, default=0)
    papers_failed: Mapped[int] = mapped_column(Integer, default=0)
    error_log: Mapped[list | None] = mapped_column(JSON)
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


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    run_id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    benchmark_name: Mapped[str] = mapped_column(String)
    retrieval_mode: Mapped[str | None] = mapped_column(String)
    embedding_model: Mapped[str | None] = mapped_column(String)
    index_version: Mapped[str | None] = mapped_column(String)
    metrics: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=_now, server_default=func.now())
