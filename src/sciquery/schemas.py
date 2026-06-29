"""Pydantic domain and API schemas.

Subpackage-specific schemas (ParsedPaper, RetrievedItem, SynthesisResult, ...)
live in the corresponding ``base.py`` modules. This module holds the normalized
ingest form and the HTTP request/response contracts.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from sciquery.retrieval.base import RetrievalMode
from sciquery.synthesis.base import SynthesisResult


class PaperMetadata(BaseModel):
    """Normalized paper metadata produced by source adapters during ingestion."""

    title: str
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    source: str | None = None
    source_url: str | None = None
    pdf_url: str | None = None
    external_ids: dict[str, str] = Field(default_factory=dict)


# --- API requests ---------------------------------------------------------


class SearchRequest(BaseModel):
    query: str
    source: str | None = None
    max_results: int = 20


class SynthesizeRequest(BaseModel):
    query: str
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    top_k: int = 10
    expand_citations: bool = True
    max_hops: int = 2
    year_min: int | None = None
    year_max: int | None = None
    include_citation_contexts: bool = True
    output_format: str = "markdown"


# --- API responses --------------------------------------------------------


class SynthesizeResponse(SynthesisResult):
    """API response mirroring :class:`SynthesisResult`."""


class JobStatus(BaseModel):
    job_id: str
    source: str | None = None
    status: str
    papers_discovered: int = 0
    papers_downloaded: int = 0
    papers_processed: int = 0
    papers_failed: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_log: list[str] = Field(default_factory=list)


class PaperOut(BaseModel):
    paper_id: str
    title: str | None = None
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    source: str | None = None
    field_of_study: str | None = None
    external_ids: dict[str, str] = Field(default_factory=dict)


class ChunkOut(BaseModel):
    chunk_id: str
    paper_id: str
    section_name: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    chunk_index: int | None = None
    text: str
    token_count: int | None = None


class CitationOut(BaseModel):
    citation_id: str
    citing_paper_id: str
    cited_paper_id: str | None = None
    raw_reference: str | None = None
    normalized_title: str | None = None
    year: int | None = None
    doi: str | None = None
    citation_marker: str | None = None
    context_sentence: str | None = None
    section_name: str | None = None
    intent: str | None = None
    resolution_confidence: float | None = None
