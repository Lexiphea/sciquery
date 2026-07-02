from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchFilters(StrictModel):
    categories: list[str] = Field(default_factory=list, max_length=50)
    year_from: int | None = Field(default=None, ge=1991, le=2100)
    year_to: int | None = Field(default=None, ge=1991, le=2100)
    ready_only: bool = True
    full_text_required: bool = False

    @model_validator(mode="after")
    def check_years(self) -> "SearchFilters":
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("year_from must be <= year_to")
        return self


class GraphOptions(StrictModel):
    enabled: bool | None = None
    depth: int | None = Field(default=None, ge=0, le=2)


class SearchRequest(StrictModel):
    query: str = Field(min_length=3, max_length=2000)
    mode: Literal["fast", "balanced", "deep"] = "balanced"
    snapshot_id: UUID | None = None
    limit: int = Field(default=10, ge=1, le=50)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    graph: GraphOptions = Field(default_factory=GraphOptions)
    include_passages: bool = True
    client_timeout_ms: int | None = Field(default=None, ge=100, le=10000)


class PassageResponse(StrictModel):
    chunk_id: UUID
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    text: str
    score: float


class PaperSummary(StrictModel):
    paper_id: UUID
    paper_version_id: UUID
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str | None = None
    submitted_at: datetime | None = None
    updated_at: datetime | None = None
    categories: list[str]
    links: dict[str, HttpUrl]


class SearchResultResponse(StrictModel):
    rank: int = Field(ge=1)
    paper: PaperSummary
    final_score: float
    score_components: dict[str, float | None]
    matched_passages: list[PassageResponse]
    graph_paths: list[dict[str, Any]]
    explanation: str


class SearchDiagnostics(StrictModel):
    degraded_components: list[str]
    index_builds: dict[str, str]
    projection_watermarks: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)


class SearchResponse(StrictModel):
    search_run_id: UUID
    query: str
    mode: Literal["fast", "balanced", "deep"]
    snapshot_id: UUID
    results: list[SearchResultResponse]
    timing_ms: dict[str, float]
    diagnostics: SearchDiagnostics


class SynthesisCreateRequest(StrictModel):
    search_run_id: UUID | None = None
    query: str | None = Field(default=None, min_length=3, max_length=2000)
    selected_paper_ids: list[UUID] = Field(default_factory=list, max_length=20)
    intent: Literal["overview", "compare", "lineage", "evidence"] = "overview"
    max_sources: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def check_source(self) -> "SynthesisCreateRequest":
        if self.search_run_id is None and self.query is None:
            raise ValueError("search_run_id or query is required")
        return self


class SynthesisResponse(StrictModel):
    synthesis_id: UUID
    status: str
    evidence_package_id: UUID | None = None
    answer: str | None = None
    claims: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    verification: dict[str, Any] = Field(default_factory=dict)
    error: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime | None = None


class ArxivIngestionRequest(StrictModel):
    categories: list[str] = Field(min_length=1, max_length=50)
    date_from: datetime | None = None
    date_to: datetime | None = None
    query: str | None = Field(default=None, max_length=1000)
    max_records: int = Field(default=1000, ge=1, le=100000)
    max_pdfs: int = Field(default=1000, ge=0, le=20000)
    version_policy: Literal["latest", "all_observed"] = "latest"
    dry_run: bool = False


class JobResponse(StrictModel):
    job_id: UUID
    parent_job_id: UUID | None = None
    job_type: str
    status: str
    progress: dict[str, Any]
    stage: str | None = None
    attempt_count: int = 0
    max_attempts: int = 5
    next_run_at: datetime | None = None
    error_code: str | None = None
    error_detail: str | None = None
    created_at: datetime
    updated_at: datetime | None = None


class Problem(StrictModel):
    type: str
    title: str
    status: int
    code: str
    correlation_id: str
    detail: str | None = None
    retryable: bool = False
    retry_after_seconds: int | None = None
