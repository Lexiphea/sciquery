from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from sciquery.retrieval.base import OperatingMode, RetrievalMode, RetrievedItem
from sciquery.synthesis.base import SynthesisResult


class SearchFilters(BaseModel):
    """Typed candidate filters applied at the ANN layer (dense) and post-hoc
    (sparse/graph). ``categories`` matches persisted ``field_of_study``/
    ``keywords`` (Paper has no dedicated categories column)."""

    paper_id: str | None = None
    year_min: int | None = None
    year_max: int | None = None
    venue: str | None = None
    source: str | None = None
    categories: list[str] | None = None

    def to_filter_dict(self) -> dict[str, Any]:
        """Compact dict (only set fields) consumed by the retrieval service."""
        data: dict[str, Any] = {}
        if self.paper_id is not None:
            data["paper_id"] = self.paper_id
        if self.year_min is not None:
            data["year_min"] = self.year_min
        if self.year_max is not None:
            data["year_max"] = self.year_max
        if self.venue is not None:
            data["venue"] = self.venue
        if self.source is not None:
            data["source"] = self.source
        if self.categories:
            data["categories"] = list(self.categories)
        return data


class PaperMetadata(BaseModel):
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
    keywords: list[str] = Field(default_factory=list)
    # Ingestion lineage (FR-013/FR-014). ``arxiv_id`` holds the base identifier;
    # ``arxiv_version`` carries the source version (``vN``) split from it so a
    # paper's identity keys on the base id. ``license``/``source_updated_at`` are
    # persisted onto the Paper; ``raw_source``/``adapter_revision`` feed the
    # SourceRecord audit row.
    arxiv_version: str | None = None
    license: str | None = None
    source_updated_at: datetime | None = None
    adapter_revision: str | None = None
    raw_source: dict | None = None


class SearchRequest(BaseModel):
    query: str
    source: str | None = None
    max_results: int = 20


class SearchDiagnostics(BaseModel):
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    candidate_counts: dict[str, int] = Field(default_factory=dict)
    degradations: list[str] = Field(default_factory=list)


class SearchRevisions(BaseModel):
    embedding_model: str | None = None
    index_revision: str | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    operating_mode: str
    search_run_id: str | None = None
    diagnostics: SearchDiagnostics = Field(default_factory=SearchDiagnostics)
    revisions: SearchRevisions = Field(default_factory=SearchRevisions)
    results: list[RetrievedItem] = Field(default_factory=list)


class SynthesizeRequest(BaseModel):
    query: str
    retrieval_mode: RetrievalMode = RetrievalMode.hybrid
    mode: OperatingMode | None = OperatingMode.balanced
    top_k: int = 10
    expand_citations: bool = True
    max_hops: int = 2
    year_min: int | None = None
    year_max: int | None = None
    venue: str | None = None
    categories: list[str] | None = None
    include_citation_contexts: bool = True
    output_format: str = "markdown"


class SynthesizeResponse(SynthesisResult):
    pass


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


ReadingStatus = Literal["unread", "reading", "read"]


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
    source_url: str | None = None
    pdf_url: str | None = None
    field_of_study: str | None = None
    external_ids: dict[str, str] = Field(default_factory=dict)
    keywords: list[str] = Field(default_factory=list)
    version: str | None = None
    content_hash: str | None = None
    # Ingestion lineage collected at ingest/enrichment time (FR-013/FR-014).
    # ``version_history`` entries are ``{version, seen_at, source_updated_at}``.
    license: str | None = None
    arxiv_version: str | None = None
    version_history: list[dict[str, Any]] = Field(default_factory=list)
    # Provider-reported citation count, read out of the newest SourceRecord
    # payload on single-paper reads. Left null by list responses so ``GET
    # /papers`` never fans out over per-paper source payloads.
    cited_by_count: int | None = None
    # Reader-owned state, not source metadata.
    reading_status: ReadingStatus = "unread"
    last_page: int | None = None


SimilarRelation = Literal["vector", "semantic", "cites", "cited_by"]


class SimilarPaperOut(BaseModel):
    """One neighbour of a paper, with the signal that surfaced it.

    ``score`` is the fused vector/edge similarity where a signal supplied one;
    citation-only neighbours carry no score.
    """

    paper_id: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    relation: SimilarRelation
    score: float | None = None


class PaperUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=500)
    authors: list[str] | None = None
    year: int | None = Field(default=None, ge=1000, le=3000)
    venue: str | None = Field(default=None, max_length=500)
    doi: str | None = Field(default=None, max_length=500)
    arxiv_id: str | None = Field(default=None, max_length=500)
    # Reading state. These are local to the reader, so they never take part in
    # the enrichment protection the metadata fields above drive.
    reading_status: ReadingStatus | None = None
    last_page: int | None = Field(default=None, ge=1)


# A fixed, small vocabulary rather than free-form labels: the point of a tag is
# that a corpus-wide list of "every claim I marked" means something.
HighlightTag = Literal["claim", "method", "result", "question", "todo"]

# Long enough to disambiguate a repeated quote on a page, short enough that the
# anchor never becomes a second copy of the passage.
HIGHLIGHT_CONTEXT_CHARS = 32


class HighlightCreate(BaseModel):
    """A passage the reader tagged, anchored by quote (F13).

    ``prefix``/``suffix`` are the text immediately before and after the quote on
    the page. They are hints, not identity: the client uses them to choose
    between repeated occurrences and ignores them otherwise.
    """

    page: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=4000)
    prefix: str | None = Field(default=None, max_length=HIGHLIGHT_CONTEXT_CHARS)
    suffix: str | None = Field(default=None, max_length=HIGHLIGHT_CONTEXT_CHARS)
    tag: HighlightTag

    @field_validator("quote")
    @classmethod
    def _quote_has_text(cls, value: str) -> str:
        quote = value.strip()
        if not quote:
            raise ValueError("quote must contain text")
        return quote


class HighlightUpdate(BaseModel):
    """Re-tagging a highlight (F13).

    Only the tag is editable: the quote is what the highlight *is*, so changing
    it would be a different passage rather than a correction. Re-reading a paper
    routinely changes what a passage counts as, though — a claim turns out to be
    a result — and that is what this is for.
    """

    tag: HighlightTag


class HighlightOut(BaseModel):
    id: str
    paper_id: str
    page: int
    quote: str
    prefix: str | None = None
    suffix: str | None = None
    tag: HighlightTag
    created_at: datetime


# Long enough for a paragraph of thinking, short enough that a note stays a note
# rather than becoming a second manuscript.
NOTE_MAX_CHARS = 4000


class NoteCreate(BaseModel):
    """A note the reader wrote (F14).

    ``highlight_id`` attaches the note to one highlight; omitted, the note stands
    alone on the paper. The referenced highlight must belong to the same paper --
    a note never reaches across papers.
    """

    text: str = Field(min_length=1, max_length=NOTE_MAX_CHARS)
    highlight_id: str | None = None

    @field_validator("text")
    @classmethod
    def _text_has_content(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("text must contain something")
        return text


class NoteUpdate(BaseModel):
    """A rewrite of a note's text. Clearing a note is a delete, not an update."""

    text: str = Field(min_length=1, max_length=NOTE_MAX_CHARS)

    @field_validator("text")
    @classmethod
    def _text_has_content(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("text must contain something")
        return text


class NoteOut(BaseModel):
    id: str
    paper_id: str
    highlight_id: str | None = None
    text: str
    created_at: datetime
    updated_at: datetime


class ChunkOut(BaseModel):
    """One chunk of a paper.

    ``preview`` is always present and carries a whitespace-collapsed opening of
    the chunk -- enough to render a section outline. ``text`` is the full body
    and is only filled in when the caller asks for it (``?full=true``).
    """

    chunk_id: str
    paper_id: str
    section_name: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    chunk_index: int | None = None
    preview: str
    text: str | None = None
    token_count: int | None = None


class ClaimPaperOut(BaseModel):
    """Paper identity carried by a claim-chain hop."""

    paper_id: str
    title: str | None = None
    year: int | None = None


HopDirection = Literal["forward", "reverse"]
PathDirection = Literal["forward", "reverse", "mixed"]


class ClaimHopOut(BaseModel):
    """One citation edge on a claim chain.

    ``citing``/``cited`` always follow the real citation direction. ``direction``
    says how that relates to the walk: ``forward`` when the hop moves from the
    requested ``from`` paper towards ``to`` along the citation, ``reverse`` when
    the citation points back against the walk. The quoted evidence is the
    highest-confidence ``Citation`` row for the pair; ``other_citations`` counts
    the remaining rows between the same two papers. All evidence fields are null
    when the graph has the edge but no citation row backs it.
    """

    citing: ClaimPaperOut
    cited: ClaimPaperOut
    direction: HopDirection
    citation_id: str | None = None
    context_sentence: str | None = None
    section_name: str | None = None
    intent: str | None = None
    resolution_confidence: float | None = None
    other_citations: int = 0


class ClaimPathOut(BaseModel):
    """Provenance chain between two papers, over citation edges only.

    ``path`` is the node sequence, always ordered from ``from_paper_id`` to
    ``to_paper_id``; ``hops[i]`` is the edge between ``path[i]`` and
    ``path[i + 1]``. ``direction`` summarises the hops (``forward`` when every
    hop cites onward, ``reverse`` when every hop cites back, ``mixed``
    otherwise) and is null when there are no hops.
    """

    from_paper_id: str
    to_paper_id: str
    reachable: bool
    direction: PathDirection | None = None
    hop_count: int
    max_hops: int
    path: list[str] = Field(default_factory=list)
    hops: list[ClaimHopOut] = Field(default_factory=list)


class CitationOut(BaseModel):
    citation_id: str
    citing_paper_id: str
    cited_paper_id: str | None = None
    raw_reference: str | None = None
    normalized_title: str | None = None
    year: int | None = None
    doi: str | None = None
    venue: str | None = None
    citation_marker: str | None = None
    context_sentence: str | None = None
    section_name: str | None = None
    intent: str | None = None
    resolution_confidence: float | None = None


DigestStatus = Literal["pending", "accepted", "dismissed"]


class DigestItemOut(BaseModel):
    """One arXiv candidate in the review queue.

    ``score`` is closeness to the corpus (max cosine similarity against the
    paper-level index), null when the corpus has no vectors to compare against.
    ``paper_id`` is set only once the candidate has been accepted and ingested.
    """

    id: str
    arxiv_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str | None = None
    categories: list[str] = Field(default_factory=list)
    score: float | None = None
    status: DigestStatus
    fetched_at: datetime
    paper_id: str | None = None


class DigestListOut(BaseModel):
    """The queue slice for one status, plus the whole queue's tallies."""

    items: list[DigestItemOut] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class DigestFetchOut(BaseModel):
    """What one fetch did: what it looked at, kept, and deliberately skipped."""

    categories: list[str] = Field(default_factory=list)
    fetched: int = 0
    added: int = 0
    skipped_in_corpus: int = 0
    skipped_seen: int = 0
