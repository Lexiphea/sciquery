"""PDF parsing interface and parsed-document schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field


class Section(BaseModel):
    name: str
    text: str
    page_start: int | None = None
    page_end: int | None = None


class RawReference(BaseModel):
    raw_text: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    marker: str | None = None
    extraction_confidence: float | None = None
    resolution_confidence: float | None = None


class CitationContext(BaseModel):
    marker: str
    sentence: str | None = None
    paragraph: str | None = None
    section_name: str | None = None
    intent: str | None = None


class ParsedPaper(BaseModel):
    title: str | None = None
    title_source: str | None = None
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    sections: list[Section] = Field(default_factory=list)
    references: list[RawReference] = Field(default_factory=list)
    citation_contexts: list[CitationContext] = Field(default_factory=list)
    language: str | None = None
    parse_confidence: float | None = None
    parse_duration_ms: float | None = None


class BasePdfParser(ABC):
    """Extracts structured content from a PDF file."""

    @abstractmethod
    def parse(self, pdf_path: Path) -> ParsedPaper:
        """Parse ``pdf_path`` into a :class:`ParsedPaper`."""
