"""SciQuery parsing subpackage."""

from __future__ import annotations

from sciquery.parsing.base import (
    BasePdfParser,
    CitationContext,
    ParsedPaper,
    RawReference,
    Section,
)
from sciquery.parsing.contexts import classify_intent, extract_citation_contexts
from sciquery.parsing.pipeline import parse_and_extract
from sciquery.parsing.pymupdf_parser import PyMuPdfParser
from sciquery.parsing.references import (
    CitationMarker,
    detect_markers,
    extract_references,
    link_markers,
)
from sciquery.parsing.resolve import ReferenceResolver, normalize_authors, normalize_title

__all__ = [
    "BasePdfParser",
    "CitationContext",
    "CitationMarker",
    "ParsedPaper",
    "PyMuPdfParser",
    "RawReference",
    "ReferenceResolver",
    "Section",
    "classify_intent",
    "detect_markers",
    "extract_citation_contexts",
    "extract_references",
    "link_markers",
    "normalize_authors",
    "normalize_title",
    "parse_and_extract",
]
