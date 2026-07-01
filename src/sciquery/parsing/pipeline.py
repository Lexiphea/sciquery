from __future__ import annotations

import logging
from pathlib import Path

from sciquery.parsing.base import ParsedPaper, RawReference, Section
from sciquery.parsing.contexts import extract_citation_contexts
from sciquery.parsing.pymupdf_parser import PyMuPdfParser
from sciquery.parsing.references import detect_markers, extract_references, link_markers
from sciquery.parsing.resolve import ReferenceResolver

logger = logging.getLogger(__name__)


def parse_and_extract(pdf_path: Path, resolver: ReferenceResolver | None = None) -> ParsedPaper:
    parsed = PyMuPdfParser().parse(pdf_path)
    body_sections = [section for section in parsed.sections if section.name.lower() != "references"]
    references = _references(parsed.sections, parsed.references)
    markers = link_markers(detect_markers(_body_text(body_sections)), references)
    contexts = extract_citation_contexts(body_sections, markers)

    if resolver is not None:
        references = [_resolve_reference(reference, resolver) for reference in references]

    return ParsedPaper(
        sections=parsed.sections,
        references=references,
        citation_contexts=contexts,
        language=parsed.language,
        parse_confidence=parsed.parse_confidence,
    )


def _references(
    sections: list[Section], parsed_references: list[RawReference]
) -> list[RawReference]:
    references_text = next(
        (section.text for section in sections if section.name.lower() == "references"), ""
    )
    return extract_references(references_text) if references_text else parsed_references


def _body_text(sections: list[Section]) -> str:
    return "\n\n".join(section.text for section in sections)


def _resolve_reference(reference: RawReference, resolver: ReferenceResolver) -> RawReference:
    try:
        resolved = resolver.resolve(reference)
    except Exception as exc:
        logger.warning("reference resolution failed: %s", exc)
        return reference
    update = {
        "doi": resolved.get("doi") or reference.doi,
        "title": resolved.get("title") or reference.title,
        "venue": resolved.get("venue") or reference.venue,
        "year": resolved.get("year") or reference.year,
        "resolution_confidence": resolved.get("resolution_confidence", 0.0),
    }
    return reference.model_copy(update=update)
