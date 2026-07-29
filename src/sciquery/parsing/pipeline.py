from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

from sqlalchemy.orm import Session

from sciquery.models import ParserRun
from sciquery.parsing.base import ParsedPaper, RawReference, Section
from sciquery.parsing.contexts import extract_citation_contexts
from sciquery.parsing.pymupdf_parser import PyMuPdfParser
from sciquery.parsing.references import detect_markers, extract_references, link_markers
from sciquery.parsing.resolve import ReferenceResolver

logger = logging.getLogger(__name__)

# Parser identity recorded on every ParserRun (FR-018) so a parse can be
# reproduced and re-run after a revision. PyMuPDF is the fallback (non-scholarly)
# parser; the run is marked distinctly when only its degraded path produced text.
PARSER_NAME = "pymupdf"
PARSER_REVISION = "pymupdf-2026-07-29.3"
# Below this parse confidence, or with no structured body sections, the output
# is treated as fallback-only (empty/image-only or unstructured PDF).
_FALLBACK_CONFIDENCE = 0.2


def parse_and_extract(
    pdf_path: Path,
    resolver: ReferenceResolver | None = None,
    *,
    session: Session | None = None,
    paper_id: str | None = None,
) -> ParsedPaper:
    started = time.perf_counter()
    parsed = PyMuPdfParser().parse(pdf_path)
    duration_ms = (time.perf_counter() - started) * 1000
    body_sections = [section for section in parsed.sections if section.name.lower() != "references"]
    references = _references(parsed.sections, parsed.references)
    markers = link_markers(detect_markers(_body_text(body_sections)), references)
    contexts = extract_citation_contexts(body_sections, markers)

    if resolver is not None:
        references = [_resolve_reference(reference, resolver) for reference in references]

    result = ParsedPaper(
        title=parsed.title,
        title_source=parsed.title_source,
        authors=parsed.authors,
        doi=parsed.doi,
        arxiv_id=parsed.arxiv_id,
        sections=parsed.sections,
        references=references,
        citation_contexts=contexts,
        language=parsed.language,
        parse_confidence=parsed.parse_confidence,
        parse_duration_ms=round(duration_ms, 3),
    )
    if session is not None:
        _record_parser_run(
            session, pdf_path, result, body_sections, references, duration_ms, paper_id
        )
    return result


def record_parser_run(
    session: Session,
    pdf_path: Path,
    parsed: ParsedPaper,
    paper_id: str | None,
) -> ParserRun:
    """Record a ParserRun for a parse that happened without a session.

    The ingestion flow parses before the paper row exists (and outside any DB
    transaction), so the run is recorded post-upsert from the ParsedPaper.
    """
    body_sections = [section for section in parsed.sections if section.name.lower() != "references"]
    return _record_parser_run(
        session,
        pdf_path,
        parsed,
        body_sections,
        parsed.references,
        parsed.parse_duration_ms or 0.0,
        paper_id,
    )


def _record_parser_run(
    session: Session,
    pdf_path: Path,
    result: ParsedPaper,
    body_sections: list[Section],
    references: list[RawReference],
    duration_ms: float,
    paper_id: str | None,
) -> ParserRun:
    """Persist a ParserRun row for one parse (FR-018).

    The fallback path (no structured sections or low confidence) is recorded
    distinctly via ``fallback`` and a suffixed parser name so re-runs after a
    parser revision can be stratified by quality.
    """
    confidence = result.parse_confidence or 0.0
    fallback = not body_sections or confidence < _FALLBACK_CONFIDENCE
    warnings: list[str] = []
    if not body_sections:
        warnings.append("no_structured_sections")
    if not references:
        warnings.append("no_references")
    if confidence < _FALLBACK_CONFIDENCE:
        warnings.append("low_parse_confidence")
    run = ParserRun(
        paper_id=paper_id,
        parser_name=f"{PARSER_NAME}-fallback" if fallback else PARSER_NAME,
        parser_revision=PARSER_REVISION,
        input_sha256=_file_sha256(pdf_path),
        output_hash=_output_hash(result),
        warnings=warnings,
        duration_ms=round(duration_ms, 3),
        quality_flags={
            "section_count": len(body_sections),
            "reference_count": len(references),
            "language": result.language,
        },
        confidence=confidence,
        fallback=fallback,
    )
    session.add(run)
    session.flush()
    return run


def _file_sha256(pdf_path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with Path(pdf_path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _output_hash(result: ParsedPaper) -> str:
    payload = json.dumps(
        {
            "title": result.title,
            "title_source": result.title_source,
            "authors": result.authors,
            "doi": result.doi,
            "arxiv_id": result.arxiv_id,
            "sections": [section.text for section in result.sections],
            "references": [reference.raw_text for reference in result.references],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
