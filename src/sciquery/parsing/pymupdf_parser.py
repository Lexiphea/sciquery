from __future__ import annotations

import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import TypeVar

import fitz

from sciquery.parsing.base import BasePdfParser, ParsedPaper, Section
from sciquery.parsing.references import extract_references

_T = TypeVar("_T")


class ParseTimeoutError(TimeoutError):
    """Raised when PDF parsing exceeds its wall-clock budget."""

    failure_code = "parse_timeout"


def _run_with_timeout(fn, timeout_seconds: float | None):
    """Run ``fn`` on a daemon thread and abort if it exceeds ``timeout_seconds``.

    PyMuPDF work happens in C and cannot be interrupted by signals off the main
    thread, so a non-finishing parse is abandoned (its daemon thread is left to
    exit) and surfaced as :class:`ParseTimeoutError` rather than hanging.
    """
    if not timeout_seconds or timeout_seconds <= 0:
        return fn()
    result: object = None
    error: BaseException | None = None

    def target() -> None:
        nonlocal result, error
        try:
            result = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            error = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        raise ParseTimeoutError(f"PDF parse exceeded {timeout_seconds}s")
    if error is not None:
        raise error
    return result


def _default_parse_timeout() -> float:
    from sciquery.config import get_settings

    return get_settings().parsing_timeout_seconds


COMMON_HEADINGS = {
    "abstract",
    "introduction",
    "related work",
    "method",
    "methods",
    "methodology",
    "experiments",
    "experiment",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "references",
}
ENGLISH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "we",
    "with",
}


class PyMuPdfParser(BasePdfParser):
    def __init__(self, timeout_seconds: float | None = None) -> None:
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else _default_parse_timeout()
        )

    def parse(self, pdf_path: Path) -> ParsedPaper:
        return _run_with_timeout(lambda: self._parse(pdf_path), self.timeout_seconds)

    def _parse(self, pdf_path: Path) -> ParsedPaper:
        pages = _extract_page_lines(pdf_path)
        cleaned_pages = _clean_pages(pages)
        sections = _detect_sections(cleaned_pages)
        full_text = "\n\n".join(section.text for section in sections)
        references_text = _references_text(sections)
        references = extract_references(references_text) if references_text else []
        return ParsedPaper(
            sections=sections,
            references=references,
            language=_detect_language(full_text),
            parse_confidence=_parse_confidence(sections, full_text, references),
        )


def _extract_page_lines(pdf_path: Path) -> list[list[str]]:
    with fitz.open(pdf_path) as doc:
        return [page.get_text("text").splitlines() for page in doc]


def _clean_pages(pages: list[list[str]]) -> list[list[str]]:
    repeated = _repeated_lines(pages)
    cleaned: list[list[str]] = []
    for page in pages:
        lines = []
        for line in page:
            normalized = _line_key(line)
            if not normalized or normalized in repeated or _is_page_number(normalized):
                continue
            lines.append(re.sub(r"\s+", " ", line).strip())
        cleaned.append(_repair_hyphenation(lines))
    return cleaned


def _detect_sections(pages: list[list[str]]) -> list[Section]:
    sections: list[Section] = []
    current_name: str | None = None
    current_lines: list[str] = []
    page_start: int | None = None
    page_end: int | None = None

    def flush() -> None:
        nonlocal current_name, current_lines, page_start, page_end
        if current_name and current_lines:
            sections.append(
                Section(
                    name=current_name,
                    text=_clean_section_text(current_lines),
                    page_start=page_start,
                    page_end=page_end,
                )
            )
        current_lines = []

    for page_index, lines in enumerate(pages, start=1):
        for line in lines:
            heading = _heading_name(line)
            if heading:
                flush()
                current_name = heading
                page_start = page_index
                page_end = page_index
                continue
            if current_name is None:
                continue
            current_lines.append(line)
            page_end = page_index
    flush()
    return sections


def _heading_name(line: str) -> str | None:
    stripped = line.strip()
    if len(stripped) > 90:
        return None

    normalized = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", stripped).strip(" :").lower()
    if normalized in COMMON_HEADINGS:
        return _title_heading(normalized)

    numbered = re.match(r"^\d+(?:\.\d+)*\.?\s+(.+)$", stripped)
    if numbered:
        candidate = numbered.group(1).strip(" :")
        words = candidate.split()
        if 1 <= len(words) <= 8 and not stripped.endswith("."):
            return _title_heading(candidate.lower())
    return None


def _title_heading(name: str) -> str:
    words = {"and", "of", "the", "in", "on"}
    return " ".join(word if word in words else word.capitalize() for word in name.split())


def _clean_section_text(lines: list[str]) -> str:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line.strip():
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))
    text = "\n\n".join(re.sub(r"\s+", " ", paragraph).strip() for paragraph in paragraphs)
    return text.strip()


def _references_text(sections: list[Section]) -> str:
    for section in sections:
        if section.name.lower() == "references":
            return section.text
    return ""


def _repeated_lines(pages: list[list[str]]) -> set[str]:
    if len(pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_line_key(line) for line in page if _line_key(line)})
    threshold = max(2, math.ceil(len(pages) * 0.6))
    return {line for line, count in counts.items() if count >= threshold}


def _repair_hyphenation(lines: list[str]) -> list[str]:
    repaired: list[str] = []
    for line in lines:
        if repaired and repaired[-1].endswith("-") and re.search(r"[A-Za-z]-$", repaired[-1]):
            repaired[-1] = repaired[-1][:-1] + line.lstrip()
        else:
            repaired.append(line)
    return repaired


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().lower()


def _is_page_number(line: str) -> bool:
    return bool(re.fullmatch(r"(?:page\s*)?\d+|[ivxlcdm]+", line, flags=re.IGNORECASE))


def _detect_language(text: str) -> str:
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    if not tokens:
        return "unknown"
    hits = sum(1 for token in tokens if token in ENGLISH_STOPWORDS)
    return "en" if hits / len(tokens) >= 0.08 else "unknown"


def _parse_confidence(sections: list[Section], text: str, references: list[object]) -> float:
    if not text.strip():
        return 0.0
    common = sum(1 for section in sections if section.name.lower() in COMMON_HEADINGS)
    section_score = min(common / 4, 1.0)
    length_score = min(len(text) / 3000, 1.0)
    reference_score = 1.0 if references else 0.0
    score = 0.45 * section_score + 0.35 * length_score + 0.2 * reference_score
    return round(max(0.0, min(1.0, score)), 3)
