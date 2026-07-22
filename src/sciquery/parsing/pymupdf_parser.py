from __future__ import annotations

import math
import re
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar
from xml.etree import ElementTree

import fitz

from sciquery.parsing.base import BasePdfParser, ParsedPaper, Section
from sciquery.parsing.references import (
    ARXIV_OLD_RE,
    ARXIV_PREFIX_RE,
    ARXIV_URL_RE,
    DOI_RE,
    extract_references,
)

_T = TypeVar("_T")


class ParseTimeoutError(TimeoutError):
    """Raised when PDF parsing exceeds its wall-clock budget."""

    failure_code = "parse_timeout"


def _run_with_timeout(fn: Callable[[], _T], timeout_seconds: float | None) -> _T:
    """Run ``fn`` on a daemon thread and abort if it exceeds ``timeout_seconds``.

    PyMuPDF work happens in C and cannot be interrupted by signals off the main
    thread, so a non-finishing parse is abandoned (its daemon thread is left to
    exit) and surfaced as :class:`ParseTimeoutError` rather than hanging.
    """
    if not timeout_seconds or timeout_seconds <= 0:
        return fn()
    results: list[_T] = []
    error: BaseException | None = None

    def target() -> None:
        nonlocal error
        try:
            results.append(fn())
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            error = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        raise ParseTimeoutError(f"PDF parse exceeded {timeout_seconds}s")
    if error is not None:
        raise error
    assert results
    return results[0]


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
_APPENDIX_HEADING_RE = re.compile(r"^appendix(?:\s+(?P<label>[A-Z]))?\b", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+(.+)$")
_LETTERED_HEADING_RE = re.compile(r"^[A-Z](?:\.\d+)*\.?\s+(.+)$")
_POST_REFERENCES_HEADING_RE = re.compile(
    r"^(?:[A-Z](?:\.\d+)*\.?\s+)?(?:proofs?|additional results|supplementary materials?)\b",
    re.IGNORECASE,
)
_HANGING_INDENT_MIN = 5.0
_HANGING_INDENT_MAX = 18.0
_INDENT_CLUSTER_TOLERANCE = 1.5
_AUTHOR_SPLIT_RE = re.compile(r"\s*(?:;|\n)\s*")
_AUTHOR_AND_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_INFO_TITLE_EXTENSIONS = {
    ".doc",
    ".docx",
    ".dvi",
    ".indd",
    ".pdf",
    ".ppt",
    ".pptx",
    ".qxd",
    ".tex",
}
_INFO_TITLE_PREFIXES = ("microsoft powerpoint", "microsoft word -", "powerpoint")
_ORGANIZATION_AUTHOR_WORDS = {
    "advanced",
    "artificial",
    "center",
    "centre",
    "computing",
    "data",
    "department",
    "development",
    "faculty",
    "institute",
    "intelligence",
    "intelligent",
    "laboratory",
    "research",
    "school",
    "science",
    "systems",
    "university",
}
_VISIBLE_ABSTRACT_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+)?abstract(?:\s*[:—-].*)?$", re.IGNORECASE)
_VISIBLE_TEAM_AUTHOR_RE = re.compile(r"^[\w.-]+\s+team$", re.IGNORECASE)
_XMP_MAX_CHARS = 1_000_000
_MAX_AUTHORS = 50
_MAX_DOI_LEN = 256
_DC_NAMESPACE = "http://purl.org/dc/elements/1.1/"
_PRISM_NAMESPACES = {
    "http://prismstandard.org/namespaces/basic/2.0/",
    "http://prismstandard.org/namespaces/basic/3.0/",
}


@dataclass(frozen=True)
class _PageLine:
    text: str
    x0: float


@dataclass(frozen=True)
class _DocumentMetadata:
    title: str | None
    title_source: str | None
    authors: list[str]
    identifier_text: str


@dataclass(frozen=True)
class _VisibleLine:
    text: str
    size: float
    x0: float
    x1: float
    y0: float
    y1: float
    bold: bool


class PyMuPdfParser(BasePdfParser):
    def __init__(self, timeout_seconds: float | None = None) -> None:
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else _default_parse_timeout()
        )

    def parse(self, pdf_path: Path) -> ParsedPaper:
        return _run_with_timeout(lambda: self._parse(pdf_path), self.timeout_seconds)

    def _parse(self, pdf_path: Path) -> ParsedPaper:
        pages = _extract_page_lines(pdf_path)
        document_metadata = _extract_document_metadata(pdf_path)
        cleaned_pages = _clean_pages(pages)
        sections = _detect_sections(cleaned_pages)
        full_text = "\n\n".join(section.text for section in sections)
        references_text = _references_text(sections)
        references = extract_references(references_text) if references_text else []
        first_page_text = "\n".join(_line_text(line) for page in pages[:2] for line in page)
        metadata_dois = _doi_candidates(document_metadata.identifier_text)
        metadata_arxiv_ids = _arxiv_candidates(document_metadata.identifier_text)
        return ParsedPaper(
            title=document_metadata.title,
            title_source=document_metadata.title_source,
            authors=document_metadata.authors,
            doi=_select_candidate(metadata_dois, _doi_candidates(first_page_text)),
            arxiv_id=_select_candidate(
                metadata_arxiv_ids,
                _arxiv_candidates(first_page_text),
            ),
            sections=sections,
            references=references,
            language=_detect_language(full_text),
            parse_confidence=_parse_confidence(sections, full_text, references),
        )


def _extract_document_metadata(pdf_path: Path) -> _DocumentMetadata:
    with fitz.open(pdf_path) as doc:
        info = doc.metadata or {}
        xmp = _parse_xmp_metadata(doc.get_xml_metadata())
        info_title = _info_title(_clean_metadata_value(info.get("title")))
        info_authors = _metadata_authors(info.get("author"))
        visible = (
            _visible_first_page_metadata(doc[0])
            if doc.page_count
            and (not (xmp.title or info_title) or not (xmp.authors or info_authors))
            else _DocumentMetadata(None, None, [], "")
        )

    identifier_values = [
        _clean_metadata_value(info.get(key)) for key in ("title", "subject", "keywords")
    ]
    return _DocumentMetadata(
        title=xmp.title or info_title or visible.title,
        title_source=(
            "xmp" if xmp.title else "info" if info_title else "visible" if visible.title else None
        ),
        authors=xmp.authors or info_authors or visible.authors,
        identifier_text="\n".join(
            value for value in [*identifier_values, xmp.identifier_text] if value
        ),
    )


def _visible_first_page_metadata(page: fitz.Page) -> _DocumentMetadata:
    page_data = page.get_text("dict", sort=True)
    assert isinstance(page_data, dict)
    lines: list[_VisibleLine] = []
    for block in page_data.get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = _clean_metadata_value(_join_spans(spans))
            if text:
                lines.append(
                    _VisibleLine(
                        text=text,
                        size=max(float(span.get("size") or 0.0) for span in spans),
                        x0=float(line["bbox"][0]),
                        x1=float(line["bbox"][2]),
                        y0=float(line["bbox"][1]),
                        y1=float(line["bbox"][3]),
                        bold=any(int(span.get("flags") or 0) & 16 for span in spans),
                    )
                )

    abstract = next((line for line in lines if _VISIBLE_ABSTRACT_RE.match(line.text)), None)
    if abstract is None:
        return _DocumentMetadata(None, None, [], "")

    prominent = sorted(
        (
            line
            for line in lines
            if line.y0 < abstract.y0
            and line.size >= abstract.size * 1.25
            and line.text.casefold() not in COMMON_HEADINGS
        ),
        key=lambda line: line.y0,
    )
    if not prominent:
        return _DocumentMetadata(None, None, [], "")
    title_groups: list[list[_VisibleLine]] = []
    for line in prominent:
        if title_groups and line.y0 - title_groups[-1][-1].y1 <= line.size * 0.8:
            title_groups[-1].append(line)
        else:
            title_groups.append([line])
    title_lines = title_groups[-1]
    title = " ".join(line.text for line in title_lines)
    if not 2 <= len(title.split()) <= 30:
        return _DocumentMetadata(None, None, [], "")

    title_end = max(line.y1 for line in title_lines)
    title_tokens = {token.strip(".,:;()[]").casefold() for token in title.split()}
    group_author = next(
        (
            line.text
            for line in reversed(lines)
            if title_end < line.y0 < abstract.y0
            and line.bold
            and not line.text.isupper()
            and abs((line.x0 + line.x1) / 2 - page.rect.width / 2) <= page.rect.width * 0.1
            and _VISIBLE_TEAM_AUTHOR_RE.fullmatch(line.text)
            and line.text.split()[0].casefold() in title_tokens
        ),
        None,
    )
    return _DocumentMetadata(title, "visible", [group_author] if group_author else [], "")


def _parse_xmp_metadata(xml: str) -> _DocumentMetadata:
    if (
        not xml
        or len(xml) > _XMP_MAX_CHARS
        or re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", xml, re.IGNORECASE)
    ):
        return _DocumentMetadata(None, None, [], "")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        return _DocumentMetadata(None, None, [], "")

    titles = _xmp_titles(root)
    authors = _xmp_values(root, _DC_NAMESPACE, "creator", limit=_MAX_AUTHORS)
    identifier_text = "\n".join(_xmp_identifier_values(root))
    title = _metadata_title(titles[0] if titles else None)
    return _DocumentMetadata(
        title=title,
        title_source="xmp" if title else None,
        authors=list(dict.fromkeys(authors)),
        identifier_text=identifier_text,
    )


def _xmp_titles(root: ElementTree.Element) -> list[str]:
    default_titles: list[str] = []
    other_titles: list[str] = []
    language_attribute = "{http://www.w3.org/XML/1998/namespace}lang"
    for title_node in root.iter(f"{{{_DC_NAMESPACE}}}title"):
        for node in title_node.iter():
            value = _clean_metadata_value(node.text)
            if value is None:
                continue
            if node.get(language_attribute, "").casefold() == "x-default":
                default_titles.append(value)
            else:
                other_titles.append(value)
    return list(dict.fromkeys([*default_titles, *other_titles]))


def _xmp_values(
    root: ElementTree.Element,
    namespace: str,
    field: str,
    *,
    limit: int | None = None,
) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for node in root.iter(f"{{{namespace}}}{field}"):
        for text in node.itertext():
            value = _clean_metadata_value(text)
            if value is None or value in seen:
                continue
            seen.add(value)
            values.append(value)
            if limit is not None and len(values) >= limit:
                return values
    return values


def _xmp_identifier_values(root: ElementTree.Element) -> list[str]:
    tags = {f"{{{_DC_NAMESPACE}}}identifier"}
    tags.update(f"{{{namespace}}}doi" for namespace in _PRISM_NAMESPACES)
    return [
        value
        for node in root.iter()
        if node.tag in tags
        for value in (_clean_metadata_value(text) for text in node.itertext())
        if value
    ]


def _clean_metadata_value(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.replace("\x00", " ").split())
    return cleaned[:500] if cleaned else None


def _metadata_title(value: str | None) -> str | None:
    if value is None or value.casefold() in {"untitled", "unknown"}:
        return None
    return value


def _info_title(value: str | None) -> str | None:
    title = _metadata_title(value)
    if title is None:
        return None
    folded = title.casefold()
    if folded.startswith(_INFO_TITLE_PREFIXES):
        return None
    if Path(title).suffix.casefold() in _INFO_TITLE_EXTENSIONS:
        return None
    if len(title.split()) == 1:
        return None
    return title


def _metadata_authors(value: object) -> list[str]:
    if not isinstance(value, str):
        return []
    authors: list[str] = []
    seen: set[str] = set()
    for part in _AUTHOR_SPLIT_RE.split(value):
        cleaned = _clean_metadata_value(part)
        if cleaned is None:
            continue
        joined = [item.strip() for item in _AUTHOR_AND_RE.split(cleaned)]
        candidates = (
            joined
            if len(joined) > 1 and all(_looks_like_person_name(item) for item in joined)
            else [cleaned]
        )
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            authors.append(candidate)
            if len(authors) >= _MAX_AUTHORS:
                return authors
    return authors


def _looks_like_person_name(value: str) -> bool:
    words = value.split()
    if not 2 <= len(words) <= 5:
        return False
    folded_words = {word.strip(".,").casefold() for word in words}
    if folded_words & _ORGANIZATION_AUTHOR_WORDS:
        return False
    return all(word[:1].isupper() for word in words)


def _repair_identifier_wraps(text: str) -> str:
    token = r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*"
    line_end = r"[ \t]*(?:\r?\n|$)"
    repaired = re.sub(
        rf"(?P<separator>[/-])(?P<wrap>\r?\n[ \t]*)(?P<continuation>{token})(?={line_end})",
        _repair_identifier_continuation,
        text,
    )
    return re.sub(
        rf"(?<=\d)\.\r?\n[ \t]*(?=\d{{5,}}{line_end})",
        ".",
        repaired,
    )


def _repair_identifier_continuation(match: re.Match[str]) -> str:
    separator = match.group("separator")
    continuation = match.group("continuation")
    if any(character in "._/-" for character in continuation):
        return separator + continuation
    if separator == "/" and re.fullmatch(r"[A-Z][a-z]+", continuation) is None:
        return separator + continuation
    if separator == "-" and any(character.isdigit() for character in continuation):
        return separator + continuation
    return match.group(0)


def _doi_candidates(text: str) -> set[str]:
    candidates: set[str] = set()
    for match in DOI_RE.finditer(_repair_identifier_wraps(text)):
        candidate = match.group(0).rstrip(".,;]")
        while candidate.endswith(")") and candidate.count(")") > candidate.count("("):
            candidate = candidate[:-1]
        if candidate and len(candidate) <= _MAX_DOI_LEN and not candidate.endswith(("/", "-")):
            candidates.add(candidate)
    return candidates


def _arxiv_candidates(text: str) -> set[str]:
    doi_spans = [match.span() for match in DOI_RE.finditer(text)]
    candidates: set[str] = set()
    for pattern in (ARXIV_PREFIX_RE, ARXIV_URL_RE, ARXIV_OLD_RE):
        for match in pattern.finditer(text):
            if match.end() < len(text) and text[match.end()].isalnum():
                continue
            if any(match.start() < end and match.end() > start for start, end in doi_spans):
                continue
            candidate = match.group("id")
            if _valid_arxiv_id(candidate):
                candidates.add(candidate)
    return candidates


def _valid_arxiv_id(candidate: str) -> bool:
    yymm = candidate.rsplit("/", 1)[-1][:4] if "/" in candidate else candidate.split(".", 1)[0]
    stamp = int(yymm)
    if not 1 <= int(yymm[2:]) <= 12:
        return False
    if "/" in candidate:
        return stamp >= 9108 or stamp <= 703
    now = datetime.now(UTC)
    return 704 <= stamp <= (now.year % 100) * 100 + now.month


def _select_candidate(metadata: set[str], page_text: set[str]) -> str | None:
    metadata_candidate = _single_normalized_candidate(metadata)
    if metadata_candidate is not None:
        return metadata_candidate
    return _single_normalized_candidate(metadata | page_text)


def _single_normalized_candidate(candidates: set[str]) -> str | None:
    by_normalized = {candidate.casefold(): candidate for candidate in sorted(candidates)}
    return next(iter(by_normalized.values())) if len(by_normalized) == 1 else None


def _extract_page_lines(pdf_path: Path) -> list[list[_PageLine]]:
    with fitz.open(pdf_path) as doc:
        pages: list[list[_PageLine]] = []
        for page in doc:
            lines: list[_PageLine] = []
            page_data = page.get_text("dict")
            assert isinstance(page_data, dict)
            for block in page_data.get("blocks", []):
                for line in block.get("lines", []):
                    text = _join_spans(line["spans"])
                    lines.append(_PageLine(text=text, x0=float(line["bbox"][0])))
            pages.append(lines)
        return pages


def _join_spans(spans: list[dict]) -> str:
    # Small-caps and drop-cap fonts split words across spans ("R" + "EFERENCES");
    # joining with an unconditional space corrupts headings and reference text.
    # Only insert a space when there is a real horizontal gap between spans.
    parts: list[str] = []
    prev_end: float | None = None
    for span in spans:
        text = span["text"]
        if not text:
            continue
        if prev_end is not None and not parts[-1].endswith(" ") and not text.startswith(" "):
            size = float(span.get("size") or 10.0)
            if float(span["bbox"][0]) - prev_end > 0.15 * size:
                parts.append(" ")
        parts.append(text)
        prev_end = float(span["bbox"][2])
    return "".join(parts)


def _clean_pages(
    pages: Sequence[Sequence[str | _PageLine]],
) -> list[list[str | _PageLine]]:
    repeated = _repeated_lines(pages)
    cleaned: list[list[str | _PageLine]] = []
    for page in pages:
        lines: list[str | _PageLine] = []
        for line in page:
            text = _line_text(line)
            normalized = _line_key(text)
            if not normalized or normalized in repeated or _is_page_number(normalized):
                continue
            cleaned_text = re.sub(r"\s+", " ", text).strip()
            cleaned_line = (
                replace(line, text=cleaned_text) if isinstance(line, _PageLine) else cleaned_text
            )
            lines.append(cleaned_line)
        cleaned.append(_repair_hyphenation(lines))
    return cleaned


def _detect_sections(pages: list[list[str | _PageLine]]) -> list[Section]:
    sections: list[Section] = []
    current_name: str | None = None
    current_lines: list[str | _PageLine] = []
    page_start: int | None = None
    page_end: int | None = None

    def flush() -> None:
        nonlocal current_name, current_lines, page_start, page_end
        if current_name and current_lines:
            cleaner = (
                _clean_reference_section_text
                if current_name.lower() == "references"
                else _clean_section_text
            )
            sections.append(
                Section(
                    name=current_name,
                    text=cleaner(current_lines),
                    page_start=page_start,
                    page_end=page_end,
                )
            )
        current_lines = []

    for page_index, lines in enumerate(pages, start=1):
        for line in lines:
            text = _line_text(line)
            heading = _heading_name(text)
            if (
                heading
                and current_name
                and current_name.lower() == "references"
                and not _ends_references_section(text)
            ):
                heading = None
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

    appendix = _APPENDIX_HEADING_RE.match(stripped)
    if appendix:
        label = appendix.group("label")
        return f"Appendix {label.upper()}" if label else "Appendix"

    normalized = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", stripped).strip(" :").lower()
    if normalized in COMMON_HEADINGS:
        return _title_heading(normalized)

    numbered = _NUMBERED_HEADING_RE.match(stripped)
    if numbered:
        leading_number = re.match(r"^\d+", stripped)
        assert leading_number is not None
        lead = int(leading_number.group(0))
        candidate = numbered.group(1).strip(" :")
        # A plausible section number is small; a 4-digit "number" is a reference
        # year ("2020. Evaluating models' ...") and must not truncate a section.
        if lead < 100 and _is_section_title(candidate) and not stripped.endswith("."):
            return _title_heading(candidate.lower())

    lettered = _LETTERED_HEADING_RE.match(stripped)
    if lettered:
        candidate = lettered.group(1).strip(" :")
        if _is_section_title(candidate) and candidate[0].isupper() and not stripped.endswith("."):
            return _title_heading(candidate.lower())
    return None


def _is_section_title(candidate: str) -> bool:
    """A heading title is 1-8 words, starts with a letter, and has no comma.

    Reference and table lines that begin with a number ("1 (Long Papers), pages
    1112-1122, ...", "0.187 0.331") otherwise masquerade as numbered/lettered
    headings and prematurely truncate the References section; requiring a
    comma-free, letter-initial title rejects them.
    """
    words = candidate.split()
    return bool(1 <= len(words) <= 8 and candidate[:1].isalpha() and "," not in candidate)


def _title_heading(name: str) -> str:
    words = {"and", "of", "the", "in", "on"}
    return " ".join(word if word in words else word.capitalize() for word in name.split())


def _clean_section_text(lines: list[str | _PageLine]) -> str:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        text = _line_text(line)
        if not text.strip():
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(text.strip())
    if current:
        paragraphs.append(" ".join(current))
    text = "\n\n".join(re.sub(r"\s+", " ", paragraph).strip() for paragraph in paragraphs)
    return text.strip()


def _clean_reference_section_text(lines: list[str | _PageLine]) -> str:
    """Keep reference lines and turn hanging outdents into entry separators."""
    entry_indents = _hanging_entry_indents(lines)
    cleaned: list[str] = []
    for line in lines:
        text = _line_text(line).strip()
        if not text:
            continue
        if (
            cleaned
            and isinstance(line, _PageLine)
            and any(abs(line.x0 - indent) <= _INDENT_CLUSTER_TOLERANCE for indent in entry_indents)
        ):
            cleaned.append("")
        cleaned.append(text)
    return "\n".join(cleaned).strip()


def _hanging_entry_indents(lines: list[str | _PageLine]) -> list[float]:
    positions = sorted(line.x0 for line in lines if isinstance(line, _PageLine))
    clusters: list[list[float]] = []
    for position in positions:
        if (
            clusters
            and position - (sum(clusters[-1]) / len(clusters[-1])) <= _INDENT_CLUSTER_TOLERANCE
        ):
            clusters[-1].append(position)
        else:
            clusters.append([position])
    centers = [sum(cluster) / len(cluster) for cluster in clusters if len(cluster) >= 2]
    return [
        center
        for center in centers
        if any(_HANGING_INDENT_MIN <= other - center <= _HANGING_INDENT_MAX for other in centers)
        and not any(
            _HANGING_INDENT_MIN <= center - other <= _HANGING_INDENT_MAX for other in centers
        )
    ]


def _ends_references_section(line: str) -> bool:
    stripped = line.strip()
    return bool(_APPENDIX_HEADING_RE.match(stripped) or _POST_REFERENCES_HEADING_RE.match(stripped))


def _references_text(sections: list[Section]) -> str:
    for section in sections:
        if section.name.lower() == "references":
            return section.text
    return ""


def _repeated_lines(pages: Sequence[Sequence[str | _PageLine]]) -> set[str]:
    if len(pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_line_key(_line_text(line)) for line in page if _line_key(_line_text(line))})
    threshold = max(2, math.ceil(len(pages) * 0.6))
    return {line for line, count in counts.items() if count >= threshold}


def _repair_hyphenation(lines: list[str | _PageLine]) -> list[str | _PageLine]:
    repaired: list[str | _PageLine] = []
    for line in lines:
        text = _line_text(line)
        previous = _line_text(repaired[-1]) if repaired else ""
        if repaired and previous.endswith("-") and re.search(r"[A-Za-z]-$", previous):
            merged = previous[:-1] + text.lstrip()
            repaired[-1] = (
                replace(repaired[-1], text=merged)
                if isinstance(repaired[-1], _PageLine)
                else merged
            )
        else:
            repaired.append(line)
    return repaired


def _line_text(line: str | _PageLine) -> str:
    return line.text if isinstance(line, _PageLine) else line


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


def _parse_confidence(
    sections: Sequence[Section], text: str, references: Sequence[object]
) -> float:
    if not text.strip():
        return 0.0
    common = sum(1 for section in sections if section.name.lower() in COMMON_HEADINGS)
    section_score = min(common / 4, 1.0)
    length_score = min(len(text) / 3000, 1.0)
    reference_score = 1.0 if references else 0.0
    score = 0.45 * section_score + 0.35 * length_score + 0.2 * reference_score
    return round(max(0.0, min(1.0, score)), 3)
