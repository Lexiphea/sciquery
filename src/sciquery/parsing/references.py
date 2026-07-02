from __future__ import annotations

import re
import string
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from sciquery.parsing.base import RawReference

# arXiv's modern NNNN.NNNNN scheme began April 2007 (YYMM = 0704).
_ARXIV_MIN_YY = 7

DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

# arXiv identifier forms. ``_ARXIV_CORE`` covers both the modern scheme
# (``2103.00020``) and the legacy scheme with an archive/subject class
# (``math.GT/0309136``, ``hep-th/9901001``). A trailing ``vN`` version is
# captured separately so we can normalize to the base identifier.
_ARXIV_CORE = r"(?:[a-z][a-z-]*(?:\.[A-Za-z]{2})?/\d{7}|\d{4}\.\d{4,5})"
ARXIV_PREFIX_RE = re.compile(rf"arxiv[:\s]\s*(?P<id>{_ARXIV_CORE})(?P<ver>v\d+)?", re.IGNORECASE)
ARXIV_URL_RE = re.compile(
    rf"arxiv\.org/(?:abs|pdf)/(?P<id>{_ARXIV_CORE})(?P<ver>v\d+)?", re.IGNORECASE
)
ARXIV_OLD_RE = re.compile(
    r"\b(?P<id>[a-z][a-z-]*(?:\.[A-Za-z]{2})?/\d{7})(?P<ver>v\d+)?", re.IGNORECASE
)
ARXIV_BARE_NEW_RE = re.compile(r"\b(?P<id>\d{4}\.\d{4,5})(?P<ver>v\d+)?\b")
NUMERIC_REF_RE = re.compile(r"^\s*(?:\[(?P<bracket>\d+)\]|(?P<plain>\d{1,3})\.)\s*")
AUTHOR_YEAR_RE = re.compile(
    r"\((?P<authors>[A-Z][A-Za-z'’-]+(?:\s+(?:et\s+al\.|and\s+[A-Z][A-Za-z'’-]+))?)"
    r",\s*(?P<year>(?:19|20)\d{2})\)"
)
NUMERIC_MARKER_RE = re.compile(r"\[(?P<body>\d+(?:\s*(?:,|-)\s*\d+)*)\]")


@dataclass(frozen=True)
class CitationMarker:
    marker: str
    start: int
    end: int
    kind: str
    raw_marker: str | None = None
    number: int | None = None
    surname: str | None = None
    year: int | None = None
    reference_index: int | None = None


def extract_arxiv_id(text: str) -> str | None:
    """Return the normalized base arXiv ID found in ``text`` (version stripped).

    Prefix and URL forms are the most reliable and are tried first; the legacy
    scheme is distinctive enough to match anywhere. A bare ``NNNN.NNNNN`` is the
    last-resort fallback and is guarded (see :func:`_extract_bare_arxiv_id`) so
    DOI fragments like ``10.1002/2014.56789`` are not mistaken for arXiv IDs.
    """
    if not text:
        return None
    for pattern in (ARXIV_PREFIX_RE, ARXIV_URL_RE, ARXIV_OLD_RE):
        match = pattern.search(text)
        if match:
            return match.group("id")
    return _extract_bare_arxiv_id(text)


def _extract_bare_arxiv_id(text: str) -> str | None:
    """Accept a bare ``NNNN.NNNNN`` only when it is not a DOI fragment.

    A candidate is rejected if it is a substring of a DOI present in the same
    text, or if its ``YYMM`` prefix is implausible (month 01-12, year 07-current).
    """
    doi = extract_doi(text)
    current_yy = datetime.now(UTC).year % 100
    for match in ARXIV_BARE_NEW_RE.finditer(text):
        candidate = match.group("id")
        if doi and candidate in doi:
            continue
        yymm = candidate.split(".", 1)[0]
        year, month = int(yymm[:2]), int(yymm[2:])
        if 1 <= month <= 12 and _ARXIV_MIN_YY <= year <= current_yy:
            return candidate
    return None


def extract_doi(text: str) -> str | None:
    """Return the first DOI in ``text`` (bare, ``doi:``, or ``doi.org`` URL)."""
    match = DOI_RE.search(text)
    if not match:
        return None
    return match.group(0).rstrip(".,);]")


def extract_references(references_text: str) -> list[RawReference]:
    entries = _split_numbered(references_text)
    if not entries:
        entries = _split_author_year(references_text)
    return [_parse_reference(entry) for entry in entries if entry.strip()]


def detect_markers(body_text: str) -> list[CitationMarker]:
    markers: list[CitationMarker] = []

    for match in NUMERIC_MARKER_RE.finditer(body_text):
        for number in _expand_numeric_marker(match.group("body")):
            markers.append(
                CitationMarker(
                    marker=f"[{number}]",
                    start=match.start(),
                    end=match.end(),
                    kind="numeric",
                    raw_marker=match.group(0),
                    number=number,
                )
            )

    for match in AUTHOR_YEAR_RE.finditer(body_text):
        surname = match.group("authors").split()[0]
        markers.append(
            CitationMarker(
                marker=match.group(0),
                start=match.start(),
                end=match.end(),
                kind="author_year",
                raw_marker=match.group(0),
                surname=surname,
                year=int(match.group("year")),
            )
        )

    return sorted(markers, key=lambda marker: (marker.start, marker.marker))


def link_markers(
    markers: list[CitationMarker], references: list[RawReference]
) -> list[CitationMarker]:
    numeric = {_marker_number(ref.marker): index for index, ref in enumerate(references)}
    author_year = {
        (_first_author_surname(ref.authors).lower(), ref.year): index
        for index, ref in enumerate(references)
        if ref.authors and ref.year
    }

    linked: list[CitationMarker] = []
    for marker in markers:
        reference_index: int | None = None
        if marker.kind == "numeric" and marker.number is not None:
            reference_index = numeric.get(marker.number)
        elif marker.kind == "author_year" and marker.surname and marker.year:
            reference_index = author_year.get((marker.surname.lower(), marker.year))
        linked.append(replace(marker, reference_index=reference_index))
    return linked


def _split_numbered(text: str) -> list[str]:
    normalized = text.strip()
    if not re.search(r"(?:^|\s)(?:\[\d+\]|\d{1,3}\.)\s+", normalized):
        return []

    pattern = re.compile(
        r"(?s)(?:^|\s)(?:\[\d+\]|\d{1,3}\.)\s+.*?"
        r"(?=(?:\s(?:\[\d+\]|\d{1,3}\.)\s+)|\Z)"
    )
    return [_collapse_lines(match.group(0)) for match in pattern.finditer(normalized)]


def _split_author_year(text: str) -> list[str]:
    paragraphs = [
        _collapse_lines(part) for part in re.split(r"\n\s*\n", text.strip()) if part.strip()
    ]
    if len(paragraphs) > 1:
        return paragraphs

    pattern = re.compile(
        r"(?ms)[A-Z][A-Za-z'’-]+,\s+.*?\b(?:19|20)\d{2}\b.*?"
        r"(?=(?:\n|$)\s*[A-Z][A-Za-z'’-]+,\s+.*?\b(?:19|20)\d{2}\b|\Z)"
    )
    return [_collapse_lines(match.group(0)) for match in pattern.finditer(text.strip())]


def _parse_reference(raw_text: str) -> RawReference:
    raw = _collapse_lines(raw_text)
    marker_match = NUMERIC_REF_RE.match(raw)
    marker = (
        f"[{marker_match.group('bracket') or marker_match.group('plain')}]"
        if marker_match
        else None
    )
    body = NUMERIC_REF_RE.sub("", raw, count=1).strip()

    doi = extract_doi(body)
    arxiv_id = extract_arxiv_id(raw)
    year_match = YEAR_RE.search(body)
    year = int(year_match.group(0)) if year_match else None

    authors: list[str] = []
    title: str | None = None
    venue: str | None = None
    if year_match:
        authors_text = body[: year_match.start()].strip(" .(),")
        authors = _extract_authors(authors_text)
        title = _extract_title(body[year_match.end() :])
        venue = _extract_venue(body[year_match.end() :], title)

    ref = RawReference(
        raw_text=raw,
        title=title,
        authors=authors,
        venue=venue,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        marker=marker,
    )
    return ref.model_copy(update={"extraction_confidence": _confidence(ref)})


def _extract_authors(authors_text: str) -> list[str]:
    if not authors_text:
        return []
    cleaned = re.sub(r"\bet\s+al\.?", "", authors_text, flags=re.IGNORECASE).strip(" ,")
    parts = re.split(r"\s+(?:and|&)\s+|;\s+|,\s+(?=[A-Z][A-Za-z'’-]+,\s)", cleaned)
    authors = [part.strip(" .,") for part in parts if part.strip(" .,")]
    return authors or [cleaned]


def _confidence(ref: RawReference) -> float:
    present = [
        bool(ref.raw_text),
        bool(ref.title),
        bool(ref.authors),
        ref.year is not None,
        bool(ref.doi),
    ]
    return sum(present) / len(present)


def _extract_title(after_year: str) -> str | None:
    text = after_year.strip(" .()")
    if not text:
        return None
    text = DOI_RE.sub("", text).strip(" .")
    match = re.match(r"(.+?)(?:\.\s+[A-Z][A-Za-z]|\.\s*$)", text)
    title = match.group(1) if match else text.split(".")[0]
    title = title.strip(" .")
    return title or None


def _extract_venue(after_year: str, title: str | None) -> str | None:
    text = DOI_RE.sub("", after_year).strip(" .()")
    if not text:
        return None
    proceeding = re.search(
        r"\bIn\s+(Proceedings\s+of\s+.+?)(?:\.|,\s*pp\.|\s+\d{4}\b|$)",
        text,
        flags=re.IGNORECASE,
    )
    if proceeding:
        return proceeding.group(1).strip(" .,")
    if title and text.lower().startswith(title.lower()):
        text = text[len(title) :].strip(" .")
    parts = [part.strip(" .") for part in text.split(".") if part.strip(" .")]
    if len(parts) >= 2:
        return parts[1]
    if parts:
        return parts[0]
    return None


def _expand_numeric_marker(body: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"\s*,\s*", body):
        if "-" in part:
            start_text, end_text = re.split(r"\s*-\s*", part, maxsplit=1)
            start, end = int(start_text), int(end_text)
            if start <= end:
                numbers.extend(range(start, end + 1))
            else:
                numbers.extend(range(start, end - 1, -1))
        else:
            numbers.append(int(part))
    return numbers


def _marker_number(marker: str | None) -> int | None:
    if not marker:
        return None
    match = re.search(r"\d+", marker)
    return int(match.group(0)) if match else None


def _first_author_surname(authors: list[str]) -> str:
    if not authors:
        return ""
    first = authors[0].strip()
    if "," in first:
        return first.split(",", 1)[0].strip(string.punctuation + " ")
    return first.split()[-1].strip(string.punctuation + " ")


def _collapse_lines(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
