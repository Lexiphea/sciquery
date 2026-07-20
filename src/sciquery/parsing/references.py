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
NUMERIC_ENTRY_RE = re.compile(r"(?:^|\s)(?:\[(?P<bracket>\d+)\]|(?P<plain>\d{1,3})\.)\s+")
AUTHOR_YEAR_RE = re.compile(
    r"\((?P<authors>[A-Z][A-Za-z'’-]+(?:\s+(?:et\s+al\.|and\s+[A-Z][A-Za-z'’-]+))?)"
    r",\s*(?P<year>(?:19|20)\d{2})\)"
)
NUMERIC_MARKER_RE = re.compile(r"\[(?P<body>\d+(?:\s*(?:,|-)\s*\d+)*)\]")

# A bracketed author-year / bare-year reference marker: any short bracket body
# that *ends* in a year, covering ``[Ge et al., 2020]``, ``[Smith and Jones,
# 1999]``, ``[Name, YYYY]`` and the AAAI ``[2013]`` bare-year form.
BRACKET_AUTHOR_YEAR_MARKER_RE = re.compile(r"\[(?P<body>[^\[\]]{0,60}?(?:19|20)\d{2}[a-z]?)\]")

# A publication year written as its own sentence -- ``. 2020. `` before a
# capitalised title. This is the hallmark of the author-year-first style
# (``Authors. YEAR. Title. Venue.``) used by ACL/AAAI bibliographies. The
# negative lookahead skips a trailing ``. YEAR. Available from ...`` tail
# (Vancouver style, where the year sits at the end, not after the authors).
YEAR_AFTER_AUTHORS_RE = re.compile(
    r"\.\s+(?P<year>(?:19|20)\d{2})[a-z]?\.\s+(?=[A-Z“\"])(?![Aa]vailable\b|https?://)"
)
APA_YEAR_AFTER_AUTHORS_RE = re.compile(
    r"^(?P<authors>[A-ZÀ-ÖØ-Þ][\w'’\-]+,\s+.+?)\s+"
    r"\((?P<year>(?:19|20)\d{2})[a-z]?\)\.\s+(?P<rest>.+)$"
)

# A prose "sentence" boundary that ignores author initials: a period NOT
# preceded by a single capital letter (so ``Bala, K.`` does not split, but
# ``... networks.`` does).
SENTENCE_SPLIT_RE = re.compile(r"(?<![A-Z])\.\s+")

# The leading author block of a surname-first / trailing-initials bibliography
# (``Bell, S., Upchurch, P., ..., and Bala, K. Title ...``). Matching this lets
# us split authors from the title where the plain sentence splitter cannot,
# because the block ends on an initial rather than a word.
SURNAME_INITIALS_AUTHORS_RE = re.compile(
    r"^(?P<authors>[A-Z][A-Za-z'’-]+,\s+[A-Z]\.(?:[-\s]*[A-Z]\.)*"
    r"(?:,?\s+(?:and\s+)?[A-Z][A-Za-z'’-]+,\s+[A-Z]\.(?:[-\s]*[A-Z]\.)*)*)"
    r"\s+(?P<rest>[A-Z“\"].*)$"
)

# A publication year written as its own sentence, used to anchor author-year-
# first entries (``Authors. YEAR. Title. Venue.``).
YEAR_SENTENCE_RE = re.compile(r"\.\s+(?:19|20)\d{2}[a-z]?\.\s+")

# A whole surname-first, year-at-end entry (``Surname, I., ... Title. Venue,
# YEAR.``) delimited by the next entry's ``Surname, I.`` opening.
AUTHOR_YEAR_LAST_ENTRY_RE = re.compile(
    r"(?P<entry>[A-Z][A-Za-z'’-]+,\s+[A-Z]\..*?(?:19|20)\d{2}[a-z]?)\.\s*"
    r"(?=[A-Z][A-Za-z'’-]+,\s+[A-Z]\.|\Z)"
)

# An initials-first, comma-delimited author block (Elsevier style: ``T. Lin,
# W. Tian, Q. Mei, C. Hong, Title, in: Venue, YEAR.``) where no period separates
# the authors from the title. At least two names are required so a title opening
# with an initial is not mistaken for authors.
INITIALS_AUTHORS_RE = re.compile(
    r"^(?P<authors>(?:[A-Z]\.(?:[-\s]*[A-Z]\.)*\s+[A-Z][A-Za-z'’-]+"
    r"(?:[-\s][A-Z][A-Za-z'’-]+)?,\s+){2,})(?P<rest>[A-Z].*)$"
)

# A Springer/LNCS author block terminated by a colon (``Achiam, J., ..., et
# al.: Title. Venue (year)``). The author run must end in an initial or ``et
# al.`` so a title's own colon (``BERT: Pre-training ...``) is not mistaken for
# the author/title boundary.
COLON_AUTHORS_RE = re.compile(
    r"^(?P<authors>[A-Z][^:]*?(?:\b[A-Z]\.|et\s+al\.))\s*:\s+(?P<rest>[A-Z“\"].*)$"
)

# A quoted title (IEEE style: ``... , "Title," in Proc. ...``), straight or
# curly quotes.
QUOTED_TITLE_RE = re.compile(r"[“\"]\s*(?P<title>[^“”\"]{6,}?)\s*[,\.]?\s*[”\"]")

# A physical-line author opening used only for unmarked bibliographies. This
# covers initials-first, surname-first, and full-name author lists while leaving
# the existing collapsed-text splitters as fallbacks.
AUTHOR_LINE_START_RE = re.compile(
    r"^(?:"
    r"(?:[A-Z]\.(?:[-\s]*[A-Z]\.)*\s+)+(?:[A-Z][\w'’\-]+|(?:de|van|von)\s+[A-Z][\w'’\-]+)"
    r"|[A-ZÀ-ÖØ-Þ][\w'’\-]+,\s+(?:[A-Z]\.|[A-ZÀ-ÖØ-Þ][\w'’\-]+)"
    r"|[A-ZÀ-ÖØ-Þ][\w'’´\-]+(?:\s+[A-Z](?:\.|[\w'’´\-]+)){1,3}(?:,|\s+(?:and|&)\b)"
    r")"
)
REFERENCE_LINE_END_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}[a-z]?\)?[.,;]?|\baccessed\b.+(?:19|20)\d{2}[.,;]?)\s*$",
    re.IGNORECASE,
)
REFERENCE_URL_END_RE = re.compile(
    r"(?:https?://|doi(?:\.org|:)|arxiv(?:\.org|:)|\bURL\b).*[\w)/.]+[.,;]?\s*$",
    re.IGNORECASE,
)

_INITIALS_PERSON = (
    r"(?:[A-Z]\.)+(?:\s*)"
    r"(?:(?:de|del|van|von)\s+)?[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+"
)
COMMA_AUTHOR_PREFIX_RE = re.compile(
    rf"^(?P<authors>{_INITIALS_PERSON}"
    rf"(?:(?:,\s*|\s+(?:and|&)\s+){_INITIALS_PERSON})*)"
    r",\s*(?P<rest>.+)$"
)
INITIALS_SENTENCE_AUTHORS_RE = re.compile(
    rf"^(?P<authors>{_INITIALS_PERSON}"
    rf"(?:(?:,\s*(?:and\s+)?|\s+(?:and|&)\s+){_INITIALS_PERSON})*"
    r"(?:,\s*(?i:et\s+al))?\.)\s+(?P<rest>[A-Z].*)$"
)

_MAX_NUMERIC_REFERENCE_GAP = 3
# Confidence advances in fifths across raw text, title, authors, year, and DOI.
# The 0.4 parser bar requires raw text plus one parsed signal; the looser 0.3
# storage backstop accepts marker-backed raw-text-only unresolved citations.
MIN_REFERENCE_CONFIDENCE = 0.4
MIN_UNRESOLVED_CITATION_CONFIDENCE = 0.3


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
    """Extract structured references, choosing the marker style that fits best.

    Real bibliographies come in several marker styles -- numbered ``[1]``,
    bracketed author-year ``[Ge et al., 2020]``, and unmarked hanging-indent
    author-year -- and a references section rarely mixes them. Rather than
    guessing the style up front, each splitter is run and the one yielding the
    most *plausible* references wins. This keeps a splitter that spuriously
    matches a stray number (e.g. a volume number) from suppressing the splitter
    that actually fits.
    """
    best: list[RawReference] = []
    for splitter in (_split_numbered, _split_bracket_author_year, _split_author_year):
        entries = splitter(references_text)
        references = [_parse_reference(entry) for entry in entries if entry.strip()]
        plausible = [reference for reference in references if _is_plausible_reference(reference)]
        if len(plausible) > len(best):
            best = plausible
    return best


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
    """Split a ``[1] ... [2] ...`` (or ``1. ... 2. ...``) numbered bibliography.

    Robustness against two failure modes:

    * *Volume/page noise* -- a real entry body contains bare numbers ("Vol. 51.",
      page ranges). If the bibliography uses bracketed markers, only bracketed
      markers are considered, so plain numbers are ignored entirely. The marker
      kind that produces the longer contiguous sequence wins.
    * *Appendix proof numbering* -- sequential proof steps ("1. ... Case 3. ...
      By 1. ...") never form a clean, contiguous ``1, 2, 3, ...`` run anchored at
      1, so they are rejected here rather than relying on the plausibility gate.
    """
    normalized = text.strip()
    all_markers = list(NUMERIC_ENTRY_RE.finditer(normalized))
    if not all_markers:
        return []

    best: list[re.Match[str]] = []
    for kind in ("bracket", "plain"):
        markers = [match for match in all_markers if match.group(kind) is not None]
        chosen = _contiguous_reference_markers(markers, kind)
        if len(chosen) > len(best):
            best = chosen
    if not best:
        return []

    entries: list[str] = []
    for index, marker in enumerate(best):
        end = best[index + 1].start() if index + 1 < len(best) else len(normalized)
        entries.append(_collapse_lines(normalized[marker.start() : end]))
    return entries


def _split_author_year_first(text: str) -> list[str]:
    """Carve an ``Authors. YEAR. Title. Venue.`` bibliography into entries.

    Each publication year (written as its own ``. YEAR. `` sentence) anchors one
    entry: its authors precede the year, its title/venue follow. The only hard
    part is deciding where entry *k*'s venue ends and entry *k+1*'s authors begin
    -- both sit between two year anchors. Since authors immediately precede the
    year, the split is placed at the *last* prose sentence boundary before the
    next anchor, keeping the trailing author run with the next entry.
    """
    anchors = list(YEAR_SENTENCE_RE.finditer(text))
    if len(anchors) < 2:
        return []
    entries: list[str] = []
    author_start = 0
    for index, anchor in enumerate(anchors):
        if index + 1 < len(anchors):
            between = text[anchor.end() : anchors[index + 1].start()]
            breaks = list(SENTENCE_SPLIT_RE.finditer(between))
            cut = breaks[-1].end() if breaks else len(between)
            entries.append(text[author_start : anchor.end()] + between[:cut])
            author_start = anchor.end() + cut
        else:
            entries.append(text[author_start:])
    return [entry.strip() for entry in entries if entry.strip()]


def _contiguous_reference_markers(markers: list[re.Match[str]], kind: str) -> list[re.Match[str]]:
    """Pick the ``1, 2, 3, ...`` run of markers, skipping in-body numeric noise.

    Anchored at the first marker numbered 1, then accepting each marker that
    continues the sequence with only a small forward gap. That forward-only,
    bounded-gap rule separates a real bibliography from appendix proof numbering
    ("1. ... Case 3. ... By 1. ...", which decreases/repeats) and from in-body
    numeric noise (volume/page numbers, which jump far past the next index).
    """
    numbers = [int(match.group(kind)) for match in markers]
    try:
        start = numbers.index(1)
    except ValueError:
        return []
    chosen = [markers[start]]
    expected = 2
    for match, number in zip(markers[start + 1 :], numbers[start + 1 :], strict=False):
        if expected <= number <= expected + _MAX_NUMERIC_REFERENCE_GAP:
            chosen.append(match)
            expected = number + 1
    return chosen


def _split_bracket_author_year(text: str) -> list[str]:
    """Split a bracketed author-year bibliography (``[Ge et al., 2020] ...``).

    Each entry begins with a bracket whose body ends in a year; the entry runs to
    the next such bracket. Covers ``[Surname et al., YYYY]``, ``[A and B, YYYY]``,
    ``[Name, YYYY]`` and the bare-year ``[YYYY]`` (AAAI) form.
    """
    normalized = text.strip()
    markers = list(BRACKET_AUTHOR_YEAR_MARKER_RE.finditer(normalized))
    if len(markers) < 2:
        return []
    entries: list[str] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(normalized)
        entries.append(_collapse_lines(normalized[marker.start() : end]))
    return entries


def _split_author_year(text: str) -> list[str]:
    """Split an unmarked author-year bibliography.

    Blank-line-separated entries are used directly. Otherwise the section is a
    single collapsed run and entries are carved out by the two dominant CS
    styles: author-year-first (``Authors. YEAR. Title. Venue.``) and
    surname-first year-at-end (``Surname, I., ... Title. Venue, YEAR.``),
    whichever yields more entries.
    """
    normalized = text.strip()
    paragraphs = [
        _collapse_lines(part) for part in re.split(r"\n\s*\n", normalized) if part.strip()
    ]
    if len(paragraphs) > 1:
        return paragraphs

    lines = _split_author_year_lines(normalized)
    if len(lines) >= 2:
        return lines

    collapsed = _collapse_lines(normalized)
    first = _split_author_year_first(collapsed)
    last = [match.group("entry") for match in AUTHOR_YEAR_LAST_ENTRY_RE.finditer(collapsed)]
    best = first if len(first) >= len(last) else last
    if len(best) >= 2:
        return [entry.strip() for entry in best]

    pattern = re.compile(
        r"(?ms)[A-Z][A-Za-z'’-]+,\s+.*?\b(?:19|20)\d{2}\b.*?"
        r"(?=(?:\n|$)\s*[A-Z][A-Za-z'’-]+,\s+.*?\b(?:19|20)\d{2}\b|\Z)"
    )
    return [_collapse_lines(match.group(0)) for match in pattern.finditer(normalized)]


def _split_author_year_lines(text: str) -> list[str]:
    """Split physical lines when a completed entry is followed by authors."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return []

    entries: list[list[str]] = [[lines[0]]]
    for line in lines[1:]:
        previous = " ".join(entries[-1][-2:])
        if AUTHOR_LINE_START_RE.match(line) and (
            REFERENCE_LINE_END_RE.search(previous) or REFERENCE_URL_END_RE.search(previous)
        ):
            entries.append([line])
        else:
            entries[-1].append(line)
    return [_collapse_lines(" ".join(entry)) for entry in entries] if len(entries) >= 2 else []


def _parse_reference(raw_text: str) -> RawReference:
    raw = _collapse_lines(raw_text)
    marker, marker_surname, marker_year, body = _strip_marker(raw)

    doi = extract_doi(body)
    arxiv_id = extract_arxiv_id(raw)
    authors, title, venue, year = _parse_fields(body)
    # A bracketed author-year/bare-year marker carries the citation year itself,
    # which is more reliable than a year scavenged from a page range in the body.
    year = marker_year or year
    if not authors and marker_surname:
        authors = [marker_surname]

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


def _strip_marker(raw: str) -> tuple[str | None, str | None, int | None, str]:
    """Strip a leading reference marker, returning ``(marker, surname, year, body)``.

    Handles numeric ``[1]``/``1.`` markers and bracketed author-year markers
    (``[Ge et al., 2020]``); the latter contribute a first-author surname and
    year hint used when the body itself is hard to parse.
    """
    numeric = NUMERIC_REF_RE.match(raw)
    if numeric:
        marker = f"[{numeric.group('bracket') or numeric.group('plain')}]"
        return marker, None, None, NUMERIC_REF_RE.sub("", raw, count=1).strip()

    bracket = re.match(r"^\s*" + BRACKET_AUTHOR_YEAR_MARKER_RE.pattern, raw)
    if bracket:
        inner = bracket.group("body")
        year_match = YEAR_RE.search(inner)
        year = int(year_match.group(0)) if year_match else None
        surname_match = re.match(r"[A-Z][A-Za-z'’-]+", inner)
        surname = surname_match.group(0) if surname_match else None
        marker = f"[{surname} {year}]" if surname else f"[{year}]"
        return marker, surname, year, raw[bracket.end() :].strip()

    return None, None, None, raw


def _parse_fields(body: str) -> tuple[list[str], str | None, str | None, int | None]:
    """Split a marker-stripped reference body into authors, title, venue, year.

    Three real-world layouts are recognised: author-year-first (year written as
    its own ``. YEAR.`` sentence after the authors), a quoted (IEEE) title, and
    year-at-end (the year trails the venue). Author/title boundaries respect
    initials so ``Bala, K. Title`` is not split mid-name.
    """
    body = body.strip()
    if not body:
        return [], None, None, None

    after_authors = YEAR_AFTER_AUTHORS_RE.search(body)
    if after_authors:
        prefix = body[: after_authors.start()]
        authors = _extract_authors(prefix)
        # Author-year-first only if the prefix is a single author clause: a real
        # sentence break means the year trails a title/venue (year-at-end), not
        # the authors.
        if _looks_like_authors(authors) and not _has_sentence_break(prefix):
            year = int(after_authors.group("year"))
            title, venue = _title_and_venue(body[after_authors.end() :])
            return authors, title, venue, year

    apa = APA_YEAR_AFTER_AUTHORS_RE.match(body)
    if apa:
        authors = _extract_authors(apa.group("authors"))
        if _looks_like_authors(authors):
            title, venue = _title_and_venue(apa.group("rest"))
            return authors, title, venue, int(apa.group("year"))

    years = list(YEAR_RE.finditer(body))
    year = int(years[-1].group(0)) if years else None

    quoted = QUOTED_TITLE_RE.search(body)
    if quoted:
        authors = _extract_authors(body[: quoted.start()].strip(" ,."))
        title = _clean_title(quoted.group("title"))
        venue = _clean_venue(body[quoted.end() :])
        return authors, title, venue, year

    colon = COLON_AUTHORS_RE.match(body)
    if colon:
        authors = _extract_authors(colon.group("authors"))
        title, venue = _title_and_venue(colon.group("rest"))
        return authors, title, venue, year

    initials_sentence = INITIALS_SENTENCE_AUTHORS_RE.match(body)
    if initials_sentence:
        authors = _extract_authors(initials_sentence.group("authors"))
        title, venue = _title_and_venue(initials_sentence.group("rest"))
        return authors, title, venue, year

    initials = INITIALS_AUTHORS_RE.match(body)
    if initials:
        authors = _extract_authors(initials.group("authors"))
        title, venue = _comma_title_and_venue(initials.group("rest"))
        return authors, title, venue, year

    authors_text, rest = _split_authors_and_rest(body)
    authors = _extract_authors(authors_text)
    title, venue = _title_and_venue(rest)
    if title is None:
        fallback = _comma_delimited_fields(body)
        if fallback:
            authors, title, venue = fallback
    return authors, title, venue, year


def _has_sentence_break(text: str) -> bool:
    """True if ``text`` contains a prose sentence break (ignoring ``et al.``)."""
    return SENTENCE_SPLIT_RE.search(re.sub(r"\bet\s+al\.", "et al", text)) is not None


def _split_authors_and_rest(body: str) -> tuple[str, str]:
    """Separate a year-at-end entry's author block from its title/venue tail."""
    surname_block = SURNAME_INITIALS_AUTHORS_RE.match(body)
    if surname_block:
        return surname_block.group("authors"), surname_block.group("rest")
    parts = SENTENCE_SPLIT_RE.split(body, maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    # No prose sentence at all: the entry is just "Authors YEAR." with no title.
    return body, ""


def _title_and_venue(rest: str) -> tuple[str | None, str | None]:
    """Take the first prose sentence of ``rest`` as the title, the rest as venue."""
    rest = DOI_RE.sub("", rest).strip(" .,")
    if not rest:
        return None, None
    parts = SENTENCE_SPLIT_RE.split(rest, maxsplit=1)
    title = _clean_title(parts[0])
    venue = _clean_venue(parts[1]) if len(parts) > 1 else None
    return title, venue


def _comma_title_and_venue(rest: str) -> tuple[str | None, str | None]:
    """Split ``Title, in: Venue, YEAR.`` where a comma follows the title."""
    marker = re.search(r",?\s+(?:in:|In:|[Ii]n\s+Proc)", rest)
    if marker:
        return _clean_title(rest[: marker.start()]), _clean_venue(rest[marker.end() :])
    return _title_and_venue(rest)


def _comma_delimited_fields(body: str) -> tuple[list[str], str, str | None] | None:
    """Recover a title after an initials-first author list and comma."""
    match = COMMA_AUTHOR_PREFIX_RE.match(body)
    if match:
        authors_text = match.group("authors")
        segments = [segment.strip(" .,") for segment in match.group("rest").split(",")]
    else:
        segments = [segment.strip(" .,") for segment in body.split(",")]
        authors_text = ""

    title_index = next(
        (index for index, segment in enumerate(segments) if _is_comma_title_segment(segment)),
        None,
    )
    if title_index is None:
        return None

    title = _clean_title(segments[title_index])
    if title is None:
        return None
    if not authors_text:
        authors_text = ", ".join(segments[:title_index])
    venue = next(
        (
            _clean_venue(segment)
            for segment in segments[title_index + 1 :]
            if segment and not YEAR_RE.search(segment)
        ),
        None,
    )
    return _extract_authors(authors_text), title, venue


def _is_comma_title_segment(segment: str) -> bool:
    if YEAR_RE.search(segment) or re.search(r"\b[A-Z]\.", segment):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'’-]+", segment)
    return len(words) >= 2 and _is_title_like(segment)


def _clean_title(title: str) -> str | None:
    title = re.sub(r"^In\s+", "", title.strip(' .,“”"')).strip(" .,")
    return title or None


def _clean_venue(venue: str) -> str | None:
    """Trim a venue string at page/volume/backref/URL noise."""
    venue = DOI_RE.sub("", venue).strip(" .,")
    venue = re.split(
        r",?\s*(?:pp\.|vol\.|no\.|pages?\b|\d+\s*\(|Available\s+from|https?://|arXiv)",
        venue,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    venue = venue.strip(" .,:;")
    proceeding = re.match(r"(?:In\s+)?(Proceedings\s+of\s+.+)", venue, flags=re.IGNORECASE)
    if proceeding:
        venue = proceeding.group(1).strip(" .,")
    return venue or None


def _extract_authors(authors_text: str) -> list[str]:
    if not authors_text or not re.search(r"[A-Za-z]{2}", authors_text):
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


def _is_plausible_reference(ref: RawReference) -> bool:
    """Structural gate separating real references from appendix/junk fragments.

    A hard identifier (DOI/arXiv) is sufficient on its own. Otherwise the entry
    must carry a title-like phrase *and* either an author-name signal or a year --
    which rejects bare page/volume fragments (", pp", "Apr;6(1)", "1, 2") and
    appendix proof prose that lacks both a real author list and a real title.
    """
    if ref.doi or ref.arxiv_id:
        return True
    has_authors = _looks_like_authors(ref.authors)
    if _is_title_like(ref.title):
        return has_authors or ref.year is not None
    # A marker-backed entry with a clean author list and a year, but no parseable
    # title (a bare citation), is still a real reference -- not junk.
    return bool(ref.marker and has_authors and ref.year is not None and not ref.title)


def _is_title_like(title: str | None) -> bool:
    """True if ``title`` reads like a paper title, not a stray fragment.

    Rejects bare page/volume/URL fragments (", pp", "Apr;6(1)", "1, 2",
    "Available from ...") and appendix-proof leftovers ("(2) with coefficient 3")
    by requiring a letter-initial phrase of at least two alphabetic words.
    """
    if not title:
        return False
    stripped = title.strip()
    if len(stripped) < 6 or not stripped[:1].isalpha():
        return False
    if re.match(r"(?i)^(?:pp\.|vol\.|no\.|pages?\b|available\s+from|https?://|arxiv)", stripped):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'’-]+", stripped)
    return len(words) >= 2 or (len(words) == 1 and len(words[0]) >= 5)


def _looks_like_authors(authors: list[str]) -> bool:
    """True if any entry carries a personal-name signal (initials or two names)."""
    for author in authors:
        cleaned = author.strip()
        if re.search(r"\b[A-Z]\.", cleaned):
            return True
        capitalized = [word for word in cleaned.split() if word[:1].isupper()]
        if len(capitalized) >= 2:
            return True
    return False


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
