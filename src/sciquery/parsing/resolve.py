from __future__ import annotations

import logging
import re
import string
from difflib import SequenceMatcher

import httpx

from sciquery.parsing.base import RawReference

logger = logging.getLogger(__name__)


class ReferenceResolver:
    def __init__(self, client: httpx.Client | None = None, timeout: float = 10.0) -> None:
        self.client = client or httpx.Client(timeout=timeout)

    def resolve(self, ref: RawReference) -> dict[str, object]:
        match = self._query_crossref(ref) or self._query_openalex(ref)
        if match is None:
            return {
                "doi": ref.doi,
                "title": ref.title,
                "venue": ref.venue,
                "year": ref.year,
                "resolution_confidence": 0.0,
            }
        return match

    def _query_crossref(self, ref: RawReference) -> dict[str, object] | None:
        try:
            response = self.client.get(
                "https://api.crossref.org/works",
                params={"query.bibliographic": ref.raw_text, "rows": "1"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("crossref reference resolution failed: %s", exc)
            return None

        items = response.json().get("message", {}).get("items", [])
        if not items:
            return None
        item = items[0]
        title = _first(item.get("title"))
        year = _crossref_year(item)
        doi = item.get("DOI") or item.get("doi")
        venue = _first(item.get("container-title"))
        return self._accepted(ref, title, year, doi, venue)

    def _query_openalex(self, ref: RawReference) -> dict[str, object] | None:
        try:
            response = self.client.get(
                "https://api.openalex.org/works",
                params={"search": ref.raw_text, "per-page": "1"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("openalex reference resolution failed: %s", exc)
            return None

        results = response.json().get("results", [])
        if not results:
            return None
        item = results[0]
        doi = item.get("doi")
        if isinstance(doi, str):
            doi = doi.removeprefix("https://doi.org/")
        source = (item.get("primary_location") or {}).get("source") or {}
        if not source:
            source = item.get("host_venue") or {}
        venue = source.get("display_name") if isinstance(source, dict) else None
        return self._accepted(ref, item.get("title"), item.get("publication_year"), doi, venue)

    def _accepted(
        self, ref: RawReference, title: object, year: object, doi: object, venue: object = None
    ) -> dict[str, object] | None:
        if not isinstance(title, str) or not _title_matches(ref.title, title):
            return None
        resolved_year = year if isinstance(year, int) else ref.year
        confidence = 0.7 + (0.15 if doi else 0.0) + (0.15 if resolved_year == ref.year else 0.0)
        return {
            "doi": doi if isinstance(doi, str) else ref.doi,
            "title": title,
            "venue": venue if isinstance(venue, str) else ref.venue,
            "year": resolved_year,
            "resolution_confidence": min(confidence, 1.0),
        }


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    cleaned = title.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_authors(authors: list[str]) -> list[str]:
    normalized = []
    table = str.maketrans("", "", string.punctuation)
    for author in authors:
        if author.strip():
            normalized.append(re.sub(r"\s+", " ", author.lower().translate(table)).strip())
    return normalized


def _title_matches(left: str | None, right: str) -> bool:
    normalized_left = normalize_title(left)
    normalized_right = normalize_title(right)
    if not normalized_left or not normalized_right:
        return False
    if SequenceMatcher(None, normalized_left, normalized_right).ratio() >= 0.85:
        return True
    left_tokens = set(normalized_left.split())
    right_tokens = set(normalized_right.split())
    overlap = len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)
    return overlap >= 0.85


def _first(value: object) -> str | None:
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    if isinstance(value, str):
        return value
    return None


def _crossref_year(item: dict[str, object]) -> int | None:
    issued = item.get("issued")
    if not isinstance(issued, dict):
        return None
    date_parts = issued.get("date-parts")
    if (
        isinstance(date_parts, list)
        and date_parts
        and isinstance(date_parts[0], list)
        and date_parts[0]
        and isinstance(date_parts[0][0], int)
    ):
        return date_parts[0][0]
    return None
