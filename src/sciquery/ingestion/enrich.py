from __future__ import annotations

import logging
from collections.abc import Collection
from difflib import SequenceMatcher
from string import punctuation
from typing import Protocol
from urllib.parse import quote

import httpx

from sciquery.ingestion.arxiv import ArxivAdapter
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.crossref import CrossrefAdapter
from sciquery.ingestion.dedup import normalize_title
from sciquery.ingestion.expand import fetch_arxiv_metadata_by_ids
from sciquery.ingestion.openalex import OpenAlexAdapter
from sciquery.parsing.resolve import YEAR_TOLERANCE, author_overlap
from sciquery.schemas import PaperMetadata

logger = logging.getLogger(__name__)

# Enrichment runs inline on the upload request, so it gets a tighter budget than
# the adapters' batch-ingestion default. The DOI and title paths each issue at
# most one request per provider against at most two providers, so this caps the
# added upload latency at roughly twice this value.
ENRICH_TIMEOUT_SECONDS = 10.0

# Title-search acceptance. A normalized title shorter than
# ``DISTINCTIVE_TITLE_CHARS`` is something like "introduction" or "editorial",
# which identifies nothing on its own, so it needs corroborating evidence even
# on an exact match.
DISTINCTIVE_TITLE_CHARS = 15
TITLE_MATCH_RATIO_MIN = 0.95
TITLE_SEARCH_RESULTS = 5


class AdapterProvider(Protocol):
    def __call__(self, source: str, *, client: httpx.Client | None = None) -> BaseSourceAdapter: ...


def has_enrichment_identifier(metadata: PaperMetadata) -> bool:
    return bool(metadata.arxiv_id or metadata.doi)


def can_enrich(metadata: PaperMetadata) -> bool:
    return has_enrichment_identifier(metadata) or bool(metadata.title.strip())


def enrich_metadata(
    metadata: PaperMetadata,
    adapter_for: AdapterProvider,
    *,
    protected_fields: Collection[str] = (),
) -> PaperMetadata | None:
    """Merge canonical metadata over ``metadata``, using an identifier or title.

    Returns ``None`` when the lookup produced nothing -- no identifier/title, no
    matching record, or an API/network failure -- so callers can tell a miss
    from a merge that happened to change nothing.
    """
    canonical: PaperMetadata | None = None
    with httpx.Client(timeout=ENRICH_TIMEOUT_SECONDS, follow_redirects=True) as client:
        if metadata.arxiv_id:
            canonical = _fetch_arxiv(metadata.arxiv_id, adapter_for, client)
        elif metadata.doi:
            canonical = _fetch_crossref(metadata.doi, adapter_for, client)
            if canonical is None:
                canonical = _fetch_openalex(metadata.doi, adapter_for, client)
        elif metadata.title.strip():
            canonical = _search_arxiv_by_title(metadata, adapter_for, client)
            if canonical is None:
                canonical = _search_openalex_by_title(metadata, adapter_for, client)
    if canonical is None:
        return None
    return _merge_metadata(metadata, canonical, protected_fields)


def _fetch_arxiv(
    arxiv_id: str,
    adapter_for: AdapterProvider,
    client: httpx.Client,
) -> PaperMetadata | None:
    try:
        adapter = adapter_for("arxiv", client=client)
        fetched = fetch_arxiv_metadata_by_ids([arxiv_id], adapter)
        if not fetched:
            logger.info("No arXiv enrichment metadata found for %s", arxiv_id)
            return None
        return fetched[0]
    except Exception as exc:
        logger.warning("arXiv metadata enrichment failed for %s: %s", arxiv_id, exc)
        return None


def _fetch_crossref(
    doi: str,
    adapter_for: AdapterProvider,
    client: httpx.Client,
) -> PaperMetadata | None:
    try:
        adapter = adapter_for("crossref", client=client)
        if not isinstance(adapter, CrossrefAdapter):
            raise TypeError("Crossref enrichment requires a CrossrefAdapter")
        response = adapter.client.get(f"{adapter.api_url}/{quote(doi, safe='/')}")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Crossref response was not an object")
        item = payload.get("message")
        if not isinstance(item, dict):
            raise ValueError("Crossref response did not contain a work")
        return adapter._map_item(item)
    except Exception as exc:
        level = logging.INFO if isinstance(exc, httpx.HTTPStatusError) else logging.WARNING
        logger.log(level, "Crossref metadata enrichment failed for %s: %s", doi, exc)
        return None


def _fetch_openalex(
    doi: str,
    adapter_for: AdapterProvider,
    client: httpx.Client,
) -> PaperMetadata | None:
    try:
        adapter = adapter_for("openalex", client=client)
        if not isinstance(adapter, OpenAlexAdapter):
            raise TypeError("OpenAlex enrichment requires an OpenAlexAdapter")
        response = adapter.client.get(f"{adapter.api_url}/doi:{quote(doi, safe='/')}")
        response.raise_for_status()
        item = response.json()
        if not isinstance(item, dict):
            raise ValueError("OpenAlex response did not contain a work")
        return adapter._map_item(item)
    except Exception as exc:
        level = logging.INFO if isinstance(exc, httpx.HTTPStatusError) else logging.WARNING
        logger.log(level, "OpenAlex metadata enrichment failed for %s: %s", doi, exc)
        return None


def _search_title(title: str) -> str:
    """Drop characters that break an arXiv phrase query or OpenAlex filter syntax.

    A quote ends the ``ti:"..."`` phrase early; OpenAlex splits its ``filter``
    value on commas, so a title like "Attention, Learn to Solve..." would be
    read as a second, malformed filter.
    """
    return " ".join(title.replace('"', " ").replace(",", " ").split())


def _search_arxiv_by_title(
    metadata: PaperMetadata,
    adapter_for: AdapterProvider,
    client: httpx.Client,
) -> PaperMetadata | None:
    try:
        adapter = adapter_for("arxiv", client=client)
        if not isinstance(adapter, ArxivAdapter):
            raise TypeError("arXiv title enrichment requires an ArxivAdapter")
        # fetch_page, not search: one request, no pagination round-trips.
        candidates = adapter.fetch_page(
            f'ti:"{_search_title(metadata.title)}"', 0, TITLE_SEARCH_RESULTS
        )
        accepted = _first_accepted_title_match(metadata, candidates)
        if accepted is None:
            logger.info("No accepted arXiv title enrichment match for %s", metadata.title)
        return accepted
    except Exception as exc:
        logger.warning("arXiv title metadata enrichment failed for %s: %s", metadata.title, exc)
        return None


def _search_openalex_by_title(
    metadata: PaperMetadata,
    adapter_for: AdapterProvider,
    client: httpx.Client,
) -> PaperMetadata | None:
    try:
        adapter = adapter_for("openalex", client=client)
        if not isinstance(adapter, OpenAlexAdapter):
            raise TypeError("OpenAlex title enrichment requires an OpenAlexAdapter")
        response = adapter.client.get(
            adapter.api_url,
            params={
                "filter": f"title.search:{_search_title(metadata.title)}",
                "per-page": TITLE_SEARCH_RESULTS,
            },
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("OpenAlex title search response was not an object")
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("OpenAlex title search response did not contain results")
        candidates = [adapter._map_item(item) for item in results if isinstance(item, dict)]
        accepted = _first_accepted_title_match(metadata, candidates)
        if accepted is None:
            logger.info("No accepted OpenAlex title enrichment match for %s", metadata.title)
        return accepted
    except Exception as exc:
        level = logging.INFO if isinstance(exc, httpx.HTTPStatusError) else logging.WARNING
        logger.log(
            level,
            "OpenAlex title metadata enrichment failed for %s: %s",
            metadata.title,
            exc,
        )
        return None


def _first_accepted_title_match(
    query: PaperMetadata,
    candidates: list[PaperMetadata],
) -> PaperMetadata | None:
    """Pick the candidate that is the same work as ``query``, or nothing.

    Exact normalized equality is scanned across every candidate before any fuzzy
    match is considered: providers order results by recency, not relevance, so a
    near-title sibling routinely precedes the real paper.
    """
    query_title = normalize_title(query.title)
    if not query_title:
        return None
    distinctive = len(query_title) >= DISTINCTIVE_TITLE_CHARS
    for candidate in candidates:
        if normalize_title(candidate.title) == query_title and (
            distinctive or _has_title_corroboration(query, candidate)
        ):
            return candidate
    query_versions = _version_tokens(query.title)
    for candidate in candidates:
        candidate_title = normalize_title(candidate.title)
        if (
            candidate_title
            and SequenceMatcher(None, query_title, candidate_title).ratio() >= TITLE_MATCH_RATIO_MIN
            # Version siblings ("Qwen2"/"Qwen2.5", "GPT-4"/"GPT-4o") differ by too
            # few characters for the ratio to separate them, but their
            # digit-bearing tokens always differ.
            and _version_tokens(candidate.title) == query_versions
            and _has_title_corroboration(query, candidate)
        ):
            return candidate
    return None


def _version_tokens(title: str) -> set[str]:
    """Digit-bearing words of a raw title, e.g. "Qwen2.5" or "GPT-4o".

    Taken before ``normalize_title`` collapses whitespace and punctuation, so
    model/version suffixes stay attached to the word they qualify. Titles
    carrying no digits yield an empty set, leaving the rule inert for them.
    """
    tokens = {token.strip(punctuation).casefold() for token in title.split()}
    return {token for token in tokens if any(char.isdigit() for char in token)}


def _has_title_corroboration(query: PaperMetadata, candidate: PaperMetadata) -> bool:
    """Evidence beyond the title that two records describe the same work."""
    if author_overlap(query.authors, candidate.authors) > 0:
        return True
    return (
        query.year is not None
        and candidate.year is not None
        and abs(query.year - candidate.year) <= YEAR_TOLERANCE
    )


def _merge_metadata(
    parsed: PaperMetadata,
    canonical: PaperMetadata,
    protected_fields: Collection[str],
) -> PaperMetadata:
    protected = set(protected_fields)
    updates: dict[str, object] = {}
    # ``source`` is deliberately absent: it records how a paper entered the
    # corpus, not which API described it (the SourceRecord's adapter_revision
    # carries that), so enrichment must never relabel an upload.
    for field in (
        "title",
        "abstract",
        "venue",
        "year",
        "doi",
        "arxiv_id",
        "source_url",
        "pdf_url",
        "arxiv_version",
        "license",
        "source_updated_at",
        "adapter_revision",
        "raw_source",
    ):
        value = getattr(canonical, field)
        if field not in protected and value is not None and value != "":
            updates[field] = value
    if "authors" not in protected and canonical.authors:
        updates["authors"] = canonical.authors
    if "keywords" not in protected and canonical.keywords:
        updates["keywords"] = canonical.keywords
    if "external_ids" not in protected and canonical.external_ids:
        updates["external_ids"] = {**parsed.external_ids, **canonical.external_ids}
    return parsed.model_copy(update=updates)
