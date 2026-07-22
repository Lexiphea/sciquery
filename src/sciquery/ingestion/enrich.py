from __future__ import annotations

import logging
from collections.abc import Collection
from typing import Protocol
from urllib.parse import quote

import httpx

from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.crossref import CrossrefAdapter
from sciquery.ingestion.expand import fetch_arxiv_metadata_by_ids
from sciquery.ingestion.openalex import OpenAlexAdapter
from sciquery.schemas import PaperMetadata

logger = logging.getLogger(__name__)

# Enrichment runs inline on the upload request, so it gets a tighter budget than
# the adapters' batch-ingestion default. The DOI path may try two providers, so
# this caps the added upload latency at roughly twice this value.
ENRICH_TIMEOUT_SECONDS = 10.0


class AdapterProvider(Protocol):
    def __call__(self, source: str, *, client: httpx.Client | None = None) -> BaseSourceAdapter: ...


def has_enrichment_identifier(metadata: PaperMetadata) -> bool:
    return bool(metadata.arxiv_id or metadata.doi)


def enrich_metadata(
    metadata: PaperMetadata,
    adapter_for: AdapterProvider,
    *,
    protected_fields: Collection[str] = (),
) -> PaperMetadata | None:
    """Merge canonical metadata over ``metadata``, keyed on its arXiv id or DOI.

    Returns ``None`` when the lookup produced nothing -- no identifier, no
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
