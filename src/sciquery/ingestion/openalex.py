from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from sciquery.ingestion._filenames import safe_filename
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.schemas import PaperMetadata

# Adapter revision recorded on each SourceRecord (FR-014).
ADAPTER_REVISION = "openalex-2026-07-15"


class OpenAlexAdapter(BaseSourceAdapter):
    source_name = "openalex"

    def __init__(
        self,
        client: httpx.Client | None = None,
        api_url: str = "https://api.openalex.org/works",
    ) -> None:
        self.client = client or httpx.Client(timeout=30)
        self.api_url = api_url

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        response = self.client.get(self.api_url, params={"search": query, "per-page": max_results})
        response.raise_for_status()
        return [self._map_item(item) for item in response.json().get("results", [])]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        if not meta.pdf_url:
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = meta.doi or meta.external_ids.get("openalex_id", meta.title)
        path = dest_dir / f"{safe_filename(filename)}.pdf"
        response = self.client.get(meta.pdf_url)
        response.raise_for_status()
        path.write_bytes(response.content)
        return path

    def _map_item(self, item: dict[str, Any]) -> PaperMetadata:
        openalex_id = item.get("id")
        ids = item.get("ids") or {}
        doi = _clean_doi(item.get("doi") or ids.get("doi"))
        source = (item.get("primary_location") or {}).get("source") or {}
        if not source:
            source = item.get("host_venue") or {}
        open_access = item.get("open_access") or {}
        primary_location = item.get("primary_location") or {}
        external_ids = {"openalex_id": openalex_id} if openalex_id else {}
        if doi:
            external_ids["doi"] = doi
        return PaperMetadata(
            title=item.get("title") or item.get("display_name") or openalex_id or "",
            abstract=_abstract(item.get("abstract_inverted_index")),
            authors=[
                authorship.get("author", {}).get("display_name")
                for authorship in item.get("authorships", [])
                if authorship.get("author", {}).get("display_name")
            ],
            venue=source.get("display_name"),
            year=item.get("publication_year"),
            doi=doi,
            source="openalex",
            source_url=openalex_id,
            pdf_url=open_access.get("oa_url"),
            external_ids=external_ids,
            keywords=[
                concept.get("display_name")
                for concept in item.get("concepts", [])
                if concept.get("display_name")
            ],
            license=primary_location.get("license"),
            source_updated_at=_updated(item.get("updated_date")),
            adapter_revision=ADAPTER_REVISION,
            raw_source=item,
        )


def _abstract(index: dict[str, list[int]] | None) -> str | None:
    if not index:
        return None
    words: list[tuple[int, str]] = []
    for word, positions in index.items():
        words.extend((position, word) for position in positions)
    return " ".join(word for _, word in sorted(words))


def _clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    return value.removeprefix("https://doi.org/").removeprefix("http://doi.org/")


def _updated(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
