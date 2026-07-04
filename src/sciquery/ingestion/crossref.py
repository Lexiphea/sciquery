from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from sciquery.ingestion._filenames import safe_filename
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.schemas import PaperMetadata

TAG_RE = re.compile(r"<[^>]+>")

# Adapter revision recorded on each SourceRecord (FR-014).
ADAPTER_REVISION = "crossref-2026-07-15"


class CrossrefAdapter(BaseSourceAdapter):
    source_name = "crossref"

    def __init__(
        self,
        client: httpx.Client | None = None,
        api_url: str = "https://api.crossref.org/works",
    ) -> None:
        self.client = client or httpx.Client(timeout=30)
        self.api_url = api_url

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        response = self.client.get(self.api_url, params={"query": query, "rows": max_results})
        response.raise_for_status()
        items = response.json().get("message", {}).get("items", [])
        return [self._map_item(item) for item in items]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        if not meta.pdf_url:
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / f"{safe_filename(meta.doi or meta.title)}.pdf"
        response = self.client.get(meta.pdf_url)
        response.raise_for_status()
        path.write_bytes(response.content)
        return path

    def _map_item(self, item: dict[str, Any]) -> PaperMetadata:
        doi = item.get("DOI")
        links = item.get("link") or []
        pdf_url = next(
            (
                link.get("URL")
                for link in links
                if isinstance(link, dict)
                and link.get("URL")
                and (
                    "pdf" in str(link.get("content-type", "")).lower()
                    or link.get("intended-application") == "text-mining"
                )
            ),
            None,
        )
        return PaperMetadata(
            title=_first(item.get("title")) or doi or "",
            abstract=_clean_abstract(item.get("abstract")),
            authors=_authors(item.get("author") or []),
            venue=_first(item.get("container-title")),
            year=_date_year(item),
            doi=doi,
            source="crossref",
            source_url=item.get("URL"),
            pdf_url=pdf_url,
            external_ids={"doi": doi} if doi else {},
            keywords=[str(subject) for subject in item.get("subject", []) if subject],
            license=_license(item),
            source_updated_at=_deposited(item),
            adapter_revision=ADAPTER_REVISION,
            raw_source=item,
        )


def _first(value: Any) -> str | None:
    if isinstance(value, list):
        return str(value[0]) if value else None
    return str(value) if value else None


def _authors(authors: list[dict[str, Any]]) -> list[str]:
    names = []
    for author in authors:
        parts = [author.get("given"), author.get("family")]
        name = " ".join(part for part in parts if part)
        if name:
            names.append(name)
    return names


def _date_year(item: dict[str, Any]) -> int | None:
    for key in ("published-print", "published-online", "issued"):
        parts = item.get(key, {}).get("date-parts") or []
        if parts and parts[0]:
            return int(parts[0][0])
    return None


def _clean_abstract(value: str | None) -> str | None:
    if not value:
        return None
    return " ".join(TAG_RE.sub("", value).split())


def _license(item: dict[str, Any]) -> str | None:
    for entry in item.get("license") or []:
        if isinstance(entry, dict) and entry.get("URL"):
            return str(entry["URL"])
    return None


def _deposited(item: dict[str, Any]) -> datetime | None:
    for key in ("deposited", "indexed"):
        stamp = item.get(key)
        if isinstance(stamp, dict) and stamp.get("date-time"):
            try:
                return datetime.fromisoformat(str(stamp["date-time"]).replace("Z", "+00:00"))
            except ValueError:
                continue
    return None
