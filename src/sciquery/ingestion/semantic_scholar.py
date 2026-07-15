from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from sciquery.ingestion._filenames import safe_filename
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.schemas import PaperMetadata

# Adapter revision recorded on each SourceRecord (FR-014).
ADAPTER_REVISION = "semantic_scholar-2026-07-15"


class SemanticScholarAdapter(BaseSourceAdapter):
    source_name = "semantic_scholar"

    def __init__(
        self,
        client: httpx.Client | None = None,
        api_key: str | None = None,
        settings: Any | None = None,
        api_url: str = "https://api.semanticscholar.org/graph/v1/paper/search",
    ) -> None:
        self.client = client or httpx.Client(timeout=30)
        self.api_key = api_key or getattr(settings, "semantic_scholar_api_key", None)
        self.api_url = api_url

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        headers = {"x-api-key": self.api_key} if self.api_key else None
        response = self.client.get(
            self.api_url,
            params={
                "query": query,
                "limit": max_results,
                "fields": (
                    "title,abstract,authors,year,venue,externalIds,openAccessPdf,url,fieldsOfStudy"
                ),
            },
            headers=headers,
        )
        response.raise_for_status()
        papers = []
        for item in response.json().get("data", []):
            external_ids = {
                str(key): str(value)
                for key, value in (item.get("externalIds") or {}).items()
                if value
            }
            open_pdf = item.get("openAccessPdf") or {}
            papers.append(
                PaperMetadata(
                    title=item.get("title") or item.get("paperId") or "",
                    abstract=item.get("abstract"),
                    authors=[
                        author["name"]
                        for author in item.get("authors", [])
                        if isinstance(author, dict) and author.get("name")
                    ],
                    venue=item.get("venue") or None,
                    year=item.get("year"),
                    doi=external_ids.get("DOI"),
                    arxiv_id=external_ids.get("ArXiv"),
                    source="semantic_scholar",
                    source_url=item.get("url"),
                    pdf_url=open_pdf.get("url"),
                    external_ids=external_ids
                    | {"semantic_scholar_id": str(item.get("paperId", ""))},
                    keywords=[str(field) for field in item.get("fieldsOfStudy") or [] if field],
                    license=(item.get("openAccessPdf") or {}).get("license"),
                    adapter_revision=ADAPTER_REVISION,
                    raw_source=item,
                )
            )
        return papers

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        if not meta.pdf_url:
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            meta.arxiv_id or meta.doi or meta.external_ids.get("semantic_scholar_id") or meta.title
        )
        path = dest_dir / f"{safe_filename(filename)}.pdf"
        response = self.client.get(meta.pdf_url)
        response.raise_for_status()
        path.write_bytes(response.content)
        return path
