from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree

import httpx

from sciquery.ingestion.base import (
    MAX_SOURCE_PDF_BYTES,
    BaseSourceAdapter,
    validate_pdf_bytes,
)
from sciquery.schemas import PaperMetadata

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _text(entry: ElementTree.Element, name: str) -> str | None:
    value = entry.findtext(f"atom:{name}", namespaces=ATOM_NS)
    return " ".join(value.split()) if value else None


def _arxiv_id(entry_id: str) -> str:
    parsed = urlparse(entry_id)
    return parsed.path.removeprefix("/abs/") if parsed.path else entry_id.rsplit("/", 1)[-1]


def _year(published: str | None) -> int | None:
    if not published or len(published) < 4:
        return None
    try:
        return int(published[:4])
    except ValueError:
        return None


class ArxivAdapter(BaseSourceAdapter):
    source_name = "arxiv"
    supports_pagination = True

    def __init__(
        self,
        client: httpx.Client | None = None,
        api_url: str = "https://export.arxiv.org/api/query",
        page_size: int = 100,
        max_pdf_bytes: int = MAX_SOURCE_PDF_BYTES,
    ) -> None:
        self.client = client or httpx.Client(timeout=30, follow_redirects=True)
        self.api_url = api_url
        self.page_size = page_size
        self.max_pdf_bytes = max_pdf_bytes

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        papers: list[PaperMetadata] = []
        start = 0
        while len(papers) < max_results:
            page = self.fetch_page(query, start, min(self.page_size, max_results - len(papers)))
            if not page:
                break
            papers.extend(page)
            start += len(page)
        return papers[:max_results]

    def fetch_page(self, query: str, start: int, page_size: int) -> list[PaperMetadata]:
        response = self.client.get(
            self.api_url,
            params={
                "search_query": query,
                "start": start,
                "max_results": page_size,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
        )
        response.raise_for_status()
        root = ElementTree.fromstring(response.text)
        papers: list[PaperMetadata] = []
        for entry in root.findall("atom:entry", namespaces=ATOM_NS):
            entry_id = _text(entry, "id") or ""
            arxiv_id = _arxiv_id(entry_id)
            pdf_url = None
            for link in entry.findall("atom:link", namespaces=ATOM_NS):
                is_pdf = (
                    link.attrib.get("title") == "pdf"
                    or link.attrib.get("type") == "application/pdf"
                )
                if is_pdf:
                    pdf_url = link.attrib.get("href")
                    break
            authors = [
                " ".join(name.text.split())
                for name in entry.findall("atom:author/atom:name", namespaces=ATOM_NS)
                if name.text
            ]
            categories = [
                category.attrib["term"]
                for category in entry.findall("atom:category", namespaces=ATOM_NS)
                if category.attrib.get("term")
            ]
            papers.append(
                PaperMetadata(
                    arxiv_id=arxiv_id,
                    title=_text(entry, "title") or arxiv_id,
                    abstract=_text(entry, "summary"),
                    authors=authors,
                    year=_year(_text(entry, "published")),
                    pdf_url=pdf_url or entry_id.replace("/abs/", "/pdf/"),
                    source="arxiv",
                    source_url=entry_id,
                    external_ids={"arxiv_id": arxiv_id},
                    keywords=categories,
                )
            )
        return papers

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        if not meta.arxiv_id:
            return None
        url = meta.pdf_url or f"https://arxiv.org/pdf/{meta.arxiv_id}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / f"{meta.arxiv_id.replace('/', '_')}.pdf"
        response = self.client.get(url)
        response.raise_for_status()
        validate_pdf_bytes(response.content, max_bytes=self.max_pdf_bytes)
        path.write_bytes(response.content)
        return path
