from __future__ import annotations

import re
from datetime import datetime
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

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

# Adapter revision recorded on each SourceRecord (FR-014) so an operator can
# tell which adapter produced a captured payload and re-normalize after a change.
ADAPTER_REVISION = "arxiv-2026-07-15"

# Modern (YYMM.number) and legacy (archive[.SUBJ]/YYMMnumber) arXiv ids, each
# optionally suffixed with vN.
_MODERN_ID_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v(\d+))?$")
_LEGACY_ID_RE = re.compile(r"^([a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v(\d+))?$")


def _text(entry: ElementTree.Element, name: str) -> str | None:
    value = entry.findtext(f"atom:{name}", namespaces=ATOM_NS)
    return " ".join(value.split()) if value else None


def _arxiv_id(entry_id: str) -> str:
    parsed = urlparse(entry_id)
    return parsed.path.removeprefix("/abs/") if parsed.path else entry_id.rsplit("/", 1)[-1]


def parse_arxiv_id(raw_id: str) -> tuple[str, str | None]:
    """Split an arXiv id into ``(base_id, version)``.

    The base id is the version-stable paper identity (FR-013); ``version`` is
    the numeric ``vN`` suffix (as a string) or ``None`` when absent. Ids that do
    not match a known arXiv form are returned unchanged with no version.
    """
    candidate = raw_id.strip()
    for pattern in (_MODERN_ID_RE, _LEGACY_ID_RE):
        match = pattern.match(candidate)
        if match:
            return match.group(1), match.group(2)
    return candidate, None


def _year(published: str | None) -> int | None:
    if not published or len(published) < 4:
        return None
    try:
        return int(published[:4])
    except ValueError:
        return None


def _timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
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
            versioned_id = _arxiv_id(entry_id)
            base_id, version = parse_arxiv_id(versioned_id)
            pdf_url = None
            license_uri = None
            for link in entry.findall("atom:link", namespaces=ATOM_NS):
                if link.attrib.get("rel") == "license":
                    license_uri = link.attrib.get("href")
                is_pdf = (
                    link.attrib.get("title") == "pdf"
                    or link.attrib.get("type") == "application/pdf"
                )
                if is_pdf and pdf_url is None:
                    pdf_url = link.attrib.get("href")
            license_uri = license_uri or _text(entry, "arxiv:license")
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
            updated = _text(entry, "updated")
            published = _text(entry, "published")
            raw_source = {
                "id": entry_id,
                "arxiv_id": versioned_id,
                "base_id": base_id,
                "version": version,
                "title": _text(entry, "title"),
                "summary": _text(entry, "summary"),
                "published": published,
                "updated": updated,
                "authors": authors,
                "categories": categories,
                "license": license_uri,
                "doi": _text(entry, "arxiv:doi"),
                "journal_ref": _text(entry, "arxiv:journal_ref"),
                "comment": _text(entry, "arxiv:comment"),
                "atom_xml": ElementTree.tostring(entry, encoding="unicode"),
            }
            papers.append(
                PaperMetadata(
                    arxiv_id=base_id,
                    arxiv_version=version,
                    title=_text(entry, "title") or base_id,
                    abstract=_text(entry, "summary"),
                    authors=authors,
                    year=_year(published),
                    pdf_url=pdf_url or entry_id.replace("/abs/", "/pdf/"),
                    source="arxiv",
                    source_url=entry_id,
                    external_ids={"arxiv_id": base_id},
                    keywords=categories,
                    license=license_uri,
                    source_updated_at=_timestamp(updated),
                    adapter_revision=ADAPTER_REVISION,
                    raw_source=raw_source,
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
