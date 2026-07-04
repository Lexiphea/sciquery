from __future__ import annotations

from pathlib import Path

import httpx

from sciquery.ingestion import (
    ArxivAdapter,
    CrossrefAdapter,
    OpenAlexAdapter,
    SemanticScholarAdapter,
)


def test_arxiv_adapter_uses_https_query_endpoint() -> None:
    assert ArxivAdapter().api_url == "https://export.arxiv.org/api/query"


def test_arxiv_adapter_parses_atom_fixture() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <title>  Test   Paper  </title>
        <summary>  A compact abstract. </summary>
        <published>2024-01-02T00:00:00Z</published>
        <updated>2024-01-05T00:00:00Z</updated>
        <author><name>Ada Lovelace</name></author>
        <author><name>Grace Hopper</name></author>
        <link href="http://arxiv.org/pdf/2401.00001v1" title="pdf" type="application/pdf" />
        <link rel="license" href="http://creativecommons.org/licenses/by/4.0/" />
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == "rag"
        assert request.url.params["sortBy"] == "submittedDate"
        assert request.url.params["sortOrder"] == "descending"
        return httpx.Response(200, text=xml)

    adapter = ArxivAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))

    papers = adapter.search("rag", 1)

    assert len(papers) == 1
    # Identity keys on the base id; the version is split off (FR-013).
    assert papers[0].arxiv_id == "2401.00001"
    assert papers[0].arxiv_version == "1"
    assert papers[0].title == "Test Paper"
    assert papers[0].authors == ["Ada Lovelace", "Grace Hopper"]
    assert papers[0].year == 2024
    assert papers[0].source == "arxiv"
    assert papers[0].pdf_url == "http://arxiv.org/pdf/2401.00001v1"
    # License and raw source captured for the audit record (FR-014).
    assert papers[0].license == "http://creativecommons.org/licenses/by/4.0/"
    assert papers[0].source_updated_at is not None
    assert papers[0].adapter_revision == "arxiv-2026-07-15"
    assert papers[0].raw_source is not None
    assert papers[0].raw_source["base_id"] == "2401.00001"
    assert "atom_xml" in papers[0].raw_source


def test_parse_arxiv_id_splits_base_and_version() -> None:
    from sciquery.ingestion.arxiv import parse_arxiv_id

    assert parse_arxiv_id("2401.00001v2") == ("2401.00001", "2")
    assert parse_arxiv_id("2401.00001") == ("2401.00001", None)
    assert parse_arxiv_id("cs.CL/9901001v1") == ("cs.CL/9901001", "1")
    assert parse_arxiv_id("hep-th/9901001") == ("hep-th/9901001", None)


def test_semantic_scholar_adapter_parses_json_fixture() -> None:
    payload = {
        "data": [
            {
                "paperId": "S2-1",
                "title": "S2 Paper",
                "abstract": "about retrieval",
                "authors": [{"name": "Jane Doe"}],
                "year": 2023,
                "venue": "ACL",
                "externalIds": {"DOI": "10.1/s2", "ArXiv": "2301.1"},
                "openAccessPdf": {"url": "https://example.test/s2.pdf"},
                "url": "https://semanticscholar.org/paper/S2-1",
                "fieldsOfStudy": None,
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "secret"
        assert "openAccessPdf" in request.url.params["fields"]
        return httpx.Response(200, json=payload)

    adapter = SemanticScholarAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        api_key="secret",
    )

    paper = adapter.search("rag", 5)[0]

    assert paper.doi == "10.1/s2"
    assert paper.arxiv_id == "2301.1"
    assert paper.authors == ["Jane Doe"]
    assert paper.venue == "ACL"
    assert paper.pdf_url == "https://example.test/s2.pdf"
    assert paper.external_ids["semantic_scholar_id"] == "S2-1"
    assert paper.keywords == []


def test_crossref_adapter_parses_json_fixture() -> None:
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.2/cross",
                    "title": ["Crossref Paper"],
                    "abstract": "<jats:p>Abstract text.</jats:p>",
                    "author": [{"given": "Alan", "family": "Turing"}],
                    "container-title": ["Nature"],
                    "issued": {"date-parts": [[2022, 5, 1]]},
                    "URL": "https://doi.org/10.2/cross",
                    "link": [
                        {
                            "URL": "https://example.test/cross.pdf",
                            "content-type": "application/pdf",
                        }
                    ],
                }
            ]
        }
    }
    adapter = CrossrefAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    paper = adapter.search("rag", 1)[0]

    assert paper.doi == "10.2/cross"
    assert paper.title == "Crossref Paper"
    assert paper.abstract == "Abstract text."
    assert paper.authors == ["Alan Turing"]
    assert paper.year == 2022
    assert paper.pdf_url == "https://example.test/cross.pdf"


def test_openalex_adapter_parses_json_fixture() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.3/open",
                "title": "OpenAlex Paper",
                "abstract_inverted_index": {"hello": [0], "world": [1]},
                "authorships": [{"author": {"display_name": "Marie Curie"}}],
                "publication_year": 2021,
                "primary_location": {"source": {"display_name": "Science"}},
                "open_access": {"oa_url": "https://example.test/open.pdf"},
            }
        ]
    }
    adapter = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    paper = adapter.search("rag", 1)[0]

    assert paper.doi == "10.3/open"
    assert paper.external_ids["openalex_id"] == "https://openalex.org/W1"
    assert paper.abstract == "hello world"
    assert paper.authors == ["Marie Curie"]
    assert paper.venue == "Science"
    assert paper.pdf_url == "https://example.test/open.pdf"


def test_arxiv_search_paginates_across_multiple_pages() -> None:
    def entry(n: int) -> str:
        return f"""
      <entry>
        <id>http://arxiv.org/abs/2401.{n:05d}v1</id>
        <title>Paper {n}</title>
        <summary>Abstract {n}.</summary>
        <published>2024-01-02T00:00:00Z</published>
        <link href="http://arxiv.org/pdf/2401.{n:05d}v1" title="pdf" type="application/pdf" />
      </entry>"""

    def feed(entries: str) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom">' + entries + "</feed>"
        )

    seen_starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        seen_starts.append(start)
        # Two full pages of 2, then empty.
        ids = {0: [1, 2], 2: [3, 4]}.get(start, [])
        return httpx.Response(200, text=feed("".join(entry(n) for n in ids)))

    adapter = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        page_size=2,
    )

    papers = adapter.search("rag", 4)

    assert [p.arxiv_id for p in papers] == [
        "2401.00001",
        "2401.00002",
        "2401.00003",
        "2401.00004",
    ]
    assert [p.arxiv_version for p in papers] == ["1", "1", "1", "1"]
    # max_results is reached exactly at the end of the second page, so no third
    # request is issued.
    assert seen_starts == [0, 2]


def test_paginated_job_resumes_from_cursor_without_duplicates(tmp_path: Path) -> None:
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from sciquery.ingestion import IngestionJobRunner
    from sciquery.ingestion.base import BaseSourceAdapter
    from sciquery.models import Base, IngestionJob, Paper
    from sciquery.schemas import PaperMetadata

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    class PagingAdapter(BaseSourceAdapter):
        source_name = "paging"
        supports_pagination = True
        page_size = 1

        def __init__(self) -> None:
            self.fetched_starts: list[int] = []

        def search(self, query: str, max_results: int) -> list[PaperMetadata]:  # pragma: no cover
            raise AssertionError("paginated path should use fetch_page")

        def fetch_page(self, query: str, start: int, page_size: int) -> list[PaperMetadata]:
            self.fetched_starts.append(start)
            if start >= 3:
                return []
            return [PaperMetadata(title=f"Paper {start}", doi=f"10.1/p{start}", source="paging")]

        def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
            return None

    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    adapter = PagingAdapter()

    # First run: crash after the first page by making processing raise once the
    # cursor has advanced to 1.
    with factory() as session:
        job = IngestionJob(
            source="paging",
            status="pending",
            params={"query": "rag", "max_results": 3},
            error_log=[],
            cursor=0,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    def flaky(meta: PaperMetadata, pdf_path: Path | None) -> None:
        pass

    # Simulate a crash: run one page then stop by monkeypatching fetch_page to
    # raise after the first page is durably committed.
    original_fetch = adapter.fetch_page

    def crashing_fetch(query: str, start: int, page_size: int) -> list[PaperMetadata]:
        if start == 1:
            raise RuntimeError("crash mid-run")
        return original_fetch(query, start, page_size)

    adapter.fetch_page = crashing_fetch  # type: ignore[assignment]
    crashed = runner.reprocess_failed(job_id, adapter, factory, tmp_path, process_paper=flaky)
    assert crashed.status == "failed"

    with factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job.cursor == 1  # first page committed, cursor advanced once

    # Resume with a healthy adapter: it must continue from cursor 1, not 0.
    adapter.fetched_starts.clear()
    adapter.fetch_page = original_fetch  # type: ignore[assignment]
    resumed = runner.reprocess_failed(job_id, adapter, factory, tmp_path, process_paper=flaky)

    assert resumed.status == "completed"
    assert 0 not in adapter.fetched_starts  # page 0 not re-fetched
    # Resumes at cursor 1 and fetches through max_results (offsets 1 and 2).
    assert adapter.fetched_starts == [1, 2]
    with factory() as session:
        papers = session.scalars(select(Paper).order_by(Paper.doi)).all()
    # Exactly three distinct papers, no duplicates from the resumed page 0.
    assert sorted(p.doi for p in papers) == ["10.1/p0", "10.1/p1", "10.1/p2"]


def test_pymupdf_parser_times_out_with_failure_code(monkeypatch, tmp_path: Path) -> None:
    import time

    import sciquery.parsing.pymupdf_parser as parser_mod
    from sciquery.parsing.pymupdf_parser import ParseTimeoutError, PyMuPdfParser

    def slow_extract(_pdf_path: Path) -> list[list[str]]:
        time.sleep(2.0)
        return []

    monkeypatch.setattr(parser_mod, "_extract_page_lines", slow_extract)
    parser = PyMuPdfParser(timeout_seconds=0.05)

    import pytest

    with pytest.raises(ParseTimeoutError) as excinfo:
        parser.parse(tmp_path / "does-not-matter.pdf")
    assert excinfo.value.failure_code == "parse_timeout"
