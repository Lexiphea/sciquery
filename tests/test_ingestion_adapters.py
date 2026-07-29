from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from sqlalchemy.orm import Session

from sciquery.ingestion import (
    ArxivAdapter,
    CrossrefAdapter,
    OpenAlexAdapter,
    SemanticScholarAdapter,
)
from sciquery.models import Citation
from sciquery.parsing.base import ParsedPaper, RawReference


def test_store_citations_skips_only_low_confidence_unresolved_references(monkeypatch) -> None:
    from sciquery.api.routes import ingest

    class ResolverCorpus:
        def resolve(self, reference: RawReference):
            if reference.raw_text == "resolved sparse reference":
                return "cited-paper", 0.95, "doi"
            return None, None, None

    monkeypatch.setattr(
        ingest, "_build_resolver_corpus", lambda session, paper_id: ResolverCorpus()
    )
    parsed = ParsedPaper(
        references=[
            RawReference(raw_text="garbage", extraction_confidence=0.2),
            RawReference(raw_text="resolved sparse reference", extraction_confidence=0.2),
            RawReference(raw_text="plausible external reference", extraction_confidence=0.4),
        ]
    )
    session = Session()
    try:
        ingest._store_citations(session, "citing-paper", parsed)
        added = [citation for citation in session.new if isinstance(citation, Citation)]
    finally:
        session.close()

    assert [citation.raw_reference for citation in added] == [
        "resolved sparse reference",
        "plausible external reference",
    ]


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
    # Ids that match neither arXiv form pass through unchanged (no version).
    assert parse_arxiv_id("not-an-arxiv-id") == ("not-an-arxiv-id", None)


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

    def flaky(
        meta: PaperMetadata,
        pdf_path: Path | None,
        pdf_hash: str | None,
    ) -> None:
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
        assert job is not None
        assert job.cursor == 1  # first page committed, cursor advanced once

    # Resume with a healthy adapter: it must continue from cursor 1, not 0.
    adapter.fetched_starts.clear()
    adapter.fetch_page = original_fetch  # type: ignore[assignment]
    resumed = runner.reprocess_failed(job_id, adapter, factory, tmp_path, process_paper=flaky)

    assert resumed.status == "completed"
    assert 0 not in adapter.fetched_starts
    # Resumes at cursor 1 and fetches through max_results (offsets 1 and 2).
    assert adapter.fetched_starts == [1, 2]
    with factory() as session:
        papers = session.scalars(select(Paper).order_by(Paper.doi)).all()
    # Exactly three distinct papers, no duplicates from the resumed page 0.
    dois = [paper.doi for paper in papers]
    assert all(doi is not None for doi in dois)
    assert sorted(doi for doi in dois if doi is not None) == ["10.1/p0", "10.1/p1", "10.1/p2"]


def test_crossref_fetch_pdf_writes_bytes_and_names_by_doi(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.test/cross.pdf"
        return httpx.Response(200, content=b"%PDF-1.4 crossref")

    adapter = CrossrefAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))
    meta = PaperMetadata(
        title="Crossref Paper",
        doi="10.2/cross",
        source="crossref",
        pdf_url="https://example.test/cross.pdf",
    )

    path = adapter.fetch_pdf(meta, tmp_path)

    assert path == tmp_path / "10.2_cross.pdf"
    assert path is not None
    assert path.read_bytes() == b"%PDF-1.4 crossref"


def test_crossref_fetch_pdf_returns_none_without_pdf_url(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
    )
    meta = PaperMetadata(title="No PDF", source="crossref")

    assert adapter.fetch_pdf(meta, tmp_path) is None


def test_crossref_search_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    adapter = CrossrefAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))

    with pytest.raises(httpx.HTTPStatusError):
        adapter.search("rag", 1)


def test_crossref_maps_year_from_published_print_before_issued() -> None:
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.2/year",
                    "title": ["Year Paper"],
                    "published-print": {"date-parts": [[2019]]},
                    "issued": {"date-parts": [[2020]]},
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

    assert paper.year == 2019


def test_crossref_missing_date_parts_yields_no_year() -> None:
    payload = {"message": {"items": [{"DOI": "10.2/no-year", "title": ["No Year"]}]}}
    adapter = CrossrefAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    paper = adapter.search("rag", 1)[0]

    assert paper.year is None


def test_crossref_license_and_deposited_extracted_from_item() -> None:
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.2/lic",
                    "title": ["Licensed Paper"],
                    "license": [{"URL": "https://example.test/license"}],
                    "deposited": {"date-time": "2024-03-01T12:00:00Z"},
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

    assert paper.license == "https://example.test/license"
    assert paper.source_updated_at is not None
    assert paper.source_updated_at.year == 2024


def test_crossref_deposited_falls_back_to_none_on_bad_timestamp() -> None:
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.2/bad-date",
                    "title": ["Bad Date"],
                    "deposited": {"date-time": "not-a-date"},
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

    assert paper.source_updated_at is None
    assert paper.license is None


def test_openalex_fetch_pdf_writes_bytes_and_names_by_doi(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF-1.4 openalex")

    adapter = OpenAlexAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))
    meta = PaperMetadata(
        title="OpenAlex Paper",
        doi="10.3/open",
        source="openalex",
        pdf_url="https://example.test/open.pdf",
    )

    path = adapter.fetch_pdf(meta, tmp_path)

    assert path == tmp_path / "10.3_open.pdf"
    assert path is not None
    assert path.read_bytes() == b"%PDF-1.4 openalex"


def test_openalex_fetch_pdf_falls_back_to_openalex_id_without_doi(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"%PDF-1.4"))
        )
    )
    meta = PaperMetadata(
        title="No DOI",
        source="openalex",
        pdf_url="https://example.test/nodoi.pdf",
        external_ids={"openalex_id": "https://openalex.org/W99"},
    )

    path = adapter.fetch_pdf(meta, tmp_path)

    assert path is not None
    assert path.name == "https___openalex.org_W99.pdf"


def test_openalex_fetch_pdf_returns_none_without_pdf_url(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = OpenAlexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
    )
    meta = PaperMetadata(title="No PDF", source="openalex")

    assert adapter.fetch_pdf(meta, tmp_path) is None


def test_openalex_search_raises_on_http_error() -> None:
    adapter = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(503, text="unavailable"))
        )
    )

    with pytest.raises(httpx.HTTPStatusError):
        adapter.search("rag", 1)


def test_openalex_falls_back_to_host_venue_when_primary_location_source_absent() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W2",
                "title": "Host Venue Paper",
                "primary_location": {},
                "host_venue": {"display_name": "Legacy Venue"},
            }
        ]
    }
    adapter = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    paper = adapter.search("rag", 1)[0]

    assert paper.venue == "Legacy Venue"


def test_openalex_doi_prefix_is_stripped() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W3",
                "doi": "https://doi.org/10.9/prefixed",
                "title": "Prefixed DOI",
            }
        ]
    }
    adapter = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    paper = adapter.search("rag", 1)[0]

    assert paper.doi == "10.9/prefixed"
    assert paper.external_ids["doi"] == "10.9/prefixed"


def test_openalex_updated_date_falls_back_to_none_on_bad_value() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W4",
                "title": "Bad Updated",
                "updated_date": "not-a-date",
            }
        ]
    }
    adapter = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    paper = adapter.search("rag", 1)[0]

    assert paper.source_updated_at is None


def test_semantic_scholar_fetch_pdf_writes_bytes_and_names_by_arxiv_id(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = SemanticScholarAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"%PDF-1.4 s2"))
        )
    )
    meta = PaperMetadata(
        title="S2 Paper",
        arxiv_id="2301.1",
        doi="10.1/s2",
        source="semantic_scholar",
        pdf_url="https://example.test/s2.pdf",
    )

    path = adapter.fetch_pdf(meta, tmp_path)

    assert path == tmp_path / "2301.1.pdf"
    assert path is not None
    assert path.read_bytes() == b"%PDF-1.4 s2"


def test_semantic_scholar_fetch_pdf_falls_back_through_id_chain(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = SemanticScholarAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"%PDF-1.4"))
        )
    )
    meta = PaperMetadata(
        title="No Arxiv No Doi",
        source="semantic_scholar",
        pdf_url="https://example.test/s2.pdf",
        external_ids={"semantic_scholar_id": "S2-42"},
    )

    path = adapter.fetch_pdf(meta, tmp_path)

    assert path is not None
    assert path.name == "S2-42.pdf"


def test_semantic_scholar_fetch_pdf_returns_none_without_pdf_url(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = SemanticScholarAdapter()
    meta = PaperMetadata(title="No PDF", source="semantic_scholar")

    assert adapter.fetch_pdf(meta, tmp_path) is None


def test_semantic_scholar_uses_settings_api_key_when_none_passed_explicitly() -> None:
    settings = type("S", (), {"semantic_scholar_api_key": "from-settings"})()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "from-settings"
        return httpx.Response(200, json={"data": []})

    adapter = SemanticScholarAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler)), settings=settings
    )

    adapter.search("rag", 1)


def test_semantic_scholar_search_raises_on_http_error() -> None:
    adapter = SemanticScholarAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(429, text="rate limited"))
        )
    )

    with pytest.raises(httpx.HTTPStatusError):
        adapter.search("rag", 1)


def test_arxiv_fetch_pdf_writes_bytes_and_slashes_legacy_id(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://arxiv.org/pdf/cs.CL/9901001"
        return httpx.Response(200, content=b"%PDF-1.4 legacy")

    adapter = ArxivAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))
    from sciquery.schemas import PaperMetadata

    meta = PaperMetadata(title="Legacy", arxiv_id="cs.CL/9901001", source="arxiv")

    path = adapter.fetch_pdf(meta, tmp_path)

    assert path == tmp_path / "cs.CL_9901001.pdf"
    assert path is not None
    assert path.read_bytes() == b"%PDF-1.4 legacy"


def test_arxiv_fetch_pdf_uses_explicit_pdf_url_over_derived_one(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://custom.test/paper.pdf"
        return httpx.Response(200, content=b"%PDF-1.4")

    adapter = ArxivAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))
    from sciquery.schemas import PaperMetadata

    meta = PaperMetadata(
        title="Custom URL",
        arxiv_id="2401.00001",
        source="arxiv",
        pdf_url="https://custom.test/paper.pdf",
    )

    adapter.fetch_pdf(meta, tmp_path)


def test_arxiv_fetch_pdf_returns_none_without_arxiv_id(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = ArxivAdapter()
    meta = PaperMetadata(title="No Arxiv Id", source="arxiv")

    assert adapter.fetch_pdf(meta, tmp_path) is None


def test_arxiv_fetch_pdf_rejects_oversized_payload(tmp_path: Path) -> None:
    from sciquery.ingestion.base import SourcePdfError
    from sciquery.schemas import PaperMetadata

    adapter = ArxivAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, content=b"%PDF-1.4" + b"0" * 4096)
            )
        ),
        max_pdf_bytes=64,
    )
    meta = PaperMetadata(title="Too Big", arxiv_id="2401.00002", source="arxiv")

    with pytest.raises(SourcePdfError) as excinfo:
        adapter.fetch_pdf(meta, tmp_path)
    assert excinfo.value.failure_code == "oversized_pdf"
    # Rejected before being written to disk.
    assert not (tmp_path / "2401.00002.pdf").exists()


def test_arxiv_fetch_pdf_rejects_bad_signature(tmp_path: Path) -> None:
    from sciquery.ingestion.base import SourcePdfError
    from sciquery.schemas import PaperMetadata

    adapter = ArxivAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, content=b"<html>not a pdf</html>")
            )
        ),
    )
    meta = PaperMetadata(title="Fake", arxiv_id="2401.00003", source="arxiv")

    with pytest.raises(SourcePdfError) as excinfo:
        adapter.fetch_pdf(meta, tmp_path)
    assert excinfo.value.failure_code == "invalid_pdf_signature"


def test_arxiv_search_stops_early_when_a_page_returns_empty() -> None:
    def feed(entries: str) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom">' + entries + "</feed>"
        )

    def entry(n: int) -> str:
        return f"""
      <entry>
        <id>http://arxiv.org/abs/2401.{n:05d}v1</id>
        <title>Paper {n}</title>
        <summary>Abstract {n}.</summary>
        <published>2024-01-02T00:00:00Z</published>
      </entry>"""

    seen_starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        seen_starts.append(start)
        if start == 0:
            return httpx.Response(200, text=feed(entry(1)))
        return httpx.Response(200, text=feed(""))

    adapter = ArxivAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)), page_size=1)

    papers = adapter.search("rag", 5)

    assert len(papers) == 1
    assert seen_starts == [0, 1]


def test_arxiv_year_parsing_handles_short_and_malformed_published() -> None:
    from sciquery.ingestion.arxiv import _year

    assert _year(None) is None
    assert _year("202") is None
    assert _year("abcd-01-01") is None
    assert _year("2024-01-02T00:00:00Z") == 2024


def test_arxiv_timestamp_parsing_returns_none_on_malformed_value() -> None:
    from sciquery.ingestion.arxiv import _timestamp

    assert _timestamp(None) is None
    assert _timestamp("not-a-timestamp") is None


def test_pymupdf_parser_times_out_with_failure_code(monkeypatch, tmp_path: Path) -> None:
    import time

    import sciquery.parsing.pymupdf_parser as parser_mod
    from sciquery.parsing.pymupdf_parser import ParseTimeoutError, PyMuPdfParser

    def slow_extract(_pdf_path: Path) -> list[list[str]]:
        time.sleep(2.0)
        return []

    monkeypatch.setattr(parser_mod, "_extract_page_lines", slow_extract)
    parser = PyMuPdfParser(timeout_seconds=0.05)

    with pytest.raises(ParseTimeoutError) as excinfo:
        parser.parse(tmp_path / "does-not-matter.pdf")
    assert excinfo.value.failure_code == "parse_timeout"
