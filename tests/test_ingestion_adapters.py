from __future__ import annotations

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
        <author><name>Ada Lovelace</name></author>
        <author><name>Grace Hopper</name></author>
        <link href="http://arxiv.org/pdf/2401.00001v1" title="pdf" type="application/pdf" />
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == "rag"
        return httpx.Response(200, text=xml)

    adapter = ArxivAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))

    papers = adapter.search("rag", 1)

    assert len(papers) == 1
    assert papers[0].arxiv_id == "2401.00001v1"
    assert papers[0].title == "Test Paper"
    assert papers[0].authors == ["Ada Lovelace", "Grace Hopper"]
    assert papers[0].year == 2024
    assert papers[0].source == "arxiv"
    assert papers[0].pdf_url == "http://arxiv.org/pdf/2401.00001v1"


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
