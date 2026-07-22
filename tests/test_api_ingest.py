# ruff: noqa: F811 -- every test function's `api_world` parameter shadows the
# fixture re-exported via import below; that's the intended pytest pattern for
# sharing a fixture defined in another test module, not an actual redefinition.
from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from sqlalchemy import select
from tests.test_api import ApiWorld, _read_sse, _write_pdf, api_world  # noqa: F401, F811

import sciquery.api.routes.ingest as ingest_routes
from sciquery.api.container import AppState
from sciquery.api.routes.ingest import (
    ARXIV_CATEGORY_ALLOWLIST,
    SourceIngestRequest,
    _build_resolver_corpus,
    _chunk_rows,
    _compose_source_query,
    _context_for_reference,
    _inferred_title,
    _metadata_from_upload,
    _rebuild_general_baseline_index,
    _rebuild_keyword_indexes,
    _rebuild_namespace,
    _resolve_reference,
    _run_expand_job,
    _run_source_job,
    process_ingested_paper,
)
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.ingestion import ArxivAdapter, CrossrefAdapter, OpenAlexAdapter
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.enrich import _first_accepted_title_match
from sciquery.ingestion.expand import EXPANSION_SOURCE, ExpansionAdapter
from sciquery.ingestion.pipeline import group_chunks_by_paper, paper_index_text
from sciquery.models import Base, Chunk, Citation, IngestionJob, Paper, SourceRecord
from sciquery.parsing.base import CitationContext, ParsedPaper, RawReference, Section
from sciquery.schemas import PaperMetadata


class _StubEmbedder(BaseEmbedder):
    """Zero-vector embedder for tests that must not load a real model."""

    model_name = "stub"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 4), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)


def test_upload_rejects_file_over_size_limit(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sciquery.api.routes.ingest as ingest_module

    # Exercise the size guard without allocating a real 50MB+ payload: shrink the
    # module's cap for this call only.
    monkeypatch.setattr(ingest_module, "MAX_UPLOAD_BYTES", 4)
    oversized = b"%PDF-1.4\n" + b"0" * 16
    response = api_world.client.post(
        "/ingest/upload",
        files={"file": ("big.pdf", oversized, "application/pdf")},
    )
    assert response.status_code == 413


def test_upload_derived_identifier_does_not_replace_existing_paper(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        existing = Paper(
            title="Existing Paper",
            doi="10.5555/existing",
            doi_key="10.5555/existing",
        )
        session.add(existing)
        session.flush()
        session.add(
            Chunk(
                paper_id=existing.paper_id,
                section_name="Body",
                chunk_index=0,
                text="Existing content must survive.",
                token_count=4,
            )
        )
        session.commit()
        existing_id = existing.paper_id

    api_world.state.parser = lambda _path: ParsedPaper(
        title="Different Uploaded Paper",
        doi="10.5555/existing",
        sections=[Section(name="Body", text="New upload content.")],
    )
    pdf_path = api_world.tmp_path / "different.pdf"
    _write_pdf(pdf_path, "Different Uploaded Paper")
    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            files={"file": ("different.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    assert response.json()["paper_id"] != existing_id
    with api_world.session_factory() as session:
        existing_chunk = session.scalar(select(Chunk).where(Chunk.paper_id == existing_id))
        uploaded = session.get(Paper, response.json()["paper_id"])
        assert existing_chunk is not None
        assert existing_chunk.text == "Existing content must survive."
        assert uploaded is not None
        assert uploaded.doi == "10.5555/existing"
        assert uploaded.doi_key is None


def test_upload_explicit_identifier_can_update_existing_paper(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        existing = Paper(
            title="Existing Explicit Paper",
            doi="10.5555/explicit",
            doi_key="10.5555/explicit",
        )
        session.add(existing)
        session.commit()
        existing_id = existing.paper_id

    api_world.state.parser = lambda _path: ParsedPaper(
        title="Replacement",
        sections=[Section(name="Body", text="Replacement content.")],
    )
    pdf_path = api_world.tmp_path / "explicit.pdf"
    _write_pdf(pdf_path, "Replacement")
    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            data={"doi": "10.5555/explicit"},
            files={"file": ("explicit.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    assert response.json()["paper_id"] == existing_id


def test_upload_empty_identifiers_do_not_merge(api_world: ApiWorld) -> None:
    api_world.state.parser = lambda _path: ParsedPaper(
        sections=[Section(name="Body", text="Upload content.")],
    )
    responses = []
    for filename, title, doi in (
        ("empty-prefix.pdf", "Empty Prefix One", "doi:"),
        ("empty-url.pdf", "Empty Prefix Two", "https://doi.org/"),
    ):
        pdf_path = api_world.tmp_path / filename
        _write_pdf(pdf_path, title)
        with pdf_path.open("rb") as handle:
            responses.append(
                api_world.client.post(
                    "/ingest/upload",
                    data={"title": title, "doi": doi},
                    files={"file": (filename, handle.read(), "application/pdf")},
                )
            )

    assert all(response.status_code == 200 for response in responses)
    paper_ids = [response.json()["paper_id"] for response in responses]
    assert len(set(paper_ids)) == 2
    with api_world.session_factory() as session:
        papers = [session.get(Paper, paper_id) for paper_id in paper_ids]
        assert all(
            paper is not None and paper.doi is None and paper.doi_key is None for paper in papers
        )


def test_upload_parser_title_does_not_drive_title_year_dedup(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        existing = Paper(
            title="Colliding XMP Title",
            year=2026,
            pdf_hash="existing-pdf-hash",
        )
        session.add(existing)
        session.commit()
        existing_id = existing.paper_id

    api_world.state.parser = lambda _path: ParsedPaper(
        title="Colliding XMP Title",
        title_source="xmp",
        sections=[Section(name="Body", text="Unrelated upload content.")],
    )
    pdf_path = api_world.tmp_path / "unrelated.pdf"
    _write_pdf(pdf_path, "Unrelated upload content.")
    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            data={"year": "2026"},
            files={"file": ("unrelated.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    assert response.json()["paper_id"] != existing_id
    with api_world.session_factory() as session:
        existing = session.scalar(select(Paper).where(Paper.paper_id == existing_id))
        assert existing is not None
        assert existing.pdf_hash == "existing-pdf-hash"
        assert session.scalar(select(Paper).where(Paper.title == "Colliding XMP Title").offset(1))


def test_upload_rejects_pdf_without_header(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/ingest/upload",
        files={"file": ("fake.pdf", b"not really a pdf body", "application/pdf")},
    )
    assert response.status_code == 422
    assert "PDF header" in response.json()["detail"]


def test_upload_stream_reports_each_stage_and_the_upload_result(api_world: ApiWorld) -> None:
    api_world.state.parser = lambda _path: ParsedPaper(
        title="Streamed Paper",
        sections=[Section(name="Body", text="Streamed upload content.")],
    )
    pdf_path = api_world.tmp_path / "streamed.pdf"
    _write_pdf(pdf_path, "Streamed Paper")
    payload = pdf_path.read_bytes()

    stream = api_world.client.post(
        "/ingest/upload/stream",
        files={"file": ("streamed.pdf", payload, "application/pdf")},
    )
    assert stream.status_code == 200
    events = _read_sse(stream.iter_lines())
    assert [name for name, _payload in events] == [
        "stage",
        "stage",
        "stage",
        "stage",
        "result",
    ]
    assert [event["stage"] for name, event in events if name == "stage"] == [
        "parsing",
        "metadata",
        "storing",
        "indexing",
    ]

    plain = api_world.client.post(
        "/ingest/upload",
        files={"file": ("streamed.pdf", payload, "application/pdf")},
    )
    assert plain.status_code == 200
    streamed_result = events[-1][1]
    assert streamed_result.keys() == plain.json().keys()
    # Re-uploading the same bytes dedupes onto the paper the stream created.
    assert streamed_result["paper_id"] == plain.json()["paper_id"]
    assert streamed_result["chunks"] == plain.json()["chunks"]


def test_upload_enriches_arxiv_metadata_and_reports_sse_stage(api_world: ApiWorld) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2501.12345v2</id>
        <title>Canonical API Title</title>
        <summary>Canonical external abstract.</summary>
        <published>2025-01-02T00:00:00Z</published>
        <updated>2025-02-03T00:00:00Z</updated>
        <author><name>API Author</name></author>
        <category term="cs.IR" />
        <link href="https://arxiv.org/pdf/2501.12345v2" title="pdf"
              type="application/pdf" />
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == "id:2501.12345"
        return httpx.Response(200, text=xml)

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["arxiv"] = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    api_world.state.parser = lambda _path: ParsedPaper(
        title="Parsed PDF Title",
        authors=["Parsed Author"],
        arxiv_id="2501.12345",
        sections=[Section(name="Abstract", text="Parsed abstract.")],
    )
    pdf_path = api_world.tmp_path / "arxiv-stamped.pdf"
    _write_pdf(pdf_path, "Parsed PDF Title")

    stream = api_world.client.post(
        "/ingest/upload/stream",
        data={"title": "User-Supplied Title"},
        files={"file": ("arxiv-stamped.pdf", pdf_path.read_bytes(), "application/pdf")},
    )

    assert stream.status_code == 200
    events = _read_sse(stream.iter_lines())
    assert [event["stage"] for name, event in events if name == "stage"] == [
        "parsing",
        "metadata",
        "enriching",
        "storing",
        "indexing",
    ]
    paper_id = events[-1][1]["paper_id"]
    with api_world.session_factory() as session:
        paper = session.get(Paper, paper_id)
        assert paper is not None
        assert paper.title == "User-Supplied Title"
        assert paper.abstract == "Canonical external abstract."
        assert paper.authors == ["API Author"]
        assert paper.year == 2025
        assert paper.keywords == ["cs.IR"]
        # Enrichment describes the paper; it must not relabel how it arrived.
        assert paper.source == "upload"
        source_record = session.scalar(
            select(SourceRecord).where(SourceRecord.paper_id == paper_id)
        )
        assert source_record is not None
        assert (source_record.adapter_revision or "").startswith("arxiv")
        assert source_record.raw_payload is not None


def test_upload_without_identifiers_enriches_by_title_and_reports_sse_stage(
    api_world: ApiWorld,
) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2607.12345v2</id>
        <title>Title-Search Enrichment</title>
        <summary>Found by exact normalized title.</summary>
        <published>2026-07-02T00:00:00Z</published>
        <updated>2026-07-03T00:00:00Z</updated>
        <author><name>Title Searcher</name></author>
      </entry>
    </feed>
    """

    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        assert request.url.params["search_query"] == 'ti:"Title Search Enrichment"'
        assert request.url.params["max_results"] == "5"
        assert request.url.params["start"] == "0"
        return httpx.Response(200, text=xml)

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["arxiv"] = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    api_world.state.parser = lambda _path: ParsedPaper(
        title="Title Search Enrichment",
        sections=[Section(name="Body", text="Title search upload.")],
    )
    pdf_path = api_world.tmp_path / "title-search.pdf"
    _write_pdf(pdf_path, "Title Search Enrichment")

    stream = api_world.client.post(
        "/ingest/upload/stream",
        files={"file": ("title-search.pdf", pdf_path.read_bytes(), "application/pdf")},
    )

    assert stream.status_code == 200
    events = _read_sse(stream.iter_lines())
    assert [event["stage"] for name, event in events if name == "stage"] == [
        "parsing",
        "metadata",
        "enriching",
        "storing",
        "indexing",
    ]
    with api_world.session_factory() as session:
        paper = session.get(Paper, events[-1][1]["paper_id"])
        assert paper is not None
        assert paper.title == "Title-Search Enrichment"
        assert paper.abstract == "Found by exact normalized title."
        assert paper.authors == ["Title Searcher"]
        assert paper.year == 2026
        assert paper.arxiv_id == "2607.12345"
    assert requests == 1


def test_upload_title_enrichment_rejects_an_uncorroborated_near_match(
    api_world: ApiWorld,
) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2607.54321v1</id>
        <title>A Study of Neural Search System</title>
        <summary>Wrong work abstract.</summary>
        <published>2026-07-02T00:00:00Z</published>
        <author><name>Wrong Author</name></author>
      </entry>
    </feed>
    """

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["arxiv"] = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=xml)))
    )
    api_world.state.source_adapters["openalex"] = OpenAlexAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"results": []}))
        )
    )
    api_world.state.parser = lambda _path: ParsedPaper(
        title="A Study of Neural Search Systems",
        sections=[Section(name="Abstract", text="Parsed-only abstract.")],
    )
    pdf_path = api_world.tmp_path / "near-title.pdf"
    _write_pdf(pdf_path, "A Study of Neural Search Systems")

    response = api_world.client.post(
        "/ingest/upload",
        files={"file": ("near-title.pdf", pdf_path.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    with api_world.session_factory() as session:
        paper = session.get(Paper, response.json()["paper_id"])
        assert paper is not None
        assert paper.title == "A Study of Neural Search Systems"
        assert paper.abstract == "Parsed-only abstract."
        assert paper.authors is None
        assert paper.arxiv_id is None


def test_upload_title_enrichment_falls_back_to_openalex_with_year_corroboration(
    api_world: ApiWorld,
) -> None:
    work = {
        "id": "https://openalex.org/W-title",
        "doi": "https://doi.org/10.5555/title-fallback",
        "title": "Robust Neural Retrieval for Scientific Literatures",
        "abstract_inverted_index": {"OpenAlex": [0], "fallback.": [1]},
        "authorships": [{"author": {"display_name": "Fallback Author"}}],
        "publication_year": 2025,
        "primary_location": {"source": {"display_name": "Fallback Venue"}},
    }

    def openalex_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["filter"] == (
            "title.search:Robust Neural Retrieval for Scientific Literature"
        )
        assert request.url.params["per-page"] == "5"
        return httpx.Response(200, json={"results": [work]})

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["arxiv"] = ArxivAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    text='<feed xmlns="http://www.w3.org/2005/Atom"></feed>',
                )
            )
        )
    )
    api_world.state.source_adapters["openalex"] = OpenAlexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(openalex_handler))
    )
    api_world.state.parser = lambda _path: ParsedPaper(
        title="Robust Neural Retrieval for Scientific Literature",
        sections=[Section(name="Body", text="OpenAlex fallback upload.")],
    )
    pdf_path = api_world.tmp_path / "openalex-title.pdf"
    _write_pdf(pdf_path, "Robust Neural Retrieval for Scientific Literature")

    response = api_world.client.post(
        "/ingest/upload",
        data={"year": "2024"},
        files={"file": ("openalex-title.pdf", pdf_path.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    with api_world.session_factory() as session:
        paper = session.get(Paper, response.json()["paper_id"])
        assert paper is not None
        assert paper.title == "Robust Neural Retrieval for Scientific Literatures"
        assert paper.abstract == "OpenAlex fallback."
        assert paper.authors == ["Fallback Author"]
        assert paper.year == 2024
        assert paper.venue == "Fallback Venue"
        assert paper.doi == "10.5555/title-fallback"


def test_title_gate_prefers_an_exact_match_over_an_earlier_fuzzy_candidate() -> None:
    query = PaperMetadata(title="Qwen2 Technical Report", year=2024)
    fuzzy = PaperMetadata(title="Qwen2 Technical Reports", year=2024, arxiv_id="2412.99999")
    exact = PaperMetadata(title="Qwen2 Technical Report", year=2024, arxiv_id="2407.10671")

    # Providers order by recency, so the near-title candidate arrives first.
    assert _first_accepted_title_match(query, [fuzzy]) is fuzzy
    assert _first_accepted_title_match(query, [fuzzy, exact]) is exact


@pytest.mark.parametrize(
    ("title", "sibling_title"),
    [
        ("Qwen2 Technical Report", "Qwen2.5 Technical Report"),
        ("GPT-4 Technical Report", "GPT-4o Technical Report"),
    ],
)
def test_title_gate_rejects_a_version_sibling(title: str, sibling_title: str) -> None:
    query = PaperMetadata(title=title, year=2024, authors=["Ada Lovelace"])
    sibling = PaperMetadata(title=sibling_title, year=2024, authors=["Ada Lovelace"])

    # Matching authors and year cannot rescue a differing version token.
    assert _first_accepted_title_match(query, [sibling]) is None


def test_title_gate_requires_corroboration_for_a_generic_title() -> None:
    query = PaperMetadata(title="Introduction")
    candidate = PaperMetadata(title="Introduction", year=2010, authors=["Someone Else"])

    assert _first_accepted_title_match(query, [candidate]) is None
    dated = query.model_copy(update={"year": 2010})
    assert _first_accepted_title_match(dated, [candidate]) is candidate


def test_title_gate_matches_surnames_across_author_name_orders() -> None:
    query = PaperMetadata(title="Deep Learning", authors=["Vaswani, Ashish"])
    candidate = PaperMetadata(title="Deep Learning", authors=["Ashish Vaswani"])

    assert _first_accepted_title_match(query, [candidate]) is candidate


def test_title_gate_does_not_corroborate_a_surname_inside_another_name() -> None:
    query = PaperMetadata(title="Deep Learning", authors=["Wei Li"])
    candidate = PaperMetadata(title="Deep Learning", authors=["Elizabeth Olivier"])

    assert _first_accepted_title_match(query, [candidate]) is None


def test_upload_doi_enrichment_falls_back_to_openalex(api_world: ApiWorld) -> None:
    work = {
        "id": "https://openalex.org/W1",
        "doi": "https://doi.org/10.5555/fallback",
        "title": "OpenAlex Canonical Title",
        "abstract_inverted_index": {"Fallback": [0], "abstract.": [1]},
        "authorships": [{"author": {"display_name": "OpenAlex Author"}}],
        "publication_year": 2024,
        "primary_location": {"source": {"display_name": "Fallback Journal"}},
    }
    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(404)))
    )
    api_world.state.source_adapters["openalex"] = OpenAlexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=work)))
    )
    api_world.state.parser = lambda _path: ParsedPaper(
        title="Parsed DOI Title",
        authors=["Parsed Author"],
        doi="10.5555/fallback",
        sections=[Section(name="Abstract", text="Parsed abstract.")],
    )
    pdf_path = api_world.tmp_path / "doi-stamped.pdf"
    _write_pdf(pdf_path, "Parsed DOI Title")

    response = api_world.client.post(
        "/ingest/upload",
        files={"file": ("doi-stamped.pdf", pdf_path.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    with api_world.session_factory() as session:
        paper = session.get(Paper, response.json()["paper_id"])
        assert paper is not None
        assert paper.title == "OpenAlex Canonical Title"
        assert paper.abstract == "Fallback abstract."
        assert paper.authors == ["OpenAlex Author"]
        assert paper.venue == "Fallback Journal"
        assert paper.year == 2024
        assert paper.source == "upload"


def test_upload_succeeds_when_metadata_enrichment_fails(api_world: ApiWorld) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("arXiv is unavailable", request=request)

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["arxiv"] = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    api_world.state.parser = lambda _path: ParsedPaper(
        title="Parsed-Only Title",
        authors=["Parsed Author"],
        arxiv_id="2502.54321",
        sections=[Section(name="Abstract", text="Parsed-only abstract.")],
    )
    pdf_path = api_world.tmp_path / "enrichment-failure.pdf"
    _write_pdf(pdf_path, "Parsed-Only Title")

    response = api_world.client.post(
        "/ingest/upload",
        files={"file": ("enrichment-failure.pdf", pdf_path.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    with api_world.session_factory() as session:
        paper = session.get(Paper, response.json()["paper_id"])
        assert paper is not None
        assert paper.title == "Parsed-Only Title"
        assert paper.abstract == "Parsed-only abstract."
        assert paper.authors == ["Parsed Author"]
        assert paper.source == "upload"


def test_upload_stream_reports_pipeline_failure_as_an_error_event(api_world: ApiWorld) -> None:
    def _explode(_path: Path) -> ParsedPaper:
        raise HTTPException(status_code=409, detail="Paper already exists")

    api_world.state.parser = _explode
    pdf_path = api_world.tmp_path / "conflict.pdf"
    _write_pdf(pdf_path, "Conflicting Paper")

    stream = api_world.client.post(
        "/ingest/upload/stream",
        files={"file": ("conflict.pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert stream.status_code == 200
    events = _read_sse(stream.iter_lines())
    assert [name for name, _payload in events] == ["stage", "error"]
    assert events[-1][1]["detail"] == "Paper already exists"


def test_upload_stream_rejects_bad_pdf_before_streaming(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/ingest/upload/stream",
        files={"file": ("fake.pdf", b"not really a pdf body", "application/pdf")},
    )
    assert response.status_code == 422
    assert "PDF header" in response.json()["detail"]


def test_ingest_source_rejects_unsupported_source(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/ingest/source",
        json={"source": "not-a-real-source", "query": "x", "max_results": 1},
    )
    assert response.status_code == 422
    assert "Unsupported ingestion source" in response.json()["detail"]


def test_compose_source_query_rejects_inverted_date_range() -> None:
    request = SourceIngestRequest(
        source="arxiv",
        query="rag",
        date_from=date(2024, 6, 1),
        date_to=date(2024, 1, 1),
    )
    with pytest.raises(HTTPException) as excinfo:
        _compose_source_query(request)
    assert excinfo.value.status_code == 422
    assert "date_from must be on or before date_to" in excinfo.value.detail


def test_compose_source_query_rejects_category_outside_allowlist() -> None:
    request = SourceIngestRequest(source="arxiv", query="rag", categories=["cs.ZZ"])
    with pytest.raises(HTTPException) as excinfo:
        _compose_source_query(request)
    assert excinfo.value.status_code == 422
    assert "outside the reviewed allowlist" in excinfo.value.detail


def test_compose_source_query_folds_categories_and_date_range() -> None:
    category = next(iter(ARXIV_CATEGORY_ALLOWLIST))
    request = SourceIngestRequest(
        source="arxiv",
        query="graph rag",
        categories=[category],
        date_from=date(2024, 1, 1),
        date_to=date(2024, 12, 31),
    )
    query = _compose_source_query(request)
    assert f"cat:{category}" in query
    assert "submittedDate:[202401010000 TO 202412312359]" in query
    assert "(graph rag)" in query


def test_compose_source_query_non_arxiv_source_passes_query_through() -> None:
    request = SourceIngestRequest(source="crossref", query="anything at all")
    assert _compose_source_query(request) == "anything at all"


def test_ingest_expand_dry_run_reports_candidates_without_writing(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        session.add(
            Citation(
                citing_paper_id="p1",
                cited_paper_id=None,
                raw_reference="Some Cited Work. arXiv:2101.00001",
            )
        )
        session.commit()

    response = api_world.client.post("/ingest/expand", json={"dry_run": True})
    assert response.status_code == 200
    body = response.json()
    assert body["dry_run"] is True
    assert body["arxiv_candidate_count"] == 1
    with api_world.session_factory() as session:
        assert session.query(IngestionJob).count() == 0


def test_ingest_expand_reports_no_candidates(api_world: ApiWorld) -> None:
    response = api_world.client.post("/ingest/expand", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] is None
    assert body["arxiv_candidate_count"] == 0
    assert "no arXiv-identified candidates" in body["detail"]


def test_ingest_expand_requires_background_task_queue(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            Citation(
                citing_paper_id="p1",
                cited_paper_id=None,
                raw_reference="Some Cited Work. arXiv:2101.00002",
            )
        )
        session.commit()

    api_world.state.settings.task_queue = "rq"
    response = api_world.client.post("/ingest/expand", json={})
    assert response.status_code == 422
    assert "SCIQUERY_TASK_QUEUE=background" in response.json()["detail"]


def test_ingest_expand_enqueues_job_when_candidates_and_background_queue(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        session.add(
            Citation(
                citing_paper_id="p1",
                cited_paper_id=None,
                raw_reference="Some Cited Work. arXiv:2101.00003",
            )
        )
        session.commit()

    response = api_world.client.post("/ingest/expand", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["job_id"]
    assert body["arxiv_candidate_count"] == 1
    with api_world.session_factory() as session:
        job = session.get(IngestionJob, body["job_id"])
        assert job is not None
        assert job.source == EXPANSION_SOURCE


def test_run_expand_job_records_failure_on_exception(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(source=EXPANSION_SOURCE, status="pending", params={}, error_log=[])
        session.add(job)
        session.commit()
        job_id = job.job_id

    class _ExplodingAdapter(ExpansionAdapter):
        def search(self, query: str, max_results: int) -> list:  # noqa: ANN001
            raise RuntimeError("boom")

    adapter = _ExplodingAdapter([], api_world.state.adapter_for("arxiv"))
    _run_expand_job(api_world.state, adapter, job_id)

    with api_world.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.completed_at is not None
        assert job.error_log is not None
        assert "boom" in job.error_log[-1]


def test_run_expand_job_marks_failed_when_post_processing_raises(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure in the re-resolution/rebuild step (after ingestion itself
    succeeds) still fails the job -- distinct from an adapter-level failure,
    which the job runner already handles internally.
    """
    import sciquery.ingestion.expand as expand_module

    with api_world.session_factory() as session:
        job = IngestionJob(source=EXPANSION_SOURCE, status="pending", params={}, error_log=[])
        session.add(job)
        session.commit()
        job_id = job.job_id

    def _boom(_session_factory):  # noqa: ANN001
        raise RuntimeError("re-resolution unavailable")

    monkeypatch.setattr(expand_module, "reresolve_unresolved_citations", _boom)
    adapter = ExpansionAdapter([], api_world.state.adapter_for("arxiv"))

    _run_expand_job(api_world.state, adapter, job_id)

    with api_world.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.error_log is not None
        assert "re-resolution unavailable" in job.error_log[-1]


def test_run_expand_job_missing_job_id_is_a_noop(api_world: ApiWorld) -> None:
    adapter = ExpansionAdapter([], api_world.state.adapter_for("arxiv"))
    # Must not raise even though the job row does not exist.
    _run_expand_job(api_world.state, adapter, "does-not-exist")


def test_run_source_job_records_failure_on_exception(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(source="arxiv", status="pending", params={}, error_log=[])
        session.add(job)
        session.commit()
        job_id = job.job_id

    class _ExplodingAdapter(BaseSourceAdapter):
        source_name = "arxiv"

        def search(self, query: str, max_results: int) -> list[PaperMetadata]:
            raise RuntimeError("source unavailable")

        def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
            return None

    _run_source_job(api_world.state, _ExplodingAdapter(), job_id)

    with api_world.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.error_log is not None
        assert "source unavailable" in job.error_log[-1]


def test_run_source_job_marks_failed_when_post_processing_raises(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after per-paper ingestion succeeds (e.g. index rebuild) still
    fails the job -- this exercises `_run_source_job`'s own except clause,
    distinct from a per-paper adapter failure the job runner already handles.
    """
    import sciquery.ingestion.pipeline as pipeline_module

    with api_world.session_factory() as session:
        job = IngestionJob(source="arxiv", status="pending", params={}, error_log=[])
        session.add(job)
        session.commit()
        job_id = job.job_id

    class _OnePaperAdapter(BaseSourceAdapter):
        source_name = "arxiv"

        def search(self, query: str, max_results: int) -> list[PaperMetadata]:
            return [
                PaperMetadata(
                    title="Post-processing failure fixture",
                    abstract="Metadata ingestion succeeds before index rebuilding.",
                    source="arxiv",
                )
            ]

        def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
            return None

    def _boom(_state):  # noqa: ANN001
        raise RuntimeError("index rebuild unavailable")

    monkeypatch.setattr(pipeline_module, "rebuild_ingestion_indexes", _boom)

    _run_source_job(api_world.state, _OnePaperAdapter(), job_id)

    with api_world.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.error_log is not None
        assert "index rebuild unavailable" in job.error_log[-1]


def test_retry_job_404_for_unknown_job(api_world: ApiWorld) -> None:
    response = api_world.client.post("/jobs/does-not-exist/retry")
    assert response.status_code == 404


def test_retry_job_rejects_non_retryable_status(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(source="arxiv", status="completed", params={}, error_log=[])
        session.add(job)
        session.commit()
        job_id = job.job_id

    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 409
    assert response.json()["code"] == "JOB_NOT_RETRYABLE"


def test_retry_job_rejects_quarantined_job(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            retry_eligible=True,
            quarantined=True,
            params={},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 409


def test_retry_job_rejects_unsupported_source(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(
            source="not-a-real-source",
            status="failed",
            retry_eligible=True,
            params={},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 422
    assert "Unsupported ingestion source" in response.json()["detail"]


def test_retry_job_restores_status_when_enqueue_fails(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            retry_eligible=True,
            params={},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    api_world.state.settings.task_queue = "invalid"
    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 503

    with api_world.session_factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        # The failed enqueue restores the prior status rather than stranding
        # the job in "pending".
        assert job.status == "failed"


def test_retry_job_succeeds_and_reports_updated_status(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            retry_eligible=True,
            params={"query": "rag", "max_results": 1},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 200
    # The response reflects the CAS'd status at enqueue time; the background
    # task (run synchronously by TestClient after the response body is built)
    # completes the job just after, observable on a follow-up poll.
    assert response.json()["status"] == "pending"
    status = api_world.client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "completed"


def test_retry_job_409_when_status_changes_concurrently(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compare-and-swap status update loses if another retry beat it to
    the same job -- simulated by flipping the row's status between the initial
    read and the CAS, out from under the adapter resolution step.
    """
    with api_world.session_factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            retry_eligible=True,
            params={},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    real_adapter_for = api_world.state.adapter_for

    def _racing_adapter_for(source: str):  # noqa: ANN001
        with api_world.session_factory() as session:
            row = session.get(IngestionJob, job_id)
            assert row is not None
            row.status = "completed"
            session.commit()
        return real_adapter_for(source)

    monkeypatch.setattr(api_world.state, "adapter_for", _racing_adapter_for)

    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 409
    assert response.json()["code"] == "JOB_NOT_RETRYABLE"


def test_retry_job_404_when_job_deleted_before_final_read(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sciquery.api.routes.ingest as ingest_module

    with api_world.session_factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            retry_eligible=True,
            params={},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    def _delete_then_enqueue(state, adapter, source, job_id_, background_tasks):  # noqa: ANN001
        with state.session_factory() as session:
            session.delete(session.get(IngestionJob, job_id_))
            session.commit()

    monkeypatch.setattr(ingest_module, "_enqueue_source_job", _delete_then_enqueue)

    response = api_world.client.post(f"/jobs/{job_id}/retry")
    assert response.status_code == 404


def test_ingest_source_enqueues_via_rq_task_queue(api_world: ApiWorld) -> None:
    calls: list[tuple[object, ...]] = []

    class _FakeQueue:
        def enqueue(self, *args: object) -> None:
            calls.append(args)

    api_world.state.settings.task_queue = "rq"
    api_world.state._task_queue_client = _FakeQueue()

    response = api_world.client.post(
        "/ingest/source",
        json={"source": "arxiv", "query": "rag", "max_results": 1},
    )
    assert response.status_code == 200
    assert len(calls) == 1
    _fn, source, job_id = calls[0]
    assert source == "arxiv"
    assert job_id == response.json()["job_id"]


def test_delete_schedule_404_for_unknown_id(api_world: ApiWorld) -> None:
    response = api_world.client.delete("/ingest/schedules/does-not-exist")
    assert response.status_code == 404


def test_create_schedule_rejects_unsupported_source(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/ingest/schedules",
        json={"source": "not-a-real-source", "query": "x"},
    )
    assert response.status_code == 422


def test_get_job_404_for_unknown_id(api_world: ApiWorld) -> None:
    assert api_world.client.get("/jobs/does-not-exist").status_code == 404


def test_process_ingested_paper_reports_no_chunks_when_paper_produces_none(
    api_world: ApiWorld,
) -> None:
    empty = ParsedPaper(sections=[])
    result = process_ingested_paper(
        api_world.state,
        PaperMetadata(title="Empty Paper", source="upload"),
        parsed=empty,
    )
    assert result["chunks"] == 0
    # Indexing still runs (the corpus already has other papers' chunks), but the
    # newly-added paper contributed zero chunks of its own.
    indexing = result["indexing"]
    assert isinstance(indexing, dict)
    assert indexing["indexed"] is True


def test_index_uploaded_chunks_reports_no_chunks_on_empty_corpus(
    fresh_db: Settings,
) -> None:
    # A distinct on-disk DB per test (via the `fresh_db`/`settings` fixtures)
    # avoids colliding with the process-wide ``sciquery.db`` engine singleton
    # that a plain "sqlite:///:memory:" literal would share across tests.
    state = AppState(settings=fresh_db, embedder=_StubEmbedder(), general_embedder=_StubEmbedder())

    with state.session_factory() as session:
        Base.metadata.create_all(session.get_bind())

    result = process_ingested_paper(
        state,
        PaperMetadata(title="Blank Paper", source="upload"),
        parsed=ParsedPaper(sections=[]),
    )
    assert result["chunks"] == 0
    assert result["indexing"] == {"indexed": False, "reason": "no chunks"}


def test_index_uploaded_chunks_reports_reason_on_exception(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_args, **_kwargs):  # noqa: ANN001, ANN002, ANN003
        raise RuntimeError("embedding backend unavailable")

    monkeypatch.setattr(api_world.state.embedder, "embed_texts", _boom)
    pdf_path = api_world.tmp_path / "boom.pdf"
    _write_pdf(pdf_path, "Boom paper text.")
    api_world.state.parser = lambda _path: ParsedPaper(
        sections=[Section(name="Abstract", text="Boom paper text.")]
    )

    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            data={"title": "Boom Paper"},
            files={"file": ("boom.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["indexed"] is False
    assert "embedding backend unavailable" in payload["indexing"]["reason"]


def test_rebuild_general_baseline_index_handles_empty_corpus(fresh_db: Settings) -> None:
    fresh_db.enable_general_baseline_index = True
    state = AppState(settings=fresh_db, embedder=_StubEmbedder(), general_embedder=_StubEmbedder())
    with state.session_factory() as session:
        Base.metadata.create_all(session.get_bind())

    # Must not raise even though there are zero papers to embed.
    _rebuild_general_baseline_index(state)
    assert state.index_manager.namespaces["general_papers"].index.count == 0


def test_rebuild_namespace_empty_ids_clears_without_embedding(api_world: ApiWorld) -> None:
    vectors = _rebuild_namespace(api_world.state, "citation_contexts", [], [])
    assert vectors is None


def test_context_for_reference_falls_back_to_title_search_in_sentence(
    api_world: ApiWorld,
) -> None:
    contexts = {
        "3": [
            CitationContext(
                marker="3",
                sentence="This work builds on the Distinctive Neural Approach paper.",
                section_name="Introduction",
            )
        ]
    }
    # marker "7" has no direct entry in `contexts`, so the marker lookup misses
    # and the function must fall back to a title search across all contexts.
    reference = RawReference(
        raw_text="J. Doe, Distinctive Neural Approach, 2020.",
        title="Distinctive Neural Approach",
        marker="7",
    )
    context = _context_for_reference(contexts, reference)
    assert context is not None
    assert context.sentence is not None
    assert "Distinctive Neural Approach" in context.sentence


def test_context_for_reference_returns_none_when_no_title_or_marker_match() -> None:
    assert _context_for_reference({}, RawReference(raw_text="anonymous ref")) is None


def test_upload_metadata_uses_pdf_values_and_explicit_overrides() -> None:
    parsed = ParsedPaper(
        title="Embedded title",
        authors=["Embedded Author"],
        doi="10.1234/embedded",
        arxiv_id="2501.12345",
        sections=[Section(name="Abstract", text="Embedded abstract")],
    )

    inferred = _metadata_from_upload(
        parsed,
        filename="fallback.pdf",
        title="  ",
        abstract="  ",
        authors="  ",
        venue=None,
        year=None,
        doi="  ",
        arxiv_id="  ",
        source="upload",
    )
    overridden = _metadata_from_upload(
        parsed,
        filename="fallback.pdf",
        title="Provided title",
        abstract=None,
        authors="Provided One, Provided Two",
        venue=None,
        year=None,
        doi="10.1234/provided",
        arxiv_id="2502.54321",
        source="upload",
    )

    assert inferred.title == "Embedded title"
    assert inferred.authors == ["Embedded Author"]
    assert inferred.abstract == "Embedded abstract"
    assert inferred.doi == "10.1234/embedded"
    assert inferred.arxiv_id == "2501.12345"
    assert overridden.title == "Provided title"
    assert overridden.authors == ["Provided One", "Provided Two"]
    assert overridden.doi == "10.1234/provided"
    assert overridden.arxiv_id == "2502.54321"


def test_upload_rejects_info_title_matching_filename_but_keeps_xmp_title() -> None:
    section = Section(name="Body", text="Visible First-Line Title\nBody text")
    info_metadata = _metadata_from_upload(
        ParsedPaper(title="Camera Ready", title_source="info", sections=[section]),
        filename="Camera Ready.pdf",
        title=None,
        abstract=None,
        authors=None,
        venue=None,
        year=None,
        doi=None,
        arxiv_id=None,
        source="upload",
    )
    xmp_metadata = _metadata_from_upload(
        ParsedPaper(title="Camera Ready", title_source="xmp", sections=[section]),
        filename="Camera Ready.pdf",
        title=None,
        abstract=None,
        authors=None,
        venue=None,
        year=None,
        doi=None,
        arxiv_id=None,
        source="upload",
    )

    windows_fallback = _metadata_from_upload(
        ParsedPaper(sections=[]),
        filename=r"C:\fakepath\paper.pdf",
        title=None,
        abstract=None,
        authors=None,
        venue=None,
        year=None,
        doi=None,
        arxiv_id=None,
        source="upload",
    )

    assert info_metadata.title == "Visible First-Line Title"
    assert xmp_metadata.title == "Camera Ready"
    assert windows_fallback.title == "paper"


def test_inferred_title_skips_blank_and_overlong_first_lines() -> None:
    parsed = ParsedPaper(
        sections=[
            Section(name="Blank", text="   \n   \n  "),
            Section(name="TooLong", text="x" * 200),
            Section(name="Good", text="A Reasonable Title\nMore text"),
        ]
    )
    assert _inferred_title(parsed) == "A Reasonable Title"


def test_inferred_title_returns_none_when_no_section_qualifies() -> None:
    parsed = ParsedPaper(sections=[Section(name="TooLong", text="x" * 200)])
    assert _inferred_title(parsed) is None


def test_resolver_heuristic_rejects_low_title_similarity(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        cited_paper_id, confidence, method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", title="Completely Unrelated Subject Matter"),
        )
    assert cited_paper_id is None
    assert confidence is None
    assert method is None


def test_resolver_heuristic_rejects_year_outside_tolerance(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        cited_paper_id, _confidence, _method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", title="Citation Graphs", year=1990),
        )
    assert cited_paper_id is None


def test_resolver_heuristic_requires_author_overlap_unless_title_distinctive(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        # "On Citation Graphs" is similar enough to p2's "Citation Graphs" to
        # pass TITLE_MATCH_MIN (~0.91) but not DISTINCTIVE_TITLE_MIN (0.97), and
        # the reference names an unrelated author, so it must stay unresolved.
        cited_paper_id, _confidence, _method = _resolve_reference(
            session,
            "p1",
            RawReference(
                raw_text="ref",
                title="On Citation Graphs",
                authors=["Someone Else Entirely"],
            ),
        )
    assert cited_paper_id is None


def test_resolver_heuristic_resolves_on_title_and_author_match(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        cited_paper_id, confidence, method = _resolve_reference(
            session,
            "p1",
            RawReference(
                raw_text="ref",
                title="Citation Graphs",
                authors=["Grace"],
                year=2022,
            ),
        )
    assert cited_paper_id == "p2"
    assert method == "heuristic"
    assert confidence is not None


def test_paper_index_text_uses_pre_grouped_chunks() -> None:
    paper = Paper(paper_id="p1", title="Title", abstract="Abstract")
    chunks = [
        Chunk(paper_id="p1", section_name="Methods", text="method", chunk_index=0),
        Chunk(paper_id="p2", section_name="Results", text="other", chunk_index=0),
        Chunk(paper_id="p1", section_name="Results", text="result", chunk_index=1),
    ]

    grouped = group_chunks_by_paper(chunks)

    assert [chunk.text for chunk in grouped["p1"]] == ["method", "result"]
    assert (
        paper_index_text(paper, grouped["p1"]) == "Title\n\nTitle\n\nAbstract\n\nmethod\n\nresult"
    )


def test_keyword_indexes_share_one_chunk_snapshot(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_factory = api_world.state.session_factory
    opened = 0

    def counting_factory():
        nonlocal opened
        opened += 1
        return original_factory()

    monkeypatch.setattr(api_world.state, "_session_factory", counting_factory)

    _rebuild_keyword_indexes(api_world.state)

    assert opened == 1
    assert api_world.state.bm25 is not None
    assert api_world.state.tfidf is not None


def test_ingest_without_references_skips_resolver_corpus_scan(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_resolver(*_args: object) -> object:
        raise AssertionError("resolver corpus should not be built")

    monkeypatch.setattr(ingest_routes, "_build_resolver_corpus", unexpected_resolver)

    result = process_ingested_paper(
        api_world.state,
        PaperMetadata(title="No references", source="test"),
        parsed=ParsedPaper(sections=[Section(name="Body", text="No citations here.")]),
        refresh_indexes=False,
    )

    assert result["citations"] == 0


def test_build_resolver_corpus_excludes_citing_paper_itself(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        corpus = _build_resolver_corpus(session, "p1")
    assert all(candidate.paper_id != "p1" for candidate in corpus.candidates)


def test_resolver_does_not_use_untrusted_parser_identifier(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        untrusted = Paper(title="Untrusted Identifier", doi="10.5555/untrusted")
        session.add(untrusted)
        session.commit()
        untrusted_id = untrusted.paper_id

        cited_paper_id, confidence, method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", doi="10.5555/untrusted"),
        )

    assert cited_paper_id != untrusted_id
    assert confidence is None
    assert method is None


def test_resolver_heuristic_resolves_exact_arxiv_id(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        paper = session.get(Paper, "p4")
        assert paper is not None
        paper.arxiv_id = "2101.00099"
        paper.arxiv_id_key = "2101.00099"
        session.commit()

        cited_paper_id, confidence, method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", arxiv_id="2101.00099v2"),
        )
    assert cited_paper_id == "p4"
    assert method == "arxiv"
    assert confidence == pytest.approx(0.9)


def test_resolver_heuristic_falls_back_to_all_candidates_when_title_has_no_tokens(
    api_world: ApiWorld,
) -> None:
    # A title made entirely of stopwords yields no distinctive tokens, so the
    # heuristic prefilter must fall back to scanning every candidate rather
    # than returning zero matches.
    with api_world.session_factory() as session:
        cited_paper_id, _confidence, _method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", title="The Of And With"),
        )
    assert cited_paper_id is None


def test_resolver_heuristic_skips_candidates_with_no_title(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(Paper(paper_id="p-no-title", title=None, source="upload"))
        session.commit()

        # A stopword-only reference title has no distinctive tokens, so the
        # heuristic prefilter falls back to scanning every candidate --
        # including the untitled one, which must be skipped rather than crash.
        cited_paper_id, _confidence, _method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", title="The Of And With"),
        )
    assert cited_paper_id is None


def test_resolver_heuristic_rejects_low_similarity_despite_shared_token(
    api_world: ApiWorld,
) -> None:
    # Shares the "citation" token with p2's "Citation Graphs" (so it survives
    # the prefilter) but the overall title similarity is well under
    # TITLE_MATCH_MIN, so it must still be rejected.
    with api_world.session_factory() as session:
        cited_paper_id, _confidence, _method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", title="Citation Something Else Entirely Unrelated"),
        )
    assert cited_paper_id is None


def test_resolver_heuristic_ambiguous_tie_stays_unresolved(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add_all(
            [
                Paper(paper_id="near-a", title="Neural Retrieval Systems Alpha", source="upload"),
                Paper(paper_id="near-b", title="Neural Retrieval Systems Beta", source="upload"),
            ]
        )
        session.commit()

        cited_paper_id, confidence, method = _resolve_reference(
            session,
            "p1",
            RawReference(raw_text="ref", title="Neural Retrieval Systems"),
        )
    assert cited_paper_id is None
    assert confidence is None
    assert method is None


def test_add_paper_vectors_missing_paper_is_a_noop(api_world: ApiWorld) -> None:
    from sciquery.api.routes.ingest import _add_paper_vectors

    with api_world.session_factory() as session:
        # Must not raise even though the paper row does not exist.
        _add_paper_vectors(api_world.state, session, "does-not-exist")


def test_set_registry_entry_skips_when_vectors_absent(api_world: ApiWorld) -> None:
    from sciquery.api.routes.ingest import _set_registry_entry
    from sciquery.embedding import EmbeddingRegistry

    registry = EmbeddingRegistry(api_world.state.settings.index_dir)
    before = dict(registry.entries)
    _set_registry_entry(api_world.state, registry, "citation_contexts", None, 0)
    assert registry.entries == before


def test_rebuild_general_baseline_index_noop_when_disabled(api_world: ApiWorld) -> None:
    api_world.state.settings.enable_general_baseline_index = False
    # Must return immediately without touching the index manager or embedder.
    _rebuild_general_baseline_index(api_world.state)


def test_chunk_rows_metadata_only_paper_is_single_chunk(api_world: ApiWorld) -> None:
    parsed = ParsedPaper(sections=[Section(name="Metadata", text="Title. Abstract text.")])
    rows = _chunk_rows(parsed, "paper-x", api_world.state)
    assert len(rows) == 1
    assert rows[0].section_name == "Metadata"
