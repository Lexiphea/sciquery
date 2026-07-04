from __future__ import annotations

import json
from pathlib import Path

import fitz
import httpx
import pytest

from sciquery.parsing.base import RawReference, Section
from sciquery.parsing.contexts import classify_intent, extract_citation_contexts
from sciquery.parsing.pipeline import parse_and_extract
from sciquery.parsing.pymupdf_parser import PyMuPdfParser
from sciquery.parsing.references import (
    detect_markers,
    extract_arxiv_id,
    extract_doi,
    extract_references,
    link_markers,
)
from sciquery.parsing.resolve import ReferenceResolver


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    pages = [
        [
            ("SciQuery Running Header", 20, 10),
            ("A Small Test Paper", 55, 16),
            ("Abstract", 95, 14),
            ("This paper studies academic retrieval with citations (Lewis et al., 2020).", 120, 11),
            ("1 Introduction", 165, 14),
            ("Prior work [1] established retrieval. We repair knowl-", 190, 11),
            ("edge line wrapping in extracted text.", 205, 11),
            ("Shared Footer", 760, 10),
            ("1", 780, 10),
        ],
        [
            ("SciQuery Running Header", 20, 10),
            ("2 Methods", 70, 14),
            ("We use the Deep Query method following Lewis et al. [1-3].", 95, 11),
            ("3 Results", 145, 14),
            ("The system outperforms a baseline compared with prior work [2].", 170, 11),
            ("However, contrary evidence remains (Smith and Jones, 2019).", 190, 11),
            ("Shared Footer", 760, 10),
            ("2", 780, 10),
        ],
        [
            ("SciQuery Running Header", 20, 10),
            ("References", 70, 14),
            (
                "[1] Lewis, A., and Clark, B. 2020. Deep Query Systems. Journal of Tests. "
                "10.1234/deep.query",
                95,
                10,
            ),
            ("[2] Smith, J., and Jones, K. 2019. Neural Retrieval. Test Conf.", 125, 10),
            ("[3] Adams, R. 2018. Citation Graphs. Graph Journal.", 155, 10),
            ("Shared Footer", 760, 10),
            ("3", 780, 10),
        ],
    ]
    for content in pages:
        page = doc.new_page(width=595, height=842)
        for text, y, size in content:
            page.insert_text((72, y), text, fontsize=size)
    doc.save(path)
    doc.close()
    return path


def test_pymupdf_parser_sections_cleaning_and_page_mapping(sample_pdf: Path) -> None:
    parsed = PyMuPdfParser().parse(sample_pdf)
    sections = {section.name: section for section in parsed.sections}

    assert {"Abstract", "Introduction", "Methods", "Results", "References"}.issubset(sections)
    assert sections["Introduction"].page_start == 1
    assert sections["Methods"].page_start == 2
    assert sections["Results"].page_end == 2
    assert sections["References"].page_start == 3

    all_text = "\n".join(section.text for section in parsed.sections)
    assert "SciQuery Running Header" not in all_text
    assert "Shared Footer" not in all_text
    assert "\n1\n" not in all_text
    assert "knowledge line wrapping" in all_text
    assert parsed.language == "en"
    assert parsed.parse_confidence is not None
    assert 0 <= parsed.parse_confidence <= 1
    assert len(parsed.references) == 3


def test_reference_splitting_numbered_and_author_year_styles() -> None:
    numbered = extract_references(
        """
        [1] Lewis, A., and Clark, B. 2020. Deep Query Systems. Journal. 10.1234/deep.query
        [2] Smith, J. 2019. Neural Retrieval. Conference.
        """
    )
    author_year = extract_references(
        """
        Lewis, A., and Clark, B. 2020. Deep Query Systems. Journal.

        Smith, J. 2019. Neural Retrieval. Conference.
        """
    )

    assert [ref.marker for ref in numbered] == ["[1]", "[2]"]
    assert numbered[0].year == 2020
    assert numbered[0].doi == "10.1234/deep.query"
    assert numbered[0].title == "Deep Query Systems"
    assert numbered[0].venue == "Journal"
    assert numbered[0].extraction_confidence > 0.8
    assert len(author_year) == 2
    assert author_year[1].authors[0].startswith("Smith")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Learning transferable models. arXiv:2103.00020", "2103.00020"),
        ("Preprint arXiv:2103.00020v2, 2021.", "2103.00020"),
        ("arXiv: 2103.00020", "2103.00020"),
        ("See https://arxiv.org/abs/1706.03762 for details.", "1706.03762"),
        ("http://arxiv.org/pdf/1706.03762v5.pdf", "1706.03762"),
        ("Knot Floer homology, math.GT/0309136.", "math.GT/0309136"),
        ("Parsing, cs.CL/9901001v1.", "cs.CL/9901001"),
        ("A theory paper hep-th/9901001.", "hep-th/9901001"),
        ("arxiv.org/abs/math.GT/0309136", "math.GT/0309136"),
        # Bare NNNN.NNNNN with plausible YYMM and arXiv context is still extracted.
        ("arXiv preprint 2103.00020, 2021.", "2103.00020"),
        ("Learning, 2103.00020.", "2103.00020"),
        # DOI fragments must not be mistaken for bare arXiv IDs.
        ("Journal. 10.1002/2014.56789.", None),
        ("Cited in 10.1234/2103.00020 today.", None),
        # Implausible YYMM (month 14, pre-2007 year) is rejected.
        ("Ref 2014.56789 here.", None),
        ("No identifier here, just prose.", None),
    ],
)
def test_extract_arxiv_id_forms(text: str, expected: str | None) -> None:
    assert extract_arxiv_id(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Journal of Tests. 10.1234/deep.query", "10.1234/deep.query"),
        ("Available at https://doi.org/10.5555/neural-2020.", "10.5555/neural-2020"),
        ("doi:10.1000/xyz123", "10.1000/xyz123"),
        ("[cited in 10.1234/foo].", "10.1234/foo"),
        ("No doi in this line", None),
    ],
)
def test_extract_doi_forms(text: str, expected: str | None) -> None:
    assert extract_doi(text) == expected


def test_extract_references_populates_identifiers() -> None:
    refs = extract_references(
        """
        [1] Vaswani, A., et al. 2017. Attention Is All You Need. arXiv:1706.03762.
        [2] Perelman, G. 2003. Ricci flow. math.GT/0309136.
        [3] Lewis, A., and Clark, B. 2020. Deep Query. Journal. 10.1234/deep.query
        """
    )

    assert [ref.arxiv_id for ref in refs] == ["1706.03762", "math.GT/0309136", None]
    assert refs[2].doi == "10.1234/deep.query"


def test_marker_detection_ranges_and_linking() -> None:
    body = (
        "Prior systems [1-3] and rerankers [5, 7] matter. "
        "Lewis is central (Lewis et al., 2020), as are Smith and Jones (Smith and Jones, 2019)."
    )
    markers = detect_markers(body)
    numbers = [marker.number for marker in markers if marker.kind == "numeric"]
    refs = extract_references(
        """
        [1] Lewis, A. 2020. Deep Query Systems. Journal.
        [2] Adams, R. 2018. Citation Graphs. Journal.
        [3] Brown, T. 2017. Indexes. Journal.
        [5] Stone, P. 2021. Reranking. Conference.
        [7] Smith, J., and Jones, K. 2019. Neural Retrieval. Conference.
        """
    )
    linked = link_markers(markers, refs)

    assert numbers == [1, 2, 3, 5, 7]
    assert all(marker.reference_index is not None for marker in linked if marker.kind == "numeric")
    author_links = [marker for marker in linked if marker.kind == "author_year"]
    assert [marker.reference_index for marker in author_links] == [0, 4]


def test_context_extraction_section_paragraph_and_intent() -> None:
    sections = [
        Section(
            name="Introduction",
            text=(
                "Background sentence [1] establishes the field.\n\n"
                "We use the published method following Lewis [2]."
            ),
        ),
        Section(
            name="Results",
            text="Our system outperforms the baseline compared with Smith [3].",
        ),
    ]
    body = "\n\n".join(section.text for section in sections)
    contexts = extract_citation_contexts(sections, detect_markers(body))

    assert contexts[0].section_name == "Introduction"
    assert contexts[0].sentence == "Background sentence [1] establishes the field."
    assert contexts[0].paragraph == "Background sentence [1] establishes the field."
    assert contexts[1].intent == "method"
    assert contexts[2].section_name == "Results"
    assert contexts[2].intent == "comparison"


@pytest.mark.parametrize(
    ("sentence", "intent"),
    [
        ("We use the following encoder.", "method"),
        ("It outperforms the baseline compared with BM25.", "comparison"),
        ("However, contrary results were reported.", "contradiction"),
        ("This extends and builds on prior work.", "extension"),
        ("A key limitation is that it cannot parse tables.", "limitation"),
        ("Prior work introduced this task.", "background"),
    ],
)
def test_intent_classification_rules(sentence: str, intent: str) -> None:
    assert classify_intent(sentence) == intent


def test_resolver_accepts_crossref_high_similarity() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.crossref.org"
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "title": ["Deep Query Systems"],
                            "DOI": "10.1234/deep.query",
                            "container-title": ["Journal of Tests"],
                            "issued": {"date-parts": [[2020]]},
                        }
                    ]
                }
            },
        )

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(RawReference(raw_text="x", title="Deep Query Systems", year=2020))

    assert result["doi"] == "10.1234/deep.query"
    assert result["venue"] == "Journal of Tests"
    assert result["resolution_confidence"] == 1.0


def test_resolver_rejects_low_similarity_and_falls_back_to_openalex() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host or "")
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": [{"title": ["Other Paper"]}]}})
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Neural Retrieval Methods",
                        "doi": "https://doi.org/10.5555/neural",
                        "publication_year": 2019,
                    }
                ]
            },
        )

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(
        RawReference(raw_text="x", title="Neural Retrieval Methods", year=2019)
    )

    assert calls == ["api.crossref.org", "api.openalex.org"]
    assert result["doi"] == "10.5555/neural"
    assert result["year"] == 2019


def test_resolver_returns_original_on_low_similarity() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = {"message": {"items": [{"title": ["Unrelated Result"]}]}}
        if request.url.host == "api.openalex.org":
            payload = {"results": [{"title": "Still Unrelated"}]}
        return httpx.Response(200, content=json.dumps(payload).encode())

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(
        RawReference(raw_text="x", title="Deep Query Systems", year=2020, doi="10.0/original")
    )

    assert result["title"] == "Deep Query Systems"
    assert result["doi"] == "10.0/original"
    assert result["resolution_confidence"] == 0.0


def test_parse_and_extract_pipeline(sample_pdf: Path) -> None:
    parsed = parse_and_extract(sample_pdf)

    assert len(parsed.references) == 3
    assert parsed.citation_contexts
    assert any(context.section_name == "Methods" for context in parsed.citation_contexts)
    assert any(context.intent == "comparison" for context in parsed.citation_contexts)


def _parser_run_session():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from sciquery.models import Base

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_parse_and_extract_records_parser_run(sample_pdf: Path) -> None:
    from sqlalchemy import select

    from sciquery.models import ParserRun

    factory = _parser_run_session()
    with factory() as session:
        parse_and_extract(sample_pdf, session=session, paper_id="paper-1")
        session.commit()
        runs = session.scalars(select(ParserRun)).all()

    assert len(runs) == 1
    run = runs[0]
    assert run.paper_id == "paper-1"
    assert run.parser_name == "pymupdf"
    assert run.fallback is False
    assert run.parser_revision == "pymupdf-2026-07-15"
    assert run.input_sha256 and len(run.input_sha256) == 64
    assert run.output_hash and len(run.output_hash) == 64
    assert run.duration_ms is not None and run.duration_ms >= 0
    assert isinstance(run.warnings, list)
    assert run.quality_flags["reference_count"] == 3


def test_parse_and_extract_marks_fallback_distinctly(tmp_path: Path) -> None:
    from sqlalchemy import select

    from sciquery.models import ParserRun

    # A single line of prose with no headings yields no structured sections, so
    # only the degraded fallback body path produces output.
    path = tmp_path / "unstructured.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Just a stray sentence with no headings at all.", fontsize=11)
    doc.save(path)
    doc.close()

    factory = _parser_run_session()
    with factory() as session:
        parse_and_extract(path, session=session)
        session.commit()
        run = session.scalars(select(ParserRun)).one()

    assert run.fallback is True
    assert run.parser_name == "pymupdf-fallback"
    assert "no_structured_sections" in run.warnings
