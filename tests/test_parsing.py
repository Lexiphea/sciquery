from __future__ import annotations

import json
import time
from pathlib import Path

import fitz
import httpx
import pytest
from tests.fixtures import reference_snippets

from sciquery.parsing.base import RawReference, Section
from sciquery.parsing.contexts import (
    _locate_marker,
    _section_name,
    classify_intent,
    extract_citation_contexts,
)
from sciquery.parsing.pipeline import parse_and_extract, record_parser_run
from sciquery.parsing.pymupdf_parser import (
    ParseTimeoutError,
    PyMuPdfParser,
    _arxiv_candidates,
    _clean_section_text,
    _detect_sections,
    _doi_candidates,
    _heading_name,
    _metadata_authors,
    _parse_xmp_metadata,
    _select_candidate,
)
from sciquery.parsing.references import (
    CitationMarker,
    _expand_numeric_marker,
    _extract_authors,
    _first_author_surname,
    _marker_number,
    detect_markers,
    extract_arxiv_id,
    extract_doi,
    extract_references,
    link_markers,
)
from sciquery.parsing.resolve import (
    ReferenceResolver,
    _crossref_year,
    _first,
    _surnames,
    _title_matches,
    author_overlap,
    normalize_authors,
    normalize_title,
    title_similarity,
)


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


def test_parser_extracts_embedded_metadata_and_document_identifiers(tmp_path: Path) -> None:
    path = tmp_path / "metadata.pdf"
    doc = fitz.open()
    doc.set_metadata(
        {
            "title": "Info title",
            "author": "Research and Development Lab",
            "subject": "A deterministic metadata test",
        }
    )
    doc.set_xml_metadata(
        """<x:xmpmeta xmlns:x="adobe:ns:meta/">
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
                 xmlns:dc="http://purl.org/dc/elements/1.1/">
          <rdf:Description>
            <dc:title><rdf:Alt>
              <rdf:li xml:lang="fr">Métadonnées Fiables</rdf:li>
              <rdf:li xml:lang="x-default">Reliable Paper Metadata</rdf:li>
            </rdf:Alt></dc:title>
            <dc:creator><rdf:Seq>
              <rdf:li>Ada Lovelace</rdf:li><rdf:li>Grace Hopper</rdf:li>
            </rdf:Seq></dc:creator>
            <dc:identifier>doi:10.1234/sciquery.2026</dc:identifier>
          </rdf:Description>
        </rdf:RDF>
        </x:xmpmeta>"""
    )
    first = doc.new_page()
    first.insert_text((72, 72), "DOI: 10.1234/sciquery.2026")
    second = doc.new_page()
    second.insert_text((72, 72), "Preprint arXiv:2501.12345v2")
    doc.save(path)
    doc.close()

    parsed = parse_and_extract(path)

    assert parsed.title == "Reliable Paper Metadata"
    assert parsed.authors == ["Ada Lovelace", "Grace Hopper"]
    assert parsed.doi == "10.1234/sciquery.2026"
    assert parsed.arxiv_id == "2501.12345"


def test_metadata_helpers_are_precision_first() -> None:
    unrelated_xmp = _parse_xmp_metadata(
        """<root xmlns:foo="https://example.com/">
        <foo:title>Wrong title</foo:title>
        <foo:relation>10.5555/wrong-doi</foo:relation>
        </root>"""
    )

    assert _doi_candidates("doi:10.5555/SICI(2026)") == {"10.5555/SICI(2026)"}
    assert _doi_candidates("https://doi.org/10.18653/v1/\n2020.acl-main.1") == {
        "10.18653/v1/2020.acl-main.1"
    }
    assert _doi_candidates("DOI: 10.1145/3292500.\n3330701") == {"10.1145/3292500.3330701"}
    assert _doi_candidates("DOI: 10.5555/truncated/") == set()
    assert _doi_candidates("DOI: 10.5555/truncated-") == set()
    assert _doi_candidates("DOI: 10.5555/complete.\n2024 results follow") == {"10.5555/complete"}
    assert _doi_candidates("DOI: 10.5555/report/\n2024 results follow") == set()
    assert _doi_candidates("DOI: 10.5555/report/\n2024-results follow") == set()
    assert _doi_candidates("DOI: 10.5555/draft-\nIntroduction starts here") == set()
    assert _doi_candidates("DOI: 10.5555/draft-\nIntroduction.pdf follows") == set()
    assert _doi_candidates("DOI: 10.5555/draft-\nIntroduction") == set()
    assert _doi_candidates("DOI: 10.5555/foo/\nIntroduction") == set()
    assert _doi_candidates("The method (10.5555/pre-\nprint\ndiscussion) works") == set()
    assert _doi_candidates("DOI: 10.5555/foo-\nv2") == {"10.5555/foo-v2"}
    assert _doi_candidates("DOI: 10.5555/alpha-\nbeta.1") == {"10.5555/alpha-beta.1"}
    assert _doi_candidates("DOI: 10.5555/foo/\nbar") == {"10.5555/foo/bar"}
    assert _parse_xmp_metadata("<broken").title is None
    assert unrelated_xmp.title is None
    assert unrelated_xmp.identifier_text == ""
    oversized_xmp = "<root>" + "x" * 1_000_001 + "</root>"
    entity_xmp = '<!DOCTYPE root [<!ENTITY title "Expanded">]><root>&title;</root>'
    assert _parse_xmp_metadata(oversized_xmp).title is None
    assert _parse_xmp_metadata(entity_xmp).title is None
    invalid_arxiv = "arXiv:0701.1234 arXiv:9912.99999 arXiv:2501.123456 doi:10.1000/hep-th/9901001"
    assert _arxiv_candidates(invalid_arxiv) == set()
    assert _arxiv_candidates("arXiv:0704.1234") == {"0704.1234"}
    assert _select_candidate({"10.1111/metadata"}, {"10.2222/page"}) == "10.1111/metadata"


def test_metadata_author_and_doi_candidate_caps() -> None:
    authors = _metadata_authors(";".join(f"Author {index}" for index in range(1000)))
    oversized_doi = "DOI: 10.5555/" + "a" * 300

    assert len(authors) == 50
    assert all(";" not in author for author in authors)
    assert _doi_candidates(oversized_doi) == set()


def test_parser_rejects_ambiguous_or_late_page_identifiers(tmp_path: Path) -> None:
    path = tmp_path / "ambiguous.pdf"
    doc = fitz.open()
    first = doc.new_page()
    first.insert_text((72, 72), "DOI 10.1234/first and DOI 10.1234/second")
    first.insert_text((72, 90), "A DOI fragment 10.1002/2103.00020 is not an arXiv ID")
    doc.new_page().insert_text((72, 72), "No identifiers here")
    doc.new_page().insert_text((72, 72), "arXiv:2501.12345")
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.doi is None
    assert parsed.arxiv_id is None


def test_parser_extracts_visible_title_and_authors_when_metadata_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "technical-report.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((160, 95), "KIMI K3: OPEN FRONTIER INTELLIGENCE", fontsize=17)
    page.insert_text((220, 135), "TECHNICAL REPORT OF KIMI K3", fontsize=10)
    page.insert_text((275, 170), "Kimi Team", fontsize=10, fontname="hebo")
    page.insert_text((270, 205), "ABSTRACT", fontsize=12)
    page.insert_text((100, 225), "This report introduces a frontier model.", fontsize=10)
    page.insert_text((72, 300), "1 Introduction", fontsize=14)
    page.insert_text((72, 320), "The model has a long context window.", fontsize=10)
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.title == "KIMI K3: OPEN FRONTIER INTELLIGENCE"
    assert parsed.title_source == "visible"
    assert parsed.authors == ["Kimi Team"]


def test_visible_title_extraction_joins_lines_and_preserves_casing(tmp_path: Path) -> None:
    path = tmp_path / "multiline-title.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((120, 80), "AI AND LLM-BASED NLP", fontsize=17)
    page.insert_text((120, 100), "FOR DNA ANALYSIS", fontsize=17)
    page.insert_text((275, 150), "AI Team", fontsize=10, fontname="hebo")
    page.insert_text((270, 190), "Abstract", fontsize=12)
    page.insert_text((100, 215), "This paper studies models.", fontsize=10)
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.title == "AI AND LLM-BASED NLP FOR DNA ANALYSIS"
    assert parsed.authors == ["AI Team"]


def test_visible_title_extraction_ignores_larger_masthead(tmp_path: Path) -> None:
    path = tmp_path / "ambiguous-title.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((100, 60), "PROCEEDINGS OF EXAMPLE SCIENCE", fontsize=18)
    page.insert_text((120, 105), "A Reliable Paper Title", fontsize=16)
    page.insert_text((235, 150), "Machine Learning Group", fontsize=10)
    page.insert_text((270, 190), "Abstract", fontsize=12)
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.title == "A Reliable Paper Title"
    assert parsed.authors == []


def test_parser_extracts_info_metadata_without_xmp(tmp_path: Path) -> None:
    path = tmp_path / "info-only.pdf"
    doc = fitz.open()
    doc.set_metadata({"title": "An Informative Paper", "author": "John Doe and Jane Smith"})
    doc.new_page().insert_text((72, 72), "Visible First-Line Title")
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.title == "An Informative Paper"
    assert parsed.authors == ["John Doe", "Jane Smith"]


@pytest.mark.parametrize(
    "junk_title",
    [
        "Microsoft Word - camera_ready_final.docx",
        "PowerPoint Presentation",
        "Microsoft PowerPoint - camera_ready.pptx",
        "Final Slides.ppt",
        "paper.dvi",
        "Untitled-3",
        "camera_ready_final",
    ],
)
def test_parser_rejects_junk_info_titles(tmp_path: Path, junk_title: str) -> None:
    path = tmp_path / "junk.pdf"
    doc = fitz.open()
    doc.set_metadata({"title": junk_title})
    doc.new_page().insert_text((72, 72), "Visible First-Line Title")
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.title is None


@pytest.mark.parametrize(
    "organization",
    [
        "Research Institute and Development Laboratory",
        "Data Science and Artificial Intelligence",
        "Advanced Computing and Intelligent Systems",
    ],
)
def test_info_author_preserves_organization_names(tmp_path: Path, organization: str) -> None:
    path = tmp_path / "organization.pdf"
    doc = fitz.open()
    doc.set_metadata({"author": organization})
    doc.new_page().insert_text((72, 72), "Document text")
    doc.save(path)
    doc.close()

    parsed = PyMuPdfParser().parse(path)

    assert parsed.authors == [organization]


def test_parser_timeout_disabled_runs_inline(sample_pdf: Path) -> None:
    parsed = PyMuPdfParser(timeout_seconds=0).parse(sample_pdf)
    assert parsed.parse_confidence is not None


def test_parser_raises_parse_timeout_on_slow_parse(monkeypatch, sample_pdf: Path) -> None:
    def slow_parse(self: PyMuPdfParser, pdf_path: Path):
        time.sleep(0.3)
        return None

    monkeypatch.setattr(PyMuPdfParser, "_parse", slow_parse)
    with pytest.raises(ParseTimeoutError):
        PyMuPdfParser(timeout_seconds=0.02).parse(sample_pdf)


def test_parser_propagates_worker_thread_exception(monkeypatch, sample_pdf: Path) -> None:
    def failing_parse(self: PyMuPdfParser, pdf_path: Path):
        raise ValueError("corrupt pdf")

    monkeypatch.setattr(PyMuPdfParser, "_parse", failing_parse)
    with pytest.raises(ValueError, match="corrupt pdf"):
        PyMuPdfParser(timeout_seconds=5).parse(sample_pdf)


def test_heading_name_numbered_non_common_heading() -> None:
    assert _heading_name("4 Ablation Study") == "Ablation Study"
    # Too many words to plausibly be a heading.
    assert (
        _heading_name("4.2 Very Long Heading With Nine Different Words Overflowing Words Here")
        is None
    )
    # A trailing period marks it as prose, not a heading.
    assert _heading_name("4. Trailing period.") is None


def test_appendix_headings_end_references_section() -> None:
    sections = _detect_sections(
        [
            [
                "References",
                "[1] Smith, J. 2020. A Real Paper. Journal.",
                "Appendix A: Proofs",
                "A Proof of Theorem 1",
                "1. First consider Eq. (2) with 3.14 as a coefficient.",
                "Case 3. The same argument appeared in 2024 dimensions.",
            ]
        ]
    )

    assert _heading_name("Appendix") == "Appendix"
    assert _heading_name("Appendix A: Proofs") == "Appendix A"
    assert _heading_name("A Proof of Theorem 1") == "Proof of Theorem 1"
    assert _heading_name("B. Additional Results") == "Additional Results"
    assert _heading_name("A.1 Extra Lemma") == "Extra Lemma"
    assert _heading_name("A short ordinary sentence.") is None
    assert sections[0].name == "References"
    assert sections[0].text == "[1] Smith, J. 2020. A Real Paper. Journal."


def test_clean_section_text_collapses_blank_line_paragraph_breaks() -> None:
    text = _clean_section_text(["First sentence.", "", "Second paragraph continues.", ""])
    assert text == "First sentence.\n\nSecond paragraph continues."


def test_reference_section_preserves_lines_and_ignores_reference_like_headings() -> None:
    sections = _detect_sections(
        [
            [
                "References",
                "J. Achiam et al. Gpt-4 technical report, 2023.",
                "2. bair-climate-initiative:",
                "scale-mae, https://example.test/scale-mae",
                "Appendix A: Proofs",
                "Proof body.",
            ]
        ]
    )

    assert sections[0].name == "References"
    assert sections[0].text == (
        "J. Achiam et al. Gpt-4 technical report, 2023.\n"
        "2. bair-climate-initiative:\n"
        "scale-mae, https://example.test/scale-mae"
    )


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
    assert numbered[0].extraction_confidence is not None
    assert numbered[0].extraction_confidence > 0.8
    assert len(author_year) == 2
    assert author_year[1].authors[0].startswith("Smith")


def test_reference_splitting_rejects_inconsistent_proof_numbering() -> None:
    proof = (
        "1. First consider Eq. (2) with coefficient 3.14. "
        "Case 3. The claim follows from the bound stated in 2024 dimensions. "
        "By 1. we may repeat the argument for Eq. (7)."
    )

    assert extract_references(proof) == []

    references = extract_references(
        "[1] Smith, J. 2020. First Paper. Journal. "
        "[2] Jones, K. 2021. Second Paper. Conference. "
        "[3] Adams, R. 2022. Third Paper. Proceedings."
    )
    assert [reference.marker for reference in references] == ["[1]", "[2]", "[3]"]


def test_reference_extraction_numeric_bracket_ignores_in_body_numbers() -> None:
    # A ``Vol. 51.`` / page ranges inside entry bodies must not split entries or
    # abort the numbered splitter (regression: real bibliographies were lost).
    refs = extract_references(reference_snippets.NUMERIC_BRACKET)
    assert [ref.marker for ref in refs] == ["[1]", "[2]", "[3]", "[4]"]
    assert refs[0].title == (
        "Embedding-based Query Expansion for Weighted Sequential Dependence Retrieval Model"
    )
    assert refs[2].title == "Relevance-based language models"
    assert refs[3].year == 1995


def test_reference_extraction_numeric_year_at_end_with_arxiv() -> None:
    refs = extract_references(reference_snippets.NUMERIC_BRACKET_YEAR_AT_END)
    assert [ref.marker for ref in refs] == ["[1]", "[2]", "[3]"]
    assert refs[0].title == "SCIP: solving constraint integer programs"
    assert refs[1].arxiv_id == "1908.02894"
    assert refs[2].year == 1979


def test_reference_extraction_bracket_author_year() -> None:
    refs = extract_references(reference_snippets.BRACKET_AUTHOR_YEAR)
    assert len(refs) == 3
    assert refs[0].year == 2015
    assert refs[0].title == (
        "Eigencentrality based on dissimilarity measures reveals central nodes in complex networks"
    )
    assert refs[1].title == "node2vec: Scalable feature learning for networks"
    # The bracket carries the first-author surname used to link/resolve.
    assert refs[2].marker == "[Kipf 2017]"


def test_reference_extraction_bracket_bare_year() -> None:
    refs = extract_references(reference_snippets.BRACKET_BARE_YEAR)
    assert [ref.year for ref in refs] == [2013, 1996, 2007]
    assert refs[0].title == "Synthetic population generation without a sample"
    assert refs[2].title == "An introduction to copulas"


def test_reference_extraction_hanging_author_year_first() -> None:
    refs = extract_references(reference_snippets.HANGING_AUTHOR_YEAR_FIRST)
    assert len(refs) == 3
    assert refs[0].title == "Towards a human-like open-domain chatbot"
    assert refs[0].arxiv_id == "2001.09977"
    assert refs[1].title == "The pushshift reddit dataset"
    assert refs[2].year == 2015


def test_reference_extraction_hanging_surname_initials_year_at_end() -> None:
    refs = extract_references(reference_snippets.HANGING_SURNAME_INITIALS)
    assert len(refs) == 3
    assert refs[0].title == (
        "Material recognition in the wild with the materials in context database"
    )
    assert [ref.arxiv_id for ref in refs] == ["1412.0623", "1406.2199", "1409.4842"]
    assert refs[0].authors[0].startswith("Bell")


def test_reference_extraction_hanging_initials_first_uses_line_boundaries() -> None:
    refs = extract_references(reference_snippets.HANGING_INITIALS_FIRST_LINES)
    assert len(refs) == 3
    assert refs[0].title == "Gpt-4 technical report"
    assert refs[1].title == (
        "On-policy distillation of language models: Learning from self-generated mistakes"
    )
    assert refs[2].arxiv_id == "2305.13245"


def test_reference_extraction_hanging_apa_year_after_authors() -> None:
    refs = extract_references(reference_snippets.HANGING_APA)
    assert [ref.title for ref in refs] == [
        "The TRAINS project: a case study in building a conversational planning agent",
        "Medical diagnosis and treatment is NP-complete",
    ]


def test_reference_extraction_springer_colon_author_block() -> None:
    refs = extract_references(reference_snippets.NUMERIC_COLON_SPRINGER)
    assert [ref.marker for ref in refs] == ["[1]", "[2]"]
    assert refs[0].title == "Gpt-4 technical report"
    assert refs[0].arxiv_id == "2303.08774"
    # A title's own colon is preserved, not mistaken for the author boundary.
    assert refs[1].title == "Hfm: A hybrid fusion method for underwater image enhancement"


def test_reference_extraction_elsevier_comma_delimited() -> None:
    refs = extract_references(reference_snippets.ELSEVIER_COMMA)
    assert len(refs) == 2
    assert refs[0].title == (
        "The dual-sparse topic model: mining focused topics and focused terms in short text"
    )
    assert refs[0].authors[0].startswith("T. Lin")
    assert refs[1].title == "Btm: Topic modeling over short texts"


def test_reference_extraction_comma_delimited_title_fallback() -> None:
    refs = extract_references(reference_snippets.COMMA_TITLE_FALLBACK)
    assert [ref.title for ref in refs] == [
        "Importance of ICD-10",
        "Maximizing the value of hospital administrative datasets",
        "A deep multimodal approach for cold-start music recommendation",
    ]


def test_reference_extraction_ieee_quoted_titles() -> None:
    refs = extract_references(reference_snippets.IEEE_QUOTED)
    assert len(refs) == 2
    assert refs[0].title == "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    assert refs[1].title == (
        "Efficient and Robust Approximate Nearest Neighbor Search Using "
        "Hierarchical Navigable Small World Graphs"
    )


def test_reference_extraction_appendix_proof_yields_nothing() -> None:
    assert extract_references(reference_snippets.APPENDIX_PROOF) == []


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
        ("", None),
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


def test_author_year_references_split_without_blank_line_separators() -> None:
    # Entries run together on consecutive lines rather than separated by a
    # blank line, forcing the regex-boundary fallback splitter.
    refs = extract_references(
        "Lewis, A. 2020. Deep Query Systems. Journal.\n"
        "Smith, J. 2019. Neural Retrieval. Conference.\n"
        "Adams, R. 2018. Citation Graphs. Graph Journal."
    )
    assert [ref.title for ref in refs] == [
        "Deep Query Systems",
        "Neural Retrieval",
        "Citation Graphs",
    ]
    assert [ref.year for ref in refs] == [2020, 2019, 2018]


def test_malformed_reference_entries_degrade_gracefully() -> None:
    # A numbered entry whose year appears immediately after the marker has
    # no author segment to parse.
    no_author = extract_references("[1] 2020. Some Title Without Authors. Journal.")[0]
    assert no_author.authors == []
    assert no_author.title == "Some Title Without Authors"

    # A numbered entry with nothing at all after the year.
    bare = extract_references("[1] Smith, J. 2020.")[0]
    assert bare.title is None
    assert bare.venue is None

    # "In Proceedings of ..." is recognized as a venue even without a
    # trailing DOI or page range.
    proceedings = extract_references(
        "[1] Author, A. 2019. Some Paper Title. In Proceedings of the Conference on Testing, "
        "pp. 1-10."
    )[0]
    assert proceedings.venue == "Proceedings of the Conference on Testing"

    # No recognizable venue segment: the leftover trailing text is used as-is.
    no_formal_venue = extract_references("[1] Smith, J. 2020. A Title Here. Something Extra")[0]
    assert no_formal_venue.title == "A Title Here"
    assert no_formal_venue.venue == "Something Extra"

    # Only a title, nothing left over at all once it's stripped out: venue
    # is genuinely absent rather than an empty string.
    title_only = extract_references("[1] Smith, J. 2020. A Title Here.")[0]
    assert title_only.title == "A Title Here"
    assert title_only.venue is None


def test_expand_numeric_marker_handles_reversed_and_mixed_ranges() -> None:
    assert _expand_numeric_marker("5-3") == [5, 4, 3]
    assert _expand_numeric_marker("1,3-5,9") == [1, 3, 4, 5, 9]


def test_marker_number_and_surname_helpers_on_empty_input() -> None:
    assert _marker_number(None) is None
    assert _marker_number("") is None
    assert _first_author_surname([]) == ""
    assert _first_author_surname(["Grace Hopper"]) == "Hopper"
    assert _extract_authors("") == []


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


def test_locate_marker_falls_back_when_recorded_span_is_stale() -> None:
    text = "Prior work established this. Later restated as [7] elsewhere."
    exact = text.index("[7]")

    # start/end don't match the text at that position, but the raw marker is
    # still findable elsewhere.
    stale = CitationMarker(marker="[7]", start=0, end=3, kind="numeric", raw_marker="[7]", number=7)
    assert _locate_marker(text, stale) == (exact, exact + 3)

    # raw_marker (e.g. a collapsed "[5-7]" range) isn't present verbatim, but
    # the short marker form is.
    renumbered = CitationMarker(
        marker="[7]", start=0, end=3, kind="numeric", raw_marker="[5-7]", number=7
    )
    assert _locate_marker(text, renumbered) == (exact, exact + 3)

    # Neither the raw nor the short marker form appears anywhere: falls back
    # to the originally recorded (possibly stale) span.
    missing = CitationMarker(
        marker="[99]", start=2, end=5, kind="numeric", raw_marker="[99]", number=99
    )
    assert _locate_marker(text, missing) == (2, 5)


def test_section_name_outside_any_span_is_none() -> None:
    assert _section_name([], 0, 5) is None
    assert _section_name([(0, 10, "Intro")], 20, 25) is None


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


def test_title_similarity_and_author_overlap_edge_cases() -> None:
    assert title_similarity(None, "Something") == 0.0
    assert title_similarity("Something", "") == 0.0
    assert title_similarity("Deep Query Systems", "Deep Query Systems") == 1.0

    assert author_overlap([], ["Ann Lee"]) == 0.0
    assert author_overlap(["Ann Lee"], None) == 0.0
    assert author_overlap(["Ann Lee"], []) == 0.0


def test_surnames_skips_blank_and_punctuation_only_entries() -> None:
    assert _surnames(["", "   ", ",", "Grace Hopper"]) == {"hopper"}


def test_normalize_title_and_authors_edge_cases() -> None:
    assert normalize_title(None) == ""
    assert normalize_title("") == ""
    assert normalize_authors(["  Ada Lovelace!!", "", "Bob"]) == ["ada lovelace", "bob"]


def test_title_matches_rejects_empty_normalized_titles() -> None:
    assert _title_matches(None, "Something") is False
    assert _title_matches("Something", "") is False


def test_first_and_crossref_year_helpers() -> None:
    assert _first(["A", "B"]) == "A"
    assert _first("A string") == "A string"
    assert _first(123) is None
    assert _first([]) is None

    assert _crossref_year({}) is None
    assert _crossref_year({"issued": {"date-parts": [[]]}}) is None
    assert _crossref_year({"issued": {"date-parts": [[2020]]}}) == 2020


def test_resolver_crossref_error_falls_back_to_openalex_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(500)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Deep Query Systems",
                        "doi": "https://doi.org/10.1234/deep.query",
                        "publication_year": 2020,
                    }
                ]
            },
        )

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(RawReference(raw_text="x", title="Deep Query Systems", year=2020))

    assert result["doi"] == "10.1234/deep.query"


def test_resolver_crossref_empty_items_falls_back_to_openalex_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": []}})
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Deep Query Systems",
                        "doi": "10.1234/deep.query",
                        "publication_year": 2020,
                    }
                ]
            },
        )

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(RawReference(raw_text="x", title="Deep Query Systems", year=2020))

    assert result["doi"] == "10.1234/deep.query"


def test_resolver_openalex_error_after_crossref_miss_returns_original() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": []}})
        return httpx.Response(500)

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(
        RawReference(raw_text="x", title="Original Title", year=2021, doi="10.0/orig")
    )

    assert result == {
        "doi": "10.0/orig",
        "title": "Original Title",
        "venue": None,
        "year": 2021,
        "resolution_confidence": 0.0,
    }


def test_resolver_crossref_error_and_openalex_empty_returns_original() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(500)
        return httpx.Response(200, json={"results": []})

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    result = resolver.resolve(RawReference(raw_text="x", title="Nothing Found", year=2015))

    assert result["resolution_confidence"] == 0.0
    assert result["title"] == "Nothing Found"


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


def test_parse_and_extract_with_resolver_updates_references(sample_pdf: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "title": ["Deep Query Systems"],
                            "DOI": "10.9999/resolved",
                            "container-title": ["Resolved Venue"],
                            "issued": {"date-parts": [[2020]]},
                        }
                    ]
                }
            },
        )

    resolver = ReferenceResolver(httpx.Client(transport=httpx.MockTransport(handler)))
    parsed = parse_and_extract(sample_pdf, resolver=resolver)

    resolved = next(ref for ref in parsed.references if ref.doi == "10.9999/resolved")
    assert resolved.venue == "Resolved Venue"
    assert resolved.resolution_confidence == 1.0


class _RaisingResolver(ReferenceResolver):
    def __init__(self) -> None:
        pass

    def resolve(self, ref: RawReference) -> dict[str, object]:
        raise ValueError("resolver blew up")


def test_parse_and_extract_resolver_failure_keeps_original_reference(sample_pdf: Path) -> None:
    parsed = parse_and_extract(sample_pdf, resolver=_RaisingResolver())

    assert len(parsed.references) == 3
    assert parsed.references[0].doi == "10.1234/deep.query"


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
    assert run.parser_revision == "pymupdf-2026-07-29.3"
    assert run.input_sha256 and len(run.input_sha256) == 64
    assert run.output_hash and len(run.output_hash) == 64
    assert run.duration_ms is not None and run.duration_ms >= 0
    assert isinstance(run.warnings, list)
    assert run.quality_flags is not None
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
    assert run.warnings is not None
    assert "no_structured_sections" in run.warnings


def test_record_parser_run_uses_already_parsed_paper(sample_pdf: Path) -> None:
    from sqlalchemy import select

    from sciquery.models import ParserRun

    parsed = parse_and_extract(sample_pdf)
    factory = _parser_run_session()
    with factory() as session:
        run = record_parser_run(session, sample_pdf, parsed, paper_id="paper-9")
        session.commit()
        stored = session.scalars(select(ParserRun)).one()

    assert run.paper_id == "paper-9"
    assert stored.parser_name == "pymupdf"
    assert stored.input_sha256 and len(stored.input_sha256) == 64


def test_record_parser_run_with_unreadable_pdf_path_yields_null_hash(
    sample_pdf: Path, tmp_path: Path
) -> None:
    parsed = parse_and_extract(sample_pdf)
    missing_path = tmp_path / "does-not-exist.pdf"
    factory = _parser_run_session()
    with factory() as session:
        run = record_parser_run(session, missing_path, parsed, paper_id=None)
        session.commit()

    assert run.input_sha256 is None
