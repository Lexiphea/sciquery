from __future__ import annotations

from pathlib import Path

from sciquery.ingestion.local_pdf import LocalPdfAdapter


def test_search_defaults_to_all_pdfs_sorted_and_capped(tmp_path: Path) -> None:
    (tmp_path / "b_paper.pdf").write_bytes(b"%PDF-1.4 b")
    (tmp_path / "a_paper.pdf").write_bytes(b"%PDF-1.4 a")
    (tmp_path / "c_paper.pdf").write_bytes(b"%PDF-1.4 c")
    (tmp_path / "notes.txt").write_text("not a pdf")

    papers = LocalPdfAdapter(tmp_path).search("", 2)

    assert [p.title for p in papers] == ["a paper", "b paper"]


def test_search_ignores_directories_matching_the_glob(tmp_path: Path) -> None:
    (tmp_path / "real.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "fake.pdf").mkdir()

    papers = LocalPdfAdapter(tmp_path).search("", 10)

    assert [p.external_ids["local_path"] for p in papers] == [str(tmp_path / "real.pdf")]


def test_search_query_ending_in_pdf_is_used_literally(tmp_path: Path) -> None:
    (tmp_path / "exact.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "other.pdf").write_bytes(b"%PDF-1.4")

    papers = LocalPdfAdapter(tmp_path).search("exact.pdf", 10)

    source_urls = [paper.source_url for paper in papers]
    assert all(source_url is not None for source_url in source_urls)
    assert [Path(source_url).name for source_url in source_urls if source_url is not None] == [
        "exact.pdf"
    ]


def test_search_query_with_wildcard_chars_used_as_is(tmp_path: Path) -> None:
    (tmp_path / "paper1.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "paper2.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "other.pdf").write_bytes(b"%PDF-1.4")

    papers = LocalPdfAdapter(tmp_path).search("paper?.pdf", 10)

    source_urls = [paper.source_url for paper in papers]
    assert all(source_url is not None for source_url in source_urls)
    names = sorted(Path(source_url).name for source_url in source_urls if source_url is not None)
    assert names == ["paper1.pdf", "paper2.pdf"]


def test_search_plain_word_query_is_wrapped_into_a_glob(tmp_path: Path) -> None:
    (tmp_path / "rag_survey.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "other.pdf").write_bytes(b"%PDF-1.4")

    papers = LocalPdfAdapter(tmp_path).search("survey", 10)

    source_urls = [paper.source_url for paper in papers]
    assert all(source_url is not None for source_url in source_urls)
    assert [Path(source_url).name for source_url in source_urls if source_url is not None] == [
        "rag_survey.pdf"
    ]


def test_metadata_title_normalizes_underscores_hyphens_and_whitespace(tmp_path: Path) -> None:
    path = tmp_path / "attention_is--all_you  need.pdf"
    path.write_bytes(b"%PDF-1.4")

    paper = LocalPdfAdapter(tmp_path).search("", 10)[0]

    assert paper.title == "attention is all you need"
    assert paper.source == "local_pdf"
    assert paper.source_url == str(path)
    assert paper.pdf_url == str(path)
    assert paper.external_ids == {"local_path": str(path)}


def test_fetch_pdf_returns_none_without_local_path_external_id() -> None:
    from sciquery.schemas import PaperMetadata

    adapter = LocalPdfAdapter("/nonexistent")
    meta = PaperMetadata(title="No Path", source="local_pdf")

    assert adapter.fetch_pdf(meta, Path("/tmp/dest")) is None


def test_fetch_pdf_returns_none_when_source_file_missing(tmp_path: Path) -> None:
    from sciquery.schemas import PaperMetadata

    adapter = LocalPdfAdapter(tmp_path)
    meta = PaperMetadata(
        title="Missing",
        source="local_pdf",
        external_ids={"local_path": str(tmp_path / "missing.pdf")},
    )

    assert adapter.fetch_pdf(meta, tmp_path / "dest") is None


def test_fetch_pdf_copies_into_dest_dir_creating_it(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_path = source_dir / "paper.pdf"
    source_path.write_bytes(b"%PDF-1.4 content")
    dest_dir = tmp_path / "dest" / "nested"

    adapter = LocalPdfAdapter(source_dir)
    meta = adapter._metadata(source_path)

    result = adapter.fetch_pdf(meta, dest_dir)

    assert result == dest_dir / "paper.pdf"
    assert result is not None
    assert result.read_bytes() == b"%PDF-1.4 content"
    # The original file is untouched (copied, not moved).
    assert source_path.read_bytes() == b"%PDF-1.4 content"


def test_fetch_pdf_is_a_noop_when_source_and_dest_resolve_to_the_same_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4 content")

    adapter = LocalPdfAdapter(tmp_path)
    meta = adapter._metadata(path)

    result = adapter.fetch_pdf(meta, tmp_path)

    assert result == path
    assert path.read_bytes() == b"%PDF-1.4 content"
