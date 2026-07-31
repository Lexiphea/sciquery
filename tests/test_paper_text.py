from __future__ import annotations

from sciquery.embedding.chunker import chunk_sections
from sciquery.models import Chunk
from sciquery.parsing.base import Section
from sciquery.synthesis.paper_text import (
    build_section_runs,
    find_section_run,
    render_outline,
    render_runs,
)


def _chunk(index: int, section: str, text: str, pages: tuple[int, int] | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"c{index}",
        paper_id="p1",
        section_name=section,
        chunk_index=index,
        page_start=pages[0] if pages else None,
        page_end=pages[1] if pages else None,
        text=text,
    )


def test_overlapping_chunks_are_joined_without_repeating_the_shared_tail() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Methods", "we train a dense retriever on"),
            _chunk(1, "Methods", "a dense retriever on eight million passages"),
        ]
    )

    assert [run.text for run in runs] == ["we train a dense retriever on eight million passages"]


def test_chunks_without_overlap_are_joined_verbatim() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Methods", "first half of the section"),
            _chunk(1, "Methods", "second half of the section"),
        ]
    )

    assert runs[0].text == "first half of the section second half of the section"


def test_a_chunk_wholly_contained_in_its_predecessor_adds_nothing() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Methods", "alpha beta gamma delta"),
            _chunk(1, "Methods", "beta gamma delta"),
        ]
    )

    assert runs[0].text == "alpha beta gamma delta"


def test_real_chunker_output_round_trips_to_the_original_section_text() -> None:
    words = " ".join(f"word{index}" for index in range(1200))
    section = Section(name="Methods", text=words, page_start=2, page_end=5)
    chunks = [
        _chunk(item["chunk_index"], item["section_name"], item["text"])
        for item in chunk_sections([section], "p1", chunk_size_tokens=450, overlap_tokens=50)
    ]

    runs = build_section_runs(chunks)

    assert len(chunks) > 2
    assert [run.text for run in runs] == [words]


def test_a_section_name_that_recurs_later_becomes_two_runs() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Results", "first results"),
            _chunk(1, "Appendix", "extra material"),
            _chunk(2, "Results", "second results"),
        ]
    )

    assert [(run.index, run.name, run.text) for run in runs] == [
        (0, "Results", "first results"),
        (1, "Appendix", "extra material"),
        (2, "Results", "second results"),
    ]


def test_references_runs_are_flagged_and_others_are_not() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Introduction", "intro"),
            _chunk(1, "References", "a citation list"),
            _chunk(2, "Bibliography and notes", "another list"),
            _chunk(3, "Referenced architectures", "not a reference list"),
        ]
    )

    assert [run.is_references for run in runs] == [False, True, True, False]


def test_outline_reports_each_runs_pages_and_length() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Introduction", "intro text", pages=(1, 2)),
            _chunk(1, "Methods", "method text", pages=(3, 3)),
            _chunk(2, "Notes", "unpaged"),
        ]
    )

    assert [run.char_count for run in runs] == [10, 11, 7]
    assert render_outline(runs) == (
        "[0] Introduction — pp. 1–2 — ~10 chars\n"
        "[1] Methods — p. 3 — ~11 chars\n"
        "[2] Notes — ~7 chars"
    )


def test_rendered_runs_carry_an_indexed_section_header_each() -> None:
    """The header has to name the index ``read_section`` is documented to take."""
    runs = build_section_runs(
        [
            _chunk(0, "Introduction", "intro text", pages=(1, 2)),
            _chunk(1, "Bibliography", "a citation list", pages=(3, 4)),
        ]
    )

    assert render_runs(runs) == (
        "## Section 0: Introduction (pp. 1–2)\nintro text\n\n"
        "## Section 1: Bibliography (pp. 3–4)\na citation list"
    )
    # The omission keeps the run's real name, not a generic "References".
    assert render_runs(runs, omit_references=True) == (
        "## Section 0: Introduction (pp. 1–2)\nintro text\n\n"
        "## Section 1: Bibliography (pp. 3–4)\n"
        "Omitted here — call read_section with section_index 1 to read it."
    )


def test_a_non_default_chunk_overlap_is_still_stripped_whole() -> None:
    """The cap is the chunk itself, not ``chunk_overlap_tokens`` as it stands today.

    A corpus ingested under a wider overlap than the current setting must still
    reconstruct, so the search is not bounded by config that may since have moved.
    """
    words = " ".join(f"word{index}" for index in range(2000))
    section = Section(name="Methods", text=words, page_start=1, page_end=3)
    chunks = [
        _chunk(item["chunk_index"], item["section_name"], item["text"])
        for item in chunk_sections([section], "p1", chunk_size_tokens=400, overlap_tokens=120)
    ]

    runs = build_section_runs(chunks)

    assert len(chunks) > 4
    assert [run.text for run in runs] == [words]


def test_adjacent_sections_sharing_a_name_span_both_page_ranges() -> None:
    runs = build_section_runs(
        [
            _chunk(0, "Results", "early results", pages=(3, 4)),
            _chunk(1, "Results", "late results", pages=(5, 8)),
        ]
    )

    assert [(run.page_start, run.page_end) for run in runs] == [(3, 8)]
    assert runs[0].header == "## Section 0: Results (pp. 3–8)"


def test_source_markers_in_the_paper_are_defused_so_they_cannot_pose_as_citations() -> None:
    """A paper's own "[S2]" would render as a chip pointing at somebody else's passage."""
    runs = build_section_runs([_chunk(0, "Methods", "As shown in [S2] and [S10], see [Smith].")])

    assert runs[0].text == "As shown in (S2) and (S10), see [Smith]."
    assert "[S2]" not in render_runs(runs)


def test_a_run_is_found_by_index_or_by_name_and_missing_ones_return_none() -> None:
    runs = build_section_runs(
        [_chunk(0, "Introduction", "intro"), _chunk(1, "Related Work", "related")]
    )

    assert find_section_run(runs, index=1) is not None
    assert find_section_run(runs, index=1).name == "Related Work"  # type: ignore[union-attr]
    assert find_section_run(runs, name="related work") is runs[1]
    assert find_section_run(runs, name="related") is runs[1]
    assert find_section_run(runs, index=7) is None
    assert find_section_run(runs, name="Discussion") is None
    assert find_section_run(runs) is None


def test_a_paper_with_no_chunks_has_no_runs() -> None:
    assert build_section_runs([]) == []
