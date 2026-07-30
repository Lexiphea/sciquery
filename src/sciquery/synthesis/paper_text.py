"""Rebuild a paper's reading-order text from its stored chunks.

The parser's ``ParsedPaper`` is not persisted, so the chunk table is the only
record of the full text. Chunks carry a paper-global ``chunk_index``, which
replays the parser's section order exactly, and neighbouring chunks of one
section share a tail of repeated words -- so a naive concatenation would say
everything twice at each boundary. Section names also recur non-contiguously (an
"Introduction" can reappear after an appendix), so a run ends where the section
name changes, never by grouping every chunk that shares a name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from sciquery.models import Chunk

_REFERENCES_RE = re.compile(r"^\s*(references|bibliography)\b", re.IGNORECASE)
# The paper's own text can contain "[S3]" (supplementary numbering is common),
# which would collide with the [S#] markers the source registry mints and leave
# a dead chip in the answer. The rewrite is the same length, so counts hold.
_SOURCE_MARKER_RE = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True)
class SectionRun:
    """One contiguous stretch of chunks sharing a section name."""

    index: int
    name: str
    page_start: int | None
    page_end: int | None
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def is_references(self) -> bool:
        return _REFERENCES_RE.match(self.name) is not None

    @property
    def header(self) -> str:
        pages = _page_label(self.page_start, self.page_end)
        title = f"## Section {self.index}: {self.name}"
        return title if pages is None else f"{title} ({pages})"


def build_section_runs(chunks: Iterable[Chunk]) -> list[SectionRun]:
    """Group ordered chunks into contiguous, overlap-stripped section runs."""
    runs: list[SectionRun] = []
    words: list[str] = []
    pages: list[int] = []
    name: str | None = None
    started = False

    def flush() -> None:
        if started and words:
            runs.append(
                SectionRun(
                    index=len(runs),
                    name=name or "Untitled section",
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    text=_SOURCE_MARKER_RE.sub(r"(S\1)", " ".join(words)),
                )
            )

    for chunk in chunks:
        if not started or chunk.section_name != name:
            flush()
            words, pages = [], []
            name = chunk.section_name
            started = True
        words.extend(_strip_overlap(words, chunk.text.split()))
        pages.extend(page for page in (chunk.page_start, chunk.page_end) if page is not None)
    flush()
    return runs


def load_section_runs(session_factory: Any, paper_id: str) -> list[SectionRun]:
    with session_factory() as session:
        chunks = session.scalars(
            select(Chunk)
            .where(Chunk.paper_id == paper_id)
            .order_by(Chunk.chunk_index, Chunk.chunk_id)
        ).all()
    return build_section_runs(chunks)


def find_section_run(
    runs: Sequence[SectionRun],
    *,
    index: int | None = None,
    name: str | None = None,
) -> SectionRun | None:
    if index is not None:
        return runs[index] if 0 <= index < len(runs) else None
    if not name:
        return None
    wanted = " ".join(name.split()).casefold()
    exact = [run for run in runs if run.name.casefold() == wanted]
    partial = [run for run in runs if wanted in run.name.casefold()]
    return (exact or partial or [None])[0]


def render_runs(runs: Iterable[SectionRun], *, omit_references: bool = False) -> str:
    """The runs in reading order, each under its own header.

    ``omit_references`` leaves the reference list's header in place with a
    pointer to ``read_section``: a bibliography is long, rarely what was asked,
    and naming it where it sits keeps the document's shape honest.
    """
    return "\n\n".join(
        f"{run.header}\n"
        + (
            f"Omitted here — call read_section with section_index {run.index} to read it."
            if omit_references and run.is_references
            else run.text
        )
        for run in runs
    )


def render_outline(runs: Iterable[SectionRun]) -> str:
    return "\n".join(
        f"[{run.index}] {run.name}"
        + (f" — {pages}" if (pages := _page_label(run.page_start, run.page_end)) else "")
        + f" — ~{run.char_count:,} chars"
        for run in runs
    )


def _strip_overlap(previous: Sequence[str], following: list[str]) -> list[str]:
    """Drop the leading words of ``following`` that repeat ``previous``' tail.

    Unbounded rather than capped at ``chunk_overlap_tokens``: that setting can
    change between ingestion and reading, and longest-match-first cannot
    over-strip -- whatever it removes stood verbatim in the preceding text.
    """
    for size in range(min(len(previous), len(following)), 0, -1):
        if list(previous[-size:]) == following[:size]:
            return following[size:]
    return following


def _page_label(page_start: int | None, page_end: int | None) -> str | None:
    if page_start is None:
        return None
    if page_end is None or page_end == page_start:
        return f"p. {page_start}"
    return f"pp. {page_start}–{page_end}"
