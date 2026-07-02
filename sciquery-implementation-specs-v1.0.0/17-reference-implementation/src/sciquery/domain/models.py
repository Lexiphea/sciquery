from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Mapping
from uuid import UUID, uuid5

DEMO_NAMESPACE = UUID("67e6f621-c6ab-4ef6-a4d3-e581301b31f2")


@dataclass(frozen=True, slots=True)
class Paper:
    paper_id: UUID
    paper_version_id: UUID
    arxiv_id: str
    title: str
    authors: tuple[str, ...]
    abstract: str
    categories: tuple[str, ...]
    submitted_at: datetime | None
    abstract_url: str
    pdf_url: str

    @classmethod
    def demo(
        cls, arxiv_id: str, title: str, authors: tuple[str, ...], abstract: str, categories: tuple[str, ...]
    ) -> "Paper":
        base = arxiv_id.split("v", maxsplit=1)[0]
        return cls(
            paper_id=uuid5(DEMO_NAMESPACE, f"paper:{base}"),
            paper_version_id=uuid5(DEMO_NAMESPACE, f"version:{arxiv_id}"),
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            abstract=abstract,
            categories=categories,
            submitted_at=datetime(2020, 1, 1, tzinfo=UTC),
            abstract_url=f"https://arxiv.org/abs/{base}",
            pdf_url=f"https://arxiv.org/pdf/{base}",
        )


@dataclass(frozen=True, slots=True)
class Passage:
    chunk_id: UUID
    text: str
    section: str | None
    score: float
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    paper: Paper
    final_score: float
    score_components: Mapping[str, float | None]
    passages: tuple[Passage, ...] = field(default_factory=tuple)
    graph_paths: tuple[dict[str, object], ...] = field(default_factory=tuple)
    explanation: str = ""
