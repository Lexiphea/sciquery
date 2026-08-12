from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sciquery.retrieval.base import RetrievedItem
from sciquery.synthesis.base import SourceRef


@dataclass(frozen=True)
class _SourceGroup:
    citation_id: str
    source: SourceRef
    chunks: list[RetrievedItem]
    rank: int


class ContextAssembler:
    def __init__(
        self,
        metadata_lookup: Callable[[str], dict[str, Any] | None],
        token_budget: int = 8000,
        metadata_batch_lookup: Callable[[Sequence[str]], Mapping[str, dict[str, Any]]]
        | None = None,
        max_evidence_tokens: int | None = None,
    ) -> None:
        self.metadata_lookup = metadata_lookup
        self.metadata_batch_lookup = metadata_batch_lookup
        self.token_budget = max_evidence_tokens or token_budget

    def prepare(
        self,
        items: list[RetrievedItem],
    ) -> list[_SourceGroup]:
        """Group and budget-fit items into ordered ``S1..Sn`` source groups."""

        return self._fit_budget(self._group_items(items))

    def source_data(
        self,
        groups: list[_SourceGroup],
    ) -> tuple[list[SourceRef], dict[str, str], dict[str, str]]:
        return (
            [group.source for group in groups],
            {group.citation_id: group.source.paper_id for group in groups},
            {
                group.citation_id: "\n".join(chunk.text for chunk in group.chunks)
                for group in groups
            },
        )

    def to_context(
        self,
        groups: list[_SourceGroup],
    ) -> tuple[str, list[SourceRef], dict[str, str], dict[str, str]]:
        sources, id_map, source_texts = self.source_data(groups)
        return self._render(groups), sources, id_map, source_texts

    def assemble(
        self,
        items: list[RetrievedItem],
    ) -> tuple[str, list[SourceRef], dict[str, str], dict[str, str]]:
        return self.to_context(self.prepare(items))

    def _group_items(self, items: list[RetrievedItem]) -> list[_SourceGroup]:
        by_paper: dict[str, list[tuple[int, RetrievedItem]]] = defaultdict(list)
        for rank, item in enumerate(items):
            by_paper[item.paper_id].append((rank, item))

        ranked: list[tuple[int, float, str, list[RetrievedItem]]] = []
        for paper_id, ranked_items in by_paper.items():
            best_rank = min(rank for rank, _ in ranked_items)
            sorted_items = sorted(ranked_items, key=lambda entry: (-entry[1].score, entry[0]))[:2]
            chunks = [item for _, item in sorted(sorted_items, key=lambda entry: entry[0])]
            best_score = max(item.score for item in chunks)
            ranked.append((best_rank, best_score, paper_id, chunks))

        ordered = sorted(ranked, key=lambda entry: entry[0])
        metadata_by_paper = (
            self.metadata_batch_lookup([paper_id for _rank, _score, paper_id, _chunks in ordered])
            if self.metadata_batch_lookup is not None
            else {}
        )
        groups: list[_SourceGroup] = []
        for index, (rank, _score, paper_id, chunks) in enumerate(ordered, start=1):
            metadata = (
                metadata_by_paper.get(paper_id)
                if self.metadata_batch_lookup is not None
                else self.metadata_lookup(paper_id)
            ) or {}
            citation_id = f"S{index}"
            groups.append(
                _SourceGroup(
                    citation_id=citation_id,
                    source=SourceRef(
                        paper_id=paper_id,
                        title=metadata.get("title"),
                        authors=_authors(metadata.get("authors")),
                        year=metadata.get("year"),
                        doi=metadata.get("doi"),
                        retrieval_score=max(chunk.score for chunk in chunks),
                        citation_context=metadata.get("citation_context"),
                    ),
                    chunks=chunks,
                    rank=rank,
                )
            )
        return groups

    def _fit_budget(self, groups: list[_SourceGroup]) -> list[_SourceGroup]:
        groups = list(groups)
        max_chars = max(self.token_budget, 1) * 4
        while groups and len(self._render(groups)) > max_chars and _chunk_count(groups) > 1:
            lowest = max(range(len(groups)), key=lambda index: groups[index].rank)
            group = groups[lowest]
            if len(group.chunks) > 1:
                chunks = group.chunks[:-1]
                groups[lowest] = _SourceGroup(group.citation_id, group.source, chunks, group.rank)
            else:
                groups.pop(lowest)
        if not groups:
            return []
        rendered = self._render(groups)
        if len(rendered) <= max_chars:
            return groups
        group = groups[0]
        header = _header(group.citation_id, group.source)
        remaining = max(max_chars - len(header) - 2, 0)
        truncated = group.chunks[0].model_copy(update={"text": group.chunks[0].text[:remaining]})
        return [_SourceGroup(group.citation_id, group.source, [truncated], group.rank)]

    def _render(self, groups: list[_SourceGroup]) -> str:
        blocks: list[str] = []
        for group in groups:
            chunk_text = "\n\n".join(chunk.text.strip() for chunk in group.chunks if chunk.text)
            blocks.append(f"{_header(group.citation_id, group.source)}\n{chunk_text}".strip())
        return "\n\n".join(blocks)


def _authors(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(author) for author in value]
    if isinstance(value, str):
        return [value]
    return []


def _chunk_count(groups: list[_SourceGroup]) -> int:
    return sum(len(group.chunks) for group in groups)


def _header(citation_id: str, source: SourceRef) -> str:
    title = source.title or source.paper_id
    authors = ", ".join(source.authors) if source.authors else "Unknown authors"
    year = str(source.year) if source.year is not None else "n.d."
    doi = source.doi or ""
    return f"[{citation_id}] {title} ({authors}, {year}) {doi}".rstrip()
