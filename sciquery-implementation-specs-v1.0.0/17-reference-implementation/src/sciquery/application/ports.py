from __future__ import annotations

from typing import Protocol, Sequence
from uuid import UUID

from sciquery.domain.models import Paper, SearchHit


class SearchEngine(Protocol):
    async def search(self, query: str, *, mode: str, limit: int) -> Sequence[SearchHit]: ...


class PaperRepository(Protocol):
    async def get(self, paper_id: UUID) -> Paper | None: ...


class SynthesisProvider(Protocol):
    async def generate(self, *, question: str, hits: Sequence[SearchHit]) -> dict[str, object]: ...
