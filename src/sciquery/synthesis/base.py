"""Synthesis interfaces, LLM provider contract, and result schema."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from sciquery.retrieval.base import RetrievedItem


class Claim(BaseModel):
    claim: str
    source_ids: list[str] = Field(default_factory=list)
    support_status: str  # "direct" | "cited_unverified" | "unsupported"


class SourceRef(BaseModel):
    paper_id: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    retrieval_score: float | None = None
    citation_context: str | None = None


class SynthesisResult(BaseModel):
    answer: str
    search_run_id: str | None = None
    claims: list[Claim] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    source_map: dict[str, str] = Field(default_factory=dict)
    retrieval_debug: dict = Field(default_factory=dict)
    hallucination_rate: float | None = None
    unverified_rate: float | None = None
    # FR-032/033/036 additive fields (default None keeps legacy consumers stable):
    evidence_package_id: str | None = None
    verification_status: str | None = None  # "verified" | "partial" | "failed"
    schema_version: str | None = None
    document: dict | None = None


class BaseLLMProvider(ABC):
    """Text-completion provider used by synthesizers."""

    @abstractmethod
    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        """Return the model completion for ``prompt`` under ``system``."""

    async def acomplete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        """Complete asynchronously; concrete providers should override for true cancellation."""
        return await asyncio.to_thread(self.complete, system, prompt, max_tokens, temperature)

    async def aclose(self) -> None:
        """Release provider resources, if any."""
        return None


class BaseSynthesizer(ABC):
    """Produces a grounded, cited answer from retrieved items."""

    @abstractmethod
    def synthesize(
        self,
        query: str,
        items: list[RetrievedItem],
        output_format: str,
        *,
        search_run_id: str | None = None,
    ) -> SynthesisResult:
        """Synthesize an answer to ``query`` grounded in ``items``."""
