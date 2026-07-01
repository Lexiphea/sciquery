"""Retrieval interface, modes, and result schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    semantic_only = "semantic_only"
    citation_only = "citation_only"
    graph_expanded = "graph_expanded"
    hybrid = "hybrid"
    baseline_bm25 = "baseline_bm25"
    baseline_tfidf = "baseline_tfidf"
    baseline_dense_general = "baseline_dense_general"
    ablation_no_graph = "ablation_no_graph"
    ablation_no_reranker = "ablation_no_reranker"


class RetrievedItem(BaseModel):
    paper_id: str
    chunk_id: str | None = None
    text: str
    score: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    explanation: str | None = None


class BaseRetriever(ABC):
    """Retrieves ranked items for a query under a given retrieval mode."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
    ) -> list[RetrievedItem]:
        """Return up to ``top_k`` ranked :class:`RetrievedItem` for ``query``."""
