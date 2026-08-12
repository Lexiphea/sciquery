"""Retrieval interface, modes, and result schema."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    """Ablation/experiment axis: which channels participate in a query."""

    semantic_only = "semantic_only"
    citation_only = "citation_only"
    graph_expanded = "graph_expanded"
    hybrid = "hybrid"
    baseline_bm25 = "baseline_bm25"
    baseline_tfidf = "baseline_tfidf"
    baseline_dense_general = "baseline_dense_general"
    ablation_no_graph = "ablation_no_graph"
    ablation_no_reranker = "ablation_no_reranker"


class OperatingMode(StrEnum):
    """Latency/thoroughness axis: candidate budgets and graph limits."""

    fast = "fast"
    balanced = "balanced"
    deep = "deep"


@dataclass(frozen=True)
class ModePolicy:
    """Per-mode candidate budgets and bounded-traversal limits.

    Values follow RETRIEVAL-PIPELINE.md's mode table; exact K values remain
    configuration/benchmark variables. ``candidate_k`` is per-channel; ``None``
    fields defer to the retriever's overfetch-derived defaults (used when no
    policy is supplied, preserving legacy behaviour).
    """

    name: str
    candidate_k: int | None
    rerank_cap: int | None
    graph_depth: int
    graph_fan_out: int | None
    graph_node_budget: int | None
    graph_time_budget_s: float | None
    min_edge_confidence: float = 0.0
    min_textual_relevance: float = 0.0


# Mode table (RETRIEVAL-PIPELINE.md "Query modes"). Confidence/relevance gates
# default to 0.0 ("channel weights default to 1 until validated") so budgets are
# the observable difference between modes until thresholds are tuned on a dev split.
FAST_POLICY = ModePolicy(
    name="fast",
    candidate_k=100,
    rerank_cap=20,
    graph_depth=1,
    graph_fan_out=25,
    graph_node_budget=200,
    graph_time_budget_s=0.25,
)
BALANCED_POLICY = ModePolicy(
    name="balanced",
    candidate_k=150,
    rerank_cap=50,
    graph_depth=1,
    graph_fan_out=50,
    graph_node_budget=500,
    graph_time_budget_s=1.0,
)
DEEP_POLICY = ModePolicy(
    name="deep",
    candidate_k=300,
    rerank_cap=100,
    graph_depth=2,
    graph_fan_out=100,
    graph_node_budget=1500,
    graph_time_budget_s=3.0,
)

MODE_POLICIES: dict[OperatingMode, ModePolicy] = {
    OperatingMode.fast: FAST_POLICY,
    OperatingMode.balanced: BALANCED_POLICY,
    OperatingMode.deep: DEEP_POLICY,
}


def policy_for(mode: OperatingMode | str) -> ModePolicy:
    return MODE_POLICIES[OperatingMode(mode)]


def default_policy(max_hops: int) -> ModePolicy:
    """Unbounded legacy policy: depth from ``max_hops``, overfetch-derived K."""

    return ModePolicy(
        name="legacy",
        candidate_k=None,
        rerank_cap=None,
        graph_depth=max_hops,
        graph_fan_out=None,
        graph_node_budget=None,
        graph_time_budget_s=None,
    )


@dataclass(frozen=True)
class GraphPathTrace:
    """Graph walk that made an expanded candidate reachable from a dense seed."""

    candidate_paper_id: str
    seed_paper_id: str
    paper_ids: tuple[str, ...]
    edge_types: tuple[str, ...]
    directions: tuple[str, ...]

    @property
    def hop_count(self) -> int:
        return max(0, len(self.paper_ids) - 1)


@dataclass
class RetrievalReport:
    """Per-stage provenance for a single retrieval call."""

    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    candidate_counts: dict[str, int] = field(default_factory=dict)
    candidate_ids: dict[str, list[str]] = field(default_factory=dict)
    graph_paths: list[GraphPathTrace] = field(default_factory=list)
    degradations: list[str] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.stage_timings_ms[name] = round(self.stage_timings_ms.get(name, 0.0) + elapsed, 3)

    def degrade(self, reason: str) -> None:
        if reason not in self.degradations:
            self.degradations.append(reason)


class RetrievedItem(BaseModel):
    paper_id: str
    chunk_id: str | None = None
    text: str
    score: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    explanation: str | None = None
    # Section/page provenance carried from the source Chunk (models.Chunk:
    # section_name/page_start/page_end) so a synthesized claim can be traced to a
    # location. Optional/None-safe: paper-level items carry no chunk provenance.
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None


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
        policy: ModePolicy | None = None,
    ) -> list[RetrievedItem]:
        """Return up to ``top_k`` ranked :class:`RetrievedItem` for ``query``."""
