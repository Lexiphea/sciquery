"""Graph-aware ranking signals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import exp, log1p

import networkx as nx

from sciquery.graph.knowledge_graph import NetworkXKnowledgeGraph

SIGNAL_KEYS = (
    "semantic_similarity_score",
    "citation_count_score",
    "recency_score",
    "graph_distance_score",
    "citation_context_relevance_score",
    "source_quality_score",
)

DEFAULT_WEIGHTS = {
    "semantic_similarity_score": 0.3,
    "citation_count_score": 0.2,
    "recency_score": 0.15,
    "graph_distance_score": 0.2,
    "citation_context_relevance_score": 0.1,
    "source_quality_score": 0.05,
}


@dataclass(init=False)
class GraphRankingSignals:
    candidate_paper_ids: Sequence[str]
    seed_paper_ids: Sequence[str]
    graph: NetworkXKnowledgeGraph
    semantic_scores: Mapping[str, float]
    current_year: int
    citation_context_scores: Mapping[str, float] | None = None
    source_quality_scores: Mapping[str, float] | None = None
    breakdown: dict[str, dict[str, float]] = field(init=False)

    def __init__(
        self,
        candidate_paper_ids: Sequence[str],
        seed_paper_ids: Sequence[str],
        graph: NetworkXKnowledgeGraph,
        semantic_scores: Mapping[str, float],
        current_year: int,
        citation_context_scores: Mapping[str, float] | None = None,
        source_quality_scores: Mapping[str, float] | None = None,
        citation_context_relevance_scores: Mapping[str, float] | None = None,
    ) -> None:
        self.candidate_paper_ids = candidate_paper_ids
        self.seed_paper_ids = seed_paper_ids
        self.graph = graph
        self.semantic_scores = semantic_scores
        self.current_year = current_year
        self.citation_context_scores = (
            citation_context_scores
            if citation_context_scores is not None
            else citation_context_relevance_scores
        )
        self.source_quality_scores = source_quality_scores
        self.breakdown = self.compute()

    def compute(self) -> dict[str, dict[str, float]]:
        citation_counts = {
            paper_id: _node_float(self.graph, paper_id, "citation_count")
            for paper_id in self.candidate_paper_ids
        }
        max_log_count = max((log1p(count) for count in citation_counts.values()), default=0.0)
        undirected = self.graph.undirected_projection()

        return {
            paper_id: {
                "semantic_similarity_score": _bounded(self.semantic_scores.get(paper_id, 0.0)),
                "citation_count_score": _normalized_log_count(
                    citation_counts[paper_id], max_log_count
                ),
                "recency_score": self._recency_score(paper_id),
                "graph_distance_score": self._graph_distance_score(undirected, paper_id),
                "citation_context_relevance_score": _bounded(
                    (self.citation_context_scores or {}).get(paper_id, 0.0)
                ),
                "source_quality_score": _bounded(
                    (self.source_quality_scores or {}).get(paper_id, 0.5)
                ),
            }
            for paper_id in self.candidate_paper_ids
        }

    def combine(self, weights: Mapping[str, float] | None = None) -> dict[str, float]:
        active_weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        return {
            paper_id: sum(signals[key] * active_weights.get(key, 0.0) for key in SIGNAL_KEYS)
            for paper_id, signals in self.breakdown.items()
        }

    def _recency_score(self, paper_id: str) -> float:
        year = self.graph.graph.nodes.get(paper_id, {}).get("year")
        if not isinstance(year, int):
            return 0.0
        age = max(0, self.current_year - year)
        return _bounded(exp(-age * 0.6931471805599453 / 5.0))

    def _graph_distance_score(self, undirected: nx.Graph, paper_id: str) -> float:
        if paper_id not in undirected:
            return 0.0
        distances: list[int] = []
        for seed_id in self.seed_paper_ids:
            if seed_id not in undirected:
                continue
            try:
                distances.append(nx.shortest_path_length(undirected, paper_id, seed_id))
            except nx.NetworkXNoPath:
                continue
        if not distances:
            return 0.0
        return 1.0 / (1.0 + min(distances))


def _node_float(graph: NetworkXKnowledgeGraph, paper_id: str, key: str) -> float:
    value = graph.graph.nodes.get(paper_id, {}).get(key)
    if value is None:
        return 0.0
    return float(value)


def _normalized_log_count(count: float, max_log_count: float) -> float:
    if max_log_count <= 0:
        return 0.0
    return _bounded(log1p(count) / max_log_count)


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
