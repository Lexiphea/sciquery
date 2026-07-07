"""SciQuery graph subpackage."""

from __future__ import annotations

from sciquery.graph.builder import add_semantic_edges, build_graph, persist_edges
from sciquery.graph.knowledge_graph import (
    CITES,
    SEMANTICALLY_SIMILAR_TO,
    NetworkXKnowledgeGraph,
)
from sciquery.graph.ranking import GraphRankingSignals

__all__ = [
    "CITES",
    "SEMANTICALLY_SIMILAR_TO",
    "GraphRankingSignals",
    "NetworkXKnowledgeGraph",
    "add_semantic_edges",
    "build_graph",
    "persist_edges",
]
