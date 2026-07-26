"""Knowledge-graph interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path


class BaseKnowledgeGraph(ABC):
    """Citation + semantic-similarity graph over papers."""

    @abstractmethod
    def add_paper_node(self, paper_id: str, **attrs: object) -> None:
        """Add or update a paper node."""

    @abstractmethod
    def add_citation_edge(self, citing_id: str, cited_id: str, **attrs: object) -> None:
        """Add a directed citation edge (citing -> cited)."""

    @abstractmethod
    def add_semantic_edge(self, a_id: str, b_id: str, weight: float, **attrs: object) -> None:
        """Add an undirected semantic-similarity edge."""

    @abstractmethod
    def cited_by(self, paper_id: str) -> list[str]:
        """Return papers that cite ``paper_id``."""

    @abstractmethod
    def cites(self, paper_id: str) -> list[str]:
        """Return papers that ``paper_id`` cites."""

    @abstractmethod
    def neighbors(
        self,
        paper_id: str,
        edge_types: Sequence[str] | None = None,
        depth: int = 1,
        *,
        fan_out: int | None = None,
        node_budget: int | None = None,
        time_budget_s: float | None = None,
        min_edge_confidence: float = 0.0,
        budget_report: dict[str, bool] | None = None,
    ) -> list[str]:
        """Return neighbours reachable within the supplied traversal budgets."""

    @abstractmethod
    def bridge_papers(self, paper_ids: Sequence[str]) -> list[str]:
        """Return papers that connect the given ``paper_ids`` in the graph."""

    @abstractmethod
    def citation_path(self, a: str, b: str, *, max_hops: int | None = None) -> list[str]:
        """Return a citation path from ``a`` to ``b`` (empty if none)."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the graph as node-link JSON."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load the graph from node-link JSON."""
