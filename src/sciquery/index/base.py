"""Vector and keyword index interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseVectorIndex(ABC):
    """Approximate nearest-neighbour index over integer-keyed vectors."""

    @abstractmethod
    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        """Add ``vectors`` under their corresponding integer ``ids``."""

    @abstractmethod
    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return up to ``k`` (id, score) pairs nearest to ``vector``."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the index to ``path``."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load the index from ``path``."""


class BaseKeywordIndex(ABC):
    """Lexical (e.g. BM25) index over string-keyed documents."""

    @abstractmethod
    def build(self, doc_ids: list[str], texts: list[str]) -> None:
        """Build the index from parallel ``doc_ids`` and ``texts``."""

    @abstractmethod
    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return up to ``k`` (doc_id, score) pairs for ``query``."""
