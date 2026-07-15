"""Evaluation/benchmark interface and result schema."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from sciquery.retrieval.base import BaseRetriever, RetrievalMode


class EvalResult(BaseModel):
    benchmark_name: str
    retrieval_mode: str
    metrics: dict[str, float | tuple[float, float]] = Field(default_factory=dict)
    per_query: dict = Field(default_factory=dict)


class BaseBenchmark(ABC):
    """Runs a retriever against a benchmark and reports metrics."""

    @abstractmethod
    def run(self, retriever: BaseRetriever, mode: RetrievalMode, k: int = 10) -> EvalResult:
        """Evaluate ``retriever`` under ``mode`` and return an :class:`EvalResult`."""
