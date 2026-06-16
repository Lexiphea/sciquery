"""BEIR-format retrieval benchmark."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.metrics import mean_aggregate, retrieval_metrics_at_k
from sciquery.ingestion.beir import load_corpus, load_qrels, load_queries
from sciquery.retrieval.base import BaseRetriever, RetrievalMode

IdMapper = Callable[[str], str | None]
Clock = Callable[[], float]


class BeirBenchmark(BaseBenchmark):
    def __init__(
        self,
        dataset_dir: Path | str,
        split: str = "test",
        benchmark_name: str | None = None,
        id_mapper: IdMapper | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.benchmark_name = benchmark_name or self.dataset_dir.name
        self.id_mapper = id_mapper or (lambda paper_id: paper_id)
        self.clock = clock
        self.corpus = load_corpus(self.dataset_dir)
        self.queries = load_queries(self.dataset_dir)
        self.qrels = load_qrels(self.dataset_dir, split=split)

    def run(self, retriever: BaseRetriever, mode: RetrievalMode, k: int = 10) -> EvalResult:
        per_query: dict[str, dict] = {}
        metric_rows: dict[str, dict[str, float]] = {}
        latencies: list[float] = []

        for query_id, query in self.queries.items():
            start = self.clock()
            items = retriever.retrieve(query, mode=mode, top_k=k)
            latency = max(0.0, self.clock() - start)
            ranked_doc_ids = [
                mapped_id
                for item in items
                if (mapped_id := self.id_mapper(item.paper_id)) is not None
            ]
            scores = retrieval_metrics_at_k(ranked_doc_ids, self.qrels.get(query_id, {}), k)
            latencies.append(latency)
            metric_rows[query_id] = scores
            per_query[query_id] = {
                **scores,
                "query": query,
                "ranked_doc_ids": ranked_doc_ids,
                "latency_sec": latency,
            }

        metrics = mean_aggregate(metric_rows)
        metrics["mean_latency_sec"] = sum(latencies) / len(latencies) if latencies else 0.0
        metrics["num_queries"] = float(len(self.queries))
        return EvalResult(
            benchmark_name=self.benchmark_name,
            retrieval_mode=str(mode),
            metrics=metrics,
            per_query=per_query,
        )
