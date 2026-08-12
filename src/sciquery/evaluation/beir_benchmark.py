from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.config import get_settings
from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.citation_quality import bootstrap_ci
from sciquery.evaluation.metrics import mean_aggregate, retrieval_metrics_at_k
from sciquery.ingestion.beir import load_qrels, load_queries
from sciquery.models import Paper
from sciquery.retrieval.base import BaseRetriever, RetrievalMode

IdMapper = Callable[[str], str | None]
Clock = Callable[[], float]
ProgressCallback = Callable[[int, int, str], None]
SessionFactory = Callable[[], Session]


def _repo_root() -> Path:
    # src/sciquery/evaluation/beir_benchmark.py -> repo root.
    return Path(__file__).resolve().parents[3]


def _resolve_data_dir(data_dir: str | Path) -> Path:
    path = Path(data_dir)
    # A relative SCIQUERY_DATA_DIR is anchored to the repo root rather than
    # the process CWD, so this resolves correctly regardless of where the
    # server/process was started from. Absolute settings pass through as-is.
    return path if path.is_absolute() else _repo_root() / path


# Dataset short names keep working via resolve_beir_dataset below.
_BENCHMARK_ROOT = _resolve_data_dir(get_settings().data_dir) / "benchmarks"
DATASET_REGISTRY = {
    "scidocs": _BENCHMARK_ROOT / "scidocs",
    "scifact": _BENCHMARK_ROOT / "scifact",
    "trec-covid": _BENCHMARK_ROOT / "trec-covid",
}


def resolve_beir_dataset(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    dataset_name = str(name_or_path)
    if dataset_name in DATASET_REGISTRY:
        path = DATASET_REGISTRY[dataset_name]
    if not path.exists():
        name = dataset_name if dataset_name in DATASET_REGISTRY else path.name
        if name in DATASET_REGISTRY:
            msg = (
                f"BEIR dataset {name!r} is missing at {path}. "
                f"Run `uv run python scripts/download_beir.py {name}` first."
            )
        else:
            msg = f"BEIR dataset directory is missing: {path}"
        raise FileNotFoundError(msg)
    return path


def beir_id_mapper(session_factory: SessionFactory) -> IdMapper:
    with session_factory() as session:
        rows = session.scalars(select(Paper)).all()
        mapping = {
            paper.paper_id: paper.external_ids.get("beir_id")
            for paper in rows
            if paper.external_ids and paper.external_ids.get("beir_id")
        }
    return mapping.get


class BeirBenchmark(BaseBenchmark):
    def __init__(
        self,
        dataset_dir: Path | str,
        split: str = "test",
        benchmark_name: str | None = None,
        id_mapper: IdMapper | None = None,
        clock: Clock = time.monotonic,
        ci_seed: int = 13,
    ) -> None:
        self.dataset_dir = resolve_beir_dataset(dataset_dir)
        self.split = split
        self.benchmark_name = benchmark_name or self.dataset_dir.name
        self.id_mapper = id_mapper or (lambda paper_id: paper_id)
        self.clock = clock
        self.ci_seed = ci_seed
        self.progress_callback: ProgressCallback | None = None
        self.qrels = load_qrels(self.dataset_dir, split=split)
        if not self.qrels:
            raise ValueError(f"BEIR dataset {self.dataset_dir.name!r} has no {split!r} qrels")
        # Standard BEIR protocol scores only queries with judgments in the
        # chosen split; queries.jsonl also carries other splits' queries,
        # which would otherwise contribute all-zero rows and deflate means.
        self.queries = {
            query_id: query
            for query_id, query in load_queries(self.dataset_dir).items()
            if query_id in self.qrels
        }
        if not self.queries:
            raise ValueError(
                f"BEIR dataset {self.dataset_dir.name!r} has no queries covered by {split!r} qrels"
            )

    def run(self, retriever: BaseRetriever, mode: RetrievalMode, k: int = 10) -> EvalResult:
        per_query: dict[str, dict[str, object]] = {}
        metric_rows: dict[str, dict[str, float]] = {}
        latencies: list[float] = []

        total_queries = len(self.queries)
        for position, (query_id, query) in enumerate(self.queries.items(), start=1):
            start = self.clock()
            items = retriever.retrieve(query, mode=mode, top_k=k)
            latency = max(0.0, self.clock() - start)
            ranked_doc_ids = list(
                dict.fromkeys(
                    mapped_id
                    for item in items
                    if (mapped_id := self.id_mapper(item.paper_id)) is not None
                )
            )
            scores = retrieval_metrics_at_k(ranked_doc_ids, self.qrels.get(query_id, {}), k)
            latencies.append(latency)
            metric_rows[query_id] = scores
            per_query[query_id] = {
                **scores,
                "query": query,
                "ranked_doc_ids": ranked_doc_ids,
                "latency_sec": latency,
            }
            if self.progress_callback is not None:
                self.progress_callback(position, total_queries, query_id)

        metrics: dict[str, float | tuple[float, float]] = {**mean_aggregate(metric_rows)}
        metrics["ndcg_ci95"] = bootstrap_ci(
            [row.get("ndcg_at_k", 0.0) for row in metric_rows.values()],
            seed=self.ci_seed,
        )
        metrics["mrr_ci95"] = bootstrap_ci(
            [row.get("mrr", 0.0) for row in metric_rows.values()],
            seed=self.ci_seed,
        )
        metrics["mean_latency_sec"] = sum(latencies) / len(latencies) if latencies else 0.0
        metrics["num_queries"] = float(len(self.queries))
        return EvalResult(
            benchmark_name=self.benchmark_name,
            retrieval_mode=str(mode),
            metrics=metrics,
            per_query=per_query,
        )
