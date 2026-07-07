"""Ablation runner for retrieval modes."""

from __future__ import annotations

from sciquery.evaluation.base import BaseBenchmark
from sciquery.evaluation.metrics import paired_t_test
from sciquery.retrieval.base import BaseRetriever, RetrievalMode


def _mode_key(mode: RetrievalMode) -> str:
    return str(mode)


def run_ablation(
    retriever: BaseRetriever, benchmark: BaseBenchmark, modes: list[RetrievalMode], k: int
) -> dict:
    results = {_mode_key(mode): benchmark.run(retriever, mode=mode, k=k) for mode in modes}
    baseline_key = _mode_key(RetrievalMode.hybrid)
    if baseline_key not in results and results:
        baseline_key = next(iter(results))
    baseline = results.get(baseline_key)
    comparison: dict[str, dict] = {}

    if baseline is not None:
        baseline_ndcg = [float(row.get("ndcg_at_k", 0.0)) for row in baseline.per_query.values()]
        for key, result in results.items():
            deltas = {
                metric: value - baseline.metrics.get(metric, 0.0)
                for metric, value in result.metrics.items()
                if isinstance(value, int | float)
            }
            ndcg_values = [float(row.get("ndcg_at_k", 0.0)) for row in result.per_query.values()]
            p_value = 1.0
            t_stat = 0.0
            if len(ndcg_values) == len(baseline_ndcg) and ndcg_values:
                t_stat, p_value = paired_t_test(ndcg_values, baseline_ndcg)
            comparison[key] = {
                "deltas_vs_hybrid": deltas,
                "ndcg_t_stat": t_stat,
                "ndcg_p_value": p_value,
            }

    return {"results": results, "comparison": comparison}
