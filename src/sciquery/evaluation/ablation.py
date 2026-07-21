from __future__ import annotations

from collections.abc import Sequence

from sciquery.evaluation.base import BaseBenchmark
from sciquery.evaluation.citation_quality import bootstrap_ci
from sciquery.evaluation.metrics import (
    mean_aggregate,
    paired_permutation_test,
    paired_t_test,
    retrieval_metrics_at_k,
)
from sciquery.evaluation.synthesis_eval import evaluate_synthesis
from sciquery.retrieval.base import BaseRetriever, RetrievalMode
from sciquery.synthesis.base import BaseSynthesizer, SynthesisResult

RETRIEVAL_METRICS = ("precision_at_k", "recall_at_k", "ndcg_at_k", "mrr")


def _mode_key(mode: RetrievalMode) -> str:
    return str(mode)


def run_ablation(
    retriever: BaseRetriever,
    benchmark: BaseBenchmark,
    modes: list[RetrievalMode],
    k: int,
    seed: int = 13,
) -> dict:
    results = {_mode_key(mode): benchmark.run(retriever, mode=mode, k=k) for mode in modes}
    baseline_key = _mode_key(RetrievalMode.hybrid)
    if baseline_key not in results and results:
        baseline_key = next(iter(results))
    baseline = results.get(baseline_key)
    comparison: dict[str, dict] = {}

    if baseline is not None:
        for key, result in results.items():
            deltas: dict[str, float] = {}
            for metric, value in result.metrics.items():
                baseline_value = baseline.metrics.get(metric, 0.0)
                if isinstance(value, int | float) and isinstance(baseline_value, int | float):
                    deltas[metric] = value - baseline_value
            tests: dict[str, dict[str, float]] = {}
            perm_tests: dict[str, dict[str, float]] = {}
            ci95: dict[str, tuple[float, float]] = {}
            ci95_delta: dict[str, tuple[float, float]] = {}
            shared_keys = [q for q in result.per_query if q in baseline.per_query]
            for metric in RETRIEVAL_METRICS:
                left = [float(result.per_query[q].get(metric, 0.0)) for q in shared_keys]
                right = [float(baseline.per_query[q].get(metric, 0.0)) for q in shared_keys]
                per_query_deltas = [lhs - rhs for lhs, rhs in zip(left, right, strict=True)]
                t_stat = 0.0
                p_value = 1.0
                perm_stat = 0.0
                perm_p = 1.0
                if left:
                    t_stat, p_value = paired_t_test(left, right)
                    perm_stat, perm_p = paired_permutation_test(left, right, seed=seed)
                tests[metric] = {"t_stat": t_stat, "p_value": p_value}
                perm_tests[metric] = {"mean_delta": perm_stat, "p_value": perm_p}
                ci95[metric] = bootstrap_ci(left, seed=seed)
                ci95_delta[metric] = bootstrap_ci(per_query_deltas, seed=seed)
            comparison[key] = {
                "deltas_vs_hybrid": deltas,
                "ndcg_t_stat": tests["ndcg_at_k"]["t_stat"],
                "ndcg_p_value": tests["ndcg_at_k"]["p_value"],
                "paired_t_tests": tests,
                "permutation_tests": perm_tests,
                "ci95": ci95,
                "ci95_delta": ci95_delta,
            }

    return {"results": results, "comparison": comparison}


def run_no_synthesis_ablation(
    retriever: BaseRetriever,
    synthesizer: BaseSynthesizer,
    queries: Sequence[dict],
    *,
    mode: RetrievalMode = RetrievalMode.hybrid,
    k: int = 10,
    output_format: str = "markdown",
) -> dict:
    full_rows: dict[str, dict[str, float]] = {}
    retrieval_rows: dict[str, dict[str, float]] = {}
    full_synthesis: list[SynthesisResult] = []
    full_per_query: dict[str, dict] = {}
    retrieval_per_query: dict[str, dict] = {}

    for index, record in enumerate(queries):
        query_id = str(record.get("query_id") or record.get("id") or index)
        query = str(record["query"])
        relevant_ids = [str(paper_id) for paper_id in record.get("relevant_paper_ids", [])]
        qrels = {paper_id: 1 for paper_id in relevant_ids}
        items = retriever.retrieve(query, mode=mode, top_k=k)
        ranked_doc_ids = [item.paper_id for item in items]
        scores = retrieval_metrics_at_k(ranked_doc_ids, qrels, k)
        synthesis = synthesizer.synthesize(query, items, output_format)

        retrieval_rows[query_id] = scores
        full_rows[query_id] = scores
        full_synthesis.append(synthesis)
        shared = {
            **scores,
            "query": query,
            "ranked_doc_ids": ranked_doc_ids,
            "relevant_paper_ids": relevant_ids,
        }
        retrieval_per_query[query_id] = shared
        full_per_query[query_id] = {**shared, "answer": synthesis.answer}

    retrieval_metrics = mean_aggregate(retrieval_rows)
    synthesis_metrics = evaluate_synthesis(full_synthesis)
    return {
        "full_rag": {
            "retrieval_mode": str(mode),
            "metrics": {**retrieval_metrics, **synthesis_metrics},
            "per_query": full_per_query,
        },
        "retrieval_only": {
            "retrieval_mode": str(mode),
            "metrics": retrieval_metrics,
            "per_query": retrieval_per_query,
        },
        "comparison": {
            "synthesis_delta": {
                "citation_validity_rate": synthesis_metrics["citation_validity_rate"],
                "hallucination_rate": synthesis_metrics["hallucination_rate"],
            }
        },
    }
