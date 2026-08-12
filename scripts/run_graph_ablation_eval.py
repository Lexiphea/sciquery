"""Run the leakage-masked citation-query graph ablation and export CSV files."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from statistics import fmean
from typing import Any

from sciquery.api.container import AppState
from sciquery.config import get_settings
from sciquery.db import init_db
from sciquery.evaluation import config_hash
from sciquery.evaluation.citation_pairs import generate_citation_pairs
from sciquery.evaluation.metrics import retrieval_metrics_at_k
from sciquery.evaluation.paired import compare_clustered
from sciquery.evaluation.progress import ProgressLogger, status
from sciquery.graph.knowledge_graph import CITES, NetworkXKnowledgeGraph
from sciquery.retrieval import RetrievalMode
from sciquery.retrieval.base import RetrievedItem

_MODE_LABELS = {
    RetrievalMode.ablation_no_graph: "dense_bm25",
    RetrievalMode.ablation_no_reranker: "dense_bm25_graph",
    RetrievalMode.hybrid: "dense_bm25_graph_rerank",
}
_METRICS = ("ndcg_at_k", "recall_at_k", "mrr", "hit_rate_at_k")


class _MaskedContextIndex:
    def __init__(self, manager: Any, excluded_ids: set[str]) -> None:
        self._manager = manager
        self._excluded_ids = excluded_ids

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)

    def search_contexts(self, vector: Any, k: int) -> list[tuple[str, float]]:
        return self._manager.search_contexts(
            vector,
            k,
            allow_ids=lambda context_id: context_id not in self._excluded_ids,
        )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _as_float(value: object) -> float:
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"expected a number, got {type(value).__name__}")


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _masked_retriever(retriever: Any, pairs: Sequence[dict[str, Any]]) -> Any:
    masked = copy.copy(retriever)
    context_ids = {
        str(context_id)
        for pair in pairs
        for context_id in pair.get("held_out_context_ids", [pair["query_id"]])
    }

    if retriever.graph is not None:
        graph = NetworkXKnowledgeGraph()
        graph.graph = retriever.graph.graph.copy()
        for pair in pairs:
            source = str(pair.get("citing_paper_id") or "")
            for target in (str(value) for value in pair["relevant_paper_ids"]):
                if graph.graph.has_edge(source, target, key=CITES):
                    graph.graph.remove_edge(source, target, key=CITES)
        masked.graph = graph

    single_lookup = retriever.citation_context_lookup
    batch_lookup = retriever.citation_context_batch_lookup

    def lookup(candidate_id: str) -> dict[str, Any] | None:
        return None if candidate_id in context_ids else single_lookup(candidate_id)

    def batch(candidate_ids: list[str]) -> dict[str, dict[str, Any]]:
        allowed = [
            candidate_id for candidate_id in candidate_ids if candidate_id not in context_ids
        ]
        if batch_lookup is None:
            return {
                candidate_id: value
                for candidate_id in allowed
                if (value := single_lookup(candidate_id)) is not None
            }
        return dict(batch_lookup(allowed))

    masked.embedder = copy.copy(retriever.embedder)
    masked.embedder.embed_query = cache(masked.embedder.embed_query)
    masked.index_manager = _MaskedContextIndex(retriever.index_manager, context_ids)
    masked.citation_context_lookup = lookup
    masked.citation_context_batch_lookup = batch
    return masked


def _first_item_by_paper(items: list[RetrievedItem]) -> list[RetrievedItem]:
    seen: set[str] = set()
    unique: list[RetrievedItem] = []
    for item in items:
        if item.paper_id in seen:
            continue
        seen.add(item.paper_id)
        unique.append(item)
    return unique


def _configuration(state: AppState, *, k: int, max_pairs: int, seed: int) -> dict[str, object]:
    retriever = state.retriever
    safe_settings = {
        key: value
        for key, value in state.settings.model_dump(mode="json").items()
        if not any(
            secret in key.lower() for secret in ("key", "token", "password", "secret", "url")
        )
    }
    return {
        "settings": safe_settings,
        "k": k,
        "max_pairs": max_pairs,
        "seed": seed,
        "query_masking": True,
        "query_sampling": "seeded sample from all accepted masked citation relationships",
        "held_out_citation_edge": True,
        "held_out_citation_context": True,
        "held_out_context_vectors": True,
        "mask_scope": "all evaluated relationships removed together before retrieval",
        "topic_drift_definition": (
            "nDCG@10 lower than no-graph while a graph-only candidate enters the top-k"
        ),
        "graph_found_first_definition": (
            "no-graph Hit@10 is zero, graph Hit@10 is one, and target is graph-only"
        ),
        "graph_path_definition": (
            "shortest eligible path from the dense seed that produced the candidate"
        ),
        "max_hops": 2,
        "paper_embedding_model": state.settings.paper_embedding_model,
        "cross_encoder_model": state.settings.cross_encoder_model,
        "fusion_weights": dict(retriever.fusion_weights),
        "overfetch_factor": retriever.overfetch_factor,
        "max_per_paper": retriever.max_per_paper,
        "graph_nodes": state.graph.graph.number_of_nodes(),
        "graph_edges": state.graph.graph.number_of_edges(),
    }


def run_graph_ablation(
    output_dir: Path,
    *,
    k: int = 10,
    max_pairs: int = 200,
    seed: int = 42,
    bootstrap_samples: int = 10_000,
    permutations: int = 10_000,
) -> list[Path]:
    if k != 10:
        raise ValueError("graph ablation is fixed at k=10")
    settings = get_settings()
    status("[graph] Loading database, indexes, models, and citation graph")
    state = AppState(settings=settings, engine=init_db(settings))
    if state.active_graph is None:
        raise RuntimeError("graph ablation requires a non-empty citation graph")

    status("[graph] Generating leakage-masked citation query pairs")
    with state.session_factory() as session:
        available_pairs = generate_citation_pairs(session, max_pairs=1_000_000, mask=True)
    if len(available_pairs) <= max_pairs:
        pairs = available_pairs
    else:
        rng = random.Random(seed)
        indexes = sorted(rng.sample(range(len(available_pairs)), max_pairs))
        pairs = [available_pairs[index] for index in indexes]
    if not pairs:
        raise RuntimeError("no leakage-masked citation query pairs are available")

    status(
        f"[graph] Selected {len(pairs):,} of {len(available_pairs):,} available pairs; "
        "masking held-out graph edges and context vectors"
    )
    configuration = _configuration(state, k=k, max_pairs=max_pairs, seed=seed)
    configuration_hash = config_hash(configuration)
    masked_retriever = _masked_retriever(state.retriever, pairs)
    ranked_rows: list[dict[str, object]] = []
    query_rows: list[dict[str, object]] = []
    metrics_by_mode: dict[str, dict[str, dict[str, float]]] = {}
    clusters_by_query = {str(pair["query_id"]): str(pair["citing_paper_id"]) for pair in pairs}
    progress = ProgressLogger("[graph retrieval]", len(pairs) * len(_MODE_LABELS), "runs")
    completed = 0

    for pair in pairs:
        query_id = str(pair["query_id"])
        relevant_ids = {str(value) for value in pair["relevant_paper_ids"]}
        for mode, label in _MODE_LABELS.items():
            if completed == 0:
                status(
                    f"[graph retrieval] Starting query={query_id} mode={label}; "
                    "the first run loads retrieval models"
                )
            items, report = masked_retriever.retrieve_with_diagnostics(
                str(pair["query"]),
                mode=mode,
                top_k=k,
                max_hops=2,
                trace_graph_paths=True,
            )
            unique_items = _first_item_by_paper(items)
            ranked_ids = [item.paper_id for item in unique_items]
            scores = retrieval_metrics_at_k(
                ranked_ids, {paper_id: 1 for paper_id in relevant_ids}, k
            )
            metrics_by_mode.setdefault(label, {})[query_id] = scores
            traces = {trace.candidate_paper_id: trace for trace in report.graph_paths}
            channel_candidates = {
                channel: set(report.candidate_ids.get(channel, []))
                for channel in ("semantic", "sparse", "graph")
            }
            graph_candidates = (
                channel_candidates["graph"]
                - channel_candidates["semantic"]
                - channel_candidates["sparse"]
            )
            target_rank = next(
                (
                    rank
                    for rank, paper_id in enumerate(ranked_ids, start=1)
                    if paper_id in relevant_ids
                ),
                None,
            )
            target_hops = [
                trace.hop_count
                for paper_id, trace in traces.items()
                if paper_id in relevant_ids and paper_id in channel_candidates["graph"]
            ]
            query_rows.append(
                {
                    "query_id": query_id,
                    "citing_paper_id": pair["citing_paper_id"],
                    "query": pair["query"],
                    "configuration": label,
                    "relevance_judgments": json.dumps(sorted(relevant_ids)),
                    "target_rank": target_rank or "",
                    "ndcg_at_10": scores["ndcg_at_k"],
                    "recall_at_10": scores["recall_at_k"],
                    "mrr": scores["mrr"],
                    "hit_at_10": scores["hit_rate_at_k"],
                    "semantic_candidates": report.candidate_counts.get("semantic", 0),
                    "bm25_candidates": report.candidate_counts.get("sparse", 0),
                    "graph_candidates": report.candidate_counts.get("graph", 0),
                    "relevant_graph_hops": min(target_hops) if target_hops else "",
                    "relevant_graph_introduced": bool(relevant_ids & graph_candidates),
                    "degradations": "|".join(report.degradations),
                    "configuration_hash": configuration_hash,
                    "seed": seed,
                }
            )
            completed += 1
            progress.update(completed, detail=f"query={query_id} mode={label}")
            for rank, item in enumerate(unique_items, start=1):
                trace = (
                    traces.get(item.paper_id)
                    if item.paper_id in channel_candidates["graph"]
                    else None
                )
                channels = [
                    label
                    for channel, label in (
                        ("semantic", "semantic"),
                        ("sparse", "bm25"),
                        ("graph", "graph"),
                    )
                    if item.paper_id in channel_candidates[channel]
                ]
                if "cross_encoder" in item.score_breakdown:
                    channels.append("cross_encoder")
                ranked_rows.append(
                    {
                        "query_id": query_id,
                        "citing_paper_id": pair["citing_paper_id"],
                        "configuration": label,
                        "rank": rank,
                        "paper_id": item.paper_id,
                        "is_relevant": item.paper_id in relevant_ids,
                        "score": item.score,
                        "channel_provenance": "|".join(channels),
                        "score_breakdown": json.dumps(item.score_breakdown, sort_keys=True),
                        "graph_introduced": item.paper_id in graph_candidates,
                        "graph_seed_id": trace.seed_paper_id if trace else "",
                        "graph_path": "|".join(trace.paper_ids) if trace else "",
                        "graph_edge_types": "|".join(trace.edge_types) if trace else "",
                        "graph_directions": "|".join(trace.directions) if trace else "",
                        "graph_hops": trace.hop_count if trace else "",
                        "explanation": item.explanation or "",
                        "configuration_hash": configuration_hash,
                        "seed": seed,
                    }
                )

    status(
        f"[graph statistics] Running {bootstrap_samples:,} clustered bootstrap samples and "
        f"{permutations:,} permutations per comparison"
    )
    comparison_rows = _comparison_rows(
        metrics_by_mode,
        clusters_by_query,
        query_rows,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
        permutations=permutations,
    )
    _mark_graph_outcomes(query_rows, ranked_rows)

    ranked_path = output_dir / "graph_ablation_ranked.csv"
    query_path = output_dir / "graph_ablation_queries.csv"
    comparison_path = output_dir / "graph_ablation_summary.csv"
    config_path = output_dir / "graph_ablation_configuration.csv"
    _write_csv(
        ranked_path,
        ranked_rows,
        [
            "query_id",
            "citing_paper_id",
            "configuration",
            "rank",
            "paper_id",
            "is_relevant",
            "score",
            "channel_provenance",
            "score_breakdown",
            "graph_introduced",
            "graph_seed_id",
            "graph_path",
            "graph_edge_types",
            "graph_directions",
            "graph_hops",
            "explanation",
            "topic_drift_failure",
            "configuration_hash",
            "seed",
        ],
    )
    _write_csv(
        query_path,
        query_rows,
        [
            "query_id",
            "citing_paper_id",
            "query",
            "configuration",
            "relevance_judgments",
            "target_rank",
            "ndcg_at_10",
            "recall_at_10",
            "mrr",
            "hit_at_10",
            "semantic_candidates",
            "bm25_candidates",
            "graph_candidates",
            "relevant_graph_hops",
            "relevant_graph_introduced",
            "graph_found_first_relevant",
            "topic_drift_failure",
            "degradations",
            "configuration_hash",
            "seed",
        ],
    )
    _write_csv(
        comparison_path,
        comparison_rows,
        [
            "configuration",
            "baseline_configuration",
            "metric",
            "queries",
            "citing_paper_clusters",
            "mean",
            "baseline_mean",
            "paired_difference",
            "ci_95_lower",
            "ci_95_upper",
            "permutation_p_value",
            "improved",
            "unchanged",
            "worsened",
            "one_hop_queries",
            "one_hop_mean",
            "multi_hop_queries",
            "multi_hop_mean",
            "seed",
            "bootstrap_samples",
            "bootstrap_unit",
            "permutations",
        ],
    )
    _write_csv(
        config_path,
        [
            {"key": key, "value": json.dumps(value, sort_keys=True)}
            for key, value in configuration.items()
        ],
        ["key", "value"],
    )
    paths = [ranked_path, query_path, comparison_path, config_path]
    status(
        f"[graph complete] Wrote {len(ranked_rows):,} ranked rows and "
        f"{len(query_rows):,} query rows to {output_dir}"
    )
    return paths


def _csv_metric(metric: str) -> str:
    return {
        "ndcg_at_k": "ndcg_at_10",
        "recall_at_k": "recall_at_10",
        "mrr": "mrr",
        "hit_rate_at_k": "hit_at_10",
    }[metric]


def _comparison_rows(
    metrics_by_mode: dict[str, dict[str, dict[str, float]]],
    clusters_by_query: dict[str, str],
    query_rows: list[dict[str, object]],
    *,
    seed: int,
    bootstrap_samples: int,
    permutations: int,
) -> list[dict[str, object]]:
    baseline_label = "dense_bm25"
    baseline = metrics_by_mode[baseline_label]
    rows: list[dict[str, object]] = []
    for label in ("dense_bm25_graph", "dense_bm25_graph_rerank"):
        current = metrics_by_mode[label]
        for metric in _METRICS:
            comparison = compare_clustered(
                {query_id: values[metric] for query_id, values in current.items()},
                {query_id: values[metric] for query_id, values in baseline.items()},
                clusters_by_query,
                seed=seed,
                bootstrap_samples=bootstrap_samples,
                permutations=permutations,
            )
            one_hop = [
                _as_float(row[_csv_metric(metric)])
                for row in query_rows
                if row["configuration"] == label and row["relevant_graph_hops"] == 1
            ]
            multi_hop = [
                _as_float(row[_csv_metric(metric)])
                for row in query_rows
                if row["configuration"] == label
                and isinstance(row["relevant_graph_hops"], int)
                and row["relevant_graph_hops"] > 1
            ]
            rows.append(
                {
                    "configuration": label,
                    "baseline_configuration": baseline_label,
                    "metric": metric,
                    "queries": comparison.query_count,
                    "citing_paper_clusters": len(set(clusters_by_query.values())),
                    "mean": comparison.left_mean,
                    "baseline_mean": comparison.right_mean,
                    "paired_difference": comparison.mean_difference,
                    "ci_95_lower": comparison.ci_lower,
                    "ci_95_upper": comparison.ci_upper,
                    "permutation_p_value": comparison.permutation_p_value,
                    "improved": comparison.improved,
                    "unchanged": comparison.unchanged,
                    "worsened": comparison.worsened,
                    "one_hop_queries": len(one_hop),
                    "one_hop_mean": fmean(one_hop) if one_hop else "",
                    "multi_hop_queries": len(multi_hop),
                    "multi_hop_mean": fmean(multi_hop) if multi_hop else "",
                    "seed": seed,
                    "bootstrap_samples": bootstrap_samples,
                    "bootstrap_unit": "citing_paper_cluster",
                    "permutations": permutations,
                }
            )
    return rows


def _mark_graph_outcomes(
    query_rows: list[dict[str, object]], ranked_rows: list[dict[str, object]]
) -> None:
    by_query_mode = {(str(row["query_id"]), str(row["configuration"])): row for row in query_rows}
    ranked_by_query_mode: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in ranked_rows:
        ranked_by_query_mode.setdefault(
            (str(row["query_id"]), str(row["configuration"])), []
        ).append(row)

    query_ids = {str(row["query_id"]) for row in query_rows}
    for query_id in query_ids:
        baseline = by_query_mode[(query_id, "dense_bm25")]
        baseline_hit = _as_float(baseline["hit_at_10"])
        baseline_ndcg = _as_float(baseline["ndcg_at_10"])
        baseline["graph_found_first_relevant"] = False
        baseline["topic_drift_failure"] = False
        for label in ("dense_bm25_graph", "dense_bm25_graph_rerank"):
            row = by_query_mode[(query_id, label)]
            found = (
                baseline_hit == 0.0
                and _as_float(row["hit_at_10"]) > 0.0
                and bool(row["relevant_graph_introduced"])
            )
            ranked_items = ranked_by_query_mode.get((query_id, label), [])
            has_graph_result = any(bool(item["graph_introduced"]) for item in ranked_items)
            drift = has_graph_result and _as_float(row["ndcg_at_10"]) < baseline_ndcg - 1e-12
            row["graph_found_first_relevant"] = found
            row["topic_drift_failure"] = drift
            for ranked in ranked_items:
                ranked["topic_drift_failure"] = bool(drift and ranked["graph_introduced"])
        for ranked in ranked_by_query_mode.get((query_id, "dense_bm25"), []):
            ranked["topic_drift_failure"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("evals"))
    parser.add_argument("--k", type=_positive_int, default=10)
    parser.add_argument("--max-pairs", type=_positive_int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=_positive_int, default=10_000)
    parser.add_argument("--permutations", type=_positive_int, default=10_000)
    args = parser.parse_args()
    for path in run_graph_ablation(
        args.output_dir,
        k=args.k,
        max_pairs=args.max_pairs,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        permutations=args.permutations,
    ):
        print(path)


if __name__ == "__main__":
    main()
