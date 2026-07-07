"""SciQuery evaluation subpackage."""

from sciquery.evaluation.ablation import run_ablation
from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.beir_benchmark import BeirBenchmark
from sciquery.evaluation.citation_pairs import CitationPairsBenchmark, generate_citation_pairs
from sciquery.evaluation.citation_quality import bootstrap_ci, evaluate_citation_extraction
from sciquery.evaluation.load_test import run_load_test
from sciquery.evaluation.metrics import (
    mean_aggregate,
    mrr,
    ndcg_at_k,
    paired_t_test,
    precision_at_k,
    recall_at_k,
    retrieval_metrics_at_k,
)
from sciquery.evaluation.multihop import MultiHopQuery, load_multihop_queries
from sciquery.evaluation.report import export_csv, render_report, save_run
from sciquery.evaluation.synthesis_eval import evaluate_synthesis, fleiss_kappa

__all__ = [
    "BaseBenchmark",
    "BeirBenchmark",
    "CitationPairsBenchmark",
    "EvalResult",
    "MultiHopQuery",
    "bootstrap_ci",
    "evaluate_citation_extraction",
    "evaluate_synthesis",
    "export_csv",
    "fleiss_kappa",
    "generate_citation_pairs",
    "load_multihop_queries",
    "mean_aggregate",
    "mrr",
    "ndcg_at_k",
    "paired_t_test",
    "precision_at_k",
    "recall_at_k",
    "render_report",
    "retrieval_metrics_at_k",
    "run_ablation",
    "run_load_test",
    "save_run",
]
