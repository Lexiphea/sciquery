from sciquery.evaluation.ablation import run_ablation, run_no_synthesis_ablation
from sciquery.evaluation.beir_benchmark import BeirBenchmark, resolve_beir_dataset
from sciquery.evaluation.citation_pairs import (
    CitationPairsBenchmark,
    extract_key_phrases,
    generate_citation_pairs,
    mask_leakage,
)
from sciquery.evaluation.citation_quality import (
    bootstrap_ci,
    evaluate_citation_extraction,
    load_citation_gold,
)
from sciquery.evaluation.context_relevance import evaluate_context_relevance
from sciquery.evaluation.load_test import run_load_test
from sciquery.evaluation.metrics import (
    average_precision_at_k,
    hit_rate_at_k,
    mean_aggregate,
    mean_average_precision,
    mrr,
    ndcg_at_k,
    paired_permutation_test,
    paired_t_test,
    precision_at_k,
    recall_at_k,
)
from sciquery.evaluation.multihop import load_multihop_queries
from sciquery.evaluation.report import (
    config_hash,
    export_csv,
    export_html,
    git_provenance,
    hardware_descriptor,
    render_html,
    render_report,
    save_run,
)
from sciquery.evaluation.self_consistency import run_self_consistency
from sciquery.evaluation.synthesis_eval import evaluate_synthesis, fleiss_kappa

__all__ = [
    "BeirBenchmark",
    "CitationPairsBenchmark",
    "average_precision_at_k",
    "bootstrap_ci",
    "config_hash",
    "evaluate_citation_extraction",
    "evaluate_context_relevance",
    "evaluate_synthesis",
    "export_csv",
    "export_html",
    "extract_key_phrases",
    "fleiss_kappa",
    "generate_citation_pairs",
    "git_provenance",
    "hardware_descriptor",
    "hit_rate_at_k",
    "load_multihop_queries",
    "load_citation_gold",
    "mask_leakage",
    "mean_aggregate",
    "mean_average_precision",
    "mrr",
    "ndcg_at_k",
    "paired_permutation_test",
    "paired_t_test",
    "precision_at_k",
    "recall_at_k",
    "render_html",
    "render_report",
    "resolve_beir_dataset",
    "run_ablation",
    "run_load_test",
    "run_no_synthesis_ablation",
    "run_self_consistency",
    "save_run",
]
