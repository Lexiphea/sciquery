# Evaluation runbook

SciQuery ships an evaluation framework covering retrieval quality, citation
extraction quality, and synthesis fidelity, plus a load-test harness and a
multi-hop query bank. This document explains how to run each piece through the
HTTP API and through the Python API in `sciquery.evaluation`.

## Metric targets

These are the targets the framework is designed to validate. They are goals to
measure against, not achieved results.

| Metric | Target |
|---|---|
| Precision@10 | > 0.80 |
| Recall@10 | > 0.85 |
| Citation F1 | >= 0.85 |
| Hallucination rate | < 5% |
| Retrieval latency | < 1s |

The retrieval benchmarks report `precision_at_k`, `recall_at_k`, `ndcg_at_k`,
`mrr`, and `mean_latency_sec` per run; the citation evaluator reports
`edge_f1`; the synthesis evaluator reports `hallucination_rate`.

## Retrieval benchmarks

Both retrieval benchmarks implement `BaseBenchmark.run(retriever, mode, k)` and
return an `EvalResult` with aggregate `metrics` and a `per_query` breakdown.
Metrics are computed by `sciquery.evaluation.metrics`
(`retrieval_metrics_at_k`, `mean_aggregate`).

### BEIR

`BeirBenchmark` (`evaluation/beir_benchmark.py`) evaluates against a BEIR-format
dataset directory. Expected layout (loaders in `ingestion/beir.py`):

```
<dataset_dir>/
  corpus.jsonl        # one JSON object per line: {"_id", "title", "text", ...}
  queries.jsonl       # one JSON object per line: {"_id", "text"}
  qrels/
    test.tsv          # columns: query-id, corpus-id, score (split defaults to "test")
```

Corpus documents carry their BEIR id in `external_ids["beir_id"]` when ingested.
The benchmark maps retrieved `paper_id`s back to BEIR corpus ids through an
`id_mapper`. The `/evaluate/retrieval` route builds this mapper from papers that
were ingested with a `beir_id`.

Run via the API:

```bash
curl -X POST http://localhost:8000/evaluate/retrieval \
  -H 'content-type: application/json' \
  -d '{"benchmark": "beir", "dataset_dir": "data/benchmarks/scifact", "mode": "hybrid", "k": 10}'
```

`dataset_dir` is required for BEIR; omitting it returns HTTP 422.

Run via Python:

```python
from pathlib import Path
from sciquery.evaluation import BeirBenchmark
from sciquery.retrieval.base import RetrievalMode

benchmark = BeirBenchmark(Path("data/benchmarks/scifact"))
result = benchmark.run(retriever, mode=RetrievalMode.hybrid, k=10)
print(result.metrics)
```

### Citation-derived pairs

`CitationPairsBenchmark` (`evaluation/citation_pairs.py`) builds queries from
resolved citation links in the database. Each pair uses the citation context
sentence (falling back to the citing paper's abstract) as the query and the
cited paper as the single relevant document. `generate_citation_pairs(session,
max_pairs=200)` produces the pairs; the benchmark can also be constructed
directly from a `pairs` sequence.

Run via the API (no dataset directory needed):

```bash
curl -X POST http://localhost:8000/evaluate/retrieval \
  -H 'content-type: application/json' \
  -d '{"benchmark": "citation_pairs", "mode": "hybrid", "k": 10}'
```

## Retrieval modes and ablations

Retrieval modes are defined in `retrieval/base.py`:

- `semantic_only` - dense vector retrieval over chunks (falls back to papers).
- `baseline_bm25` - keyword retrieval only.
- `citation_only` - citation-graph neighbors of semantic seeds.
- `graph_expanded` - semantic seeds plus graph expansion, then reranking.
- `hybrid` - semantic + BM25 + graph fusion with reranking (default).
- `ablation_no_graph` - hybrid without the graph signal.
- `ablation_no_reranker` - hybrid without the cross-encoder reranker.

`run_ablation(retriever, benchmark, modes, k)` (`evaluation/ablation.py`) runs a
benchmark across several modes and compares each against the `hybrid` baseline.
For every mode it reports per-metric deltas versus hybrid and a paired t-test on
per-query nDCG (`ndcg_t_stat`, `ndcg_p_value`); the t-test uses the Student-t
distribution, switching to a normal approximation at n >= 30
(`metrics.paired_t_test`).

```python
from sciquery.evaluation import run_ablation
from sciquery.retrieval.base import RetrievalMode

modes = [
    RetrievalMode.hybrid,
    RetrievalMode.ablation_no_graph,
    RetrievalMode.ablation_no_reranker,
    RetrievalMode.semantic_only,
    RetrievalMode.baseline_bm25,
]
report = run_ablation(retriever, benchmark, modes=modes, k=10)
# report["results"][mode] -> EvalResult; report["comparison"][mode] -> deltas + t-test
```

To run a single mode over the API, set `"mode"` in the `/evaluate/retrieval`
request body.

## Citation-extraction quality

`evaluate_citation_extraction(predicted, gold)`
(`evaluation/citation_quality.py`) scores extracted citation records. Records
are matched by (citing, cited) edge, with a positional fallback. It returns:

- `field_accuracy` for `author`, `title`, `venue`, `year`, `doi`.
- `edge_precision`, `edge_recall`, `edge_f1` over citation edges.
- `doi_resolution_accuracy`.
- a `failure_taxonomy` counting `missing_author`, `wrong_year`,
  `unresolved_doi`, `malformed`, and `wrong_link`.

`bootstrap_ci(values, n_boot, alpha, seed)` provides a bootstrap confidence
interval for any metric sampled per query.

Run via the API:

```bash
curl -X POST http://localhost:8000/evaluate/citations \
  -H 'content-type: application/json' \
  -d '{"predicted": [...], "gold": [...]}'
```

## Synthesis fidelity

`evaluate_synthesis(results)` (`evaluation/synthesis_eval.py`) aggregates
fidelity over a list of `SynthesisResult` objects:

- `hallucination_rate` - mean per-answer unsupported-claim rate (uses each
  result's own `hallucination_rate` when present, otherwise the unsupported
  fraction of its claims).
- `citation_validity_rate` - fraction of claims whose `[S#]` source ids all
  resolve to real sources.
- `support_distribution` over `direct`, `cited_unverified`, and `unsupported`.
- `answers_refused` - count of refusals or empty answers.

Claim-level support is produced upstream by the synthesis `CitationEnforcer`
(`synthesis/enforcement.py`), which splits the answer into sentences, requires a
valid `[S#]` citation on each, and marks a claim `direct` only when its content
words overlap the cited source text above a threshold, otherwise
`cited_unverified` or `unsupported`. `fleiss_kappa(ratings_matrix)` is available
for inter-rater agreement on human-labeled ratings.

Run via the API:

```bash
curl -X POST http://localhost:8000/evaluate/synthesis \
  -H 'content-type: application/json' \
  -d '{"results": [ ... SynthesisResult objects ... ]}'
```

## Load test

`run_load_test(request_fn, queries, concurrency=100)`
(`evaluation/load_test.py`) drives `request_fn` over the query list with a
thread pool and returns latency percentiles (`p50_latency`, `p95_latency`,
`p99_latency`), `throughput_qps`, `failure_rate`, queue-delay statistics, and
totals. It is a Python-only harness (no HTTP route); point `request_fn` at the
retrieval or synthesis call you want to profile.

```python
from sciquery.evaluation import run_load_test

stats = run_load_test(
    lambda q: retriever.retrieve(q, mode=RetrievalMode.hybrid, top_k=10),
    queries=my_queries,
    concurrency=100,
)
```

## Multi-hop query bank

`data/benchmarks/multihop_queries.json` holds 20 compositional,
lineage-oriented research questions (`mh-001` through `mh-020`). Each record has
`id`, `query`, `topic`, `difficulty` (`easy` / `medium` / `hard`),
`expected_capabilities`, and `notes`. Every item declares the same capability
profile: `semantic_search`, `citation_traversal`, `multi_hop`, `synthesis`, and
`citation_attribution`.

Load and validate the bank with `load_multihop_queries(path)`
(`evaluation/multihop.py`), which enforces required fields, valid difficulties,
and valid capabilities.

```python
from sciquery.evaluation import load_multihop_queries

queries = load_multihop_queries()  # defaults to data/benchmarks/multihop_queries.json
```

The expected per-capability behavior of external baselines on this bank is
analyzed in `docs/baseline_comparison.md`, with the capability matrix in
`reports/feature_gap_matrix.csv` (capabilities as rows; `google_scholar`,
`semantic_scholar`, `consensus_ai`, and `sciquery_target` as columns). Those are
analytic predictions, not measured results.

## Persisting and reporting results

`save_run(session, result, ...)` (`evaluation/report.py`) writes an
`EvaluationRun` row to the database (`evaluation_runs` table) capturing
`benchmark_name`, `retrieval_mode`, `embedding_model`, `index_version`, and the
`metrics` dict. The `/evaluate/retrieval` route calls `save_run` automatically
after each benchmark, recording the active embedding model.

For offline reporting over a collection of results:

- `render_report(results)` produces a Markdown metrics table.
- `export_csv(results, path)` writes the same rows to CSV (used for outputs
  under `reports/`).
