# Evaluation Runbook

SciQuery ships an evaluation framework covering retrieval quality, citation
extraction quality, synthesis fidelity, context relevance, self-consistency,
load testing, and index memory profiling. These harnesses report measured
results; the targets below are goals, not claims of current performance.

## Metric Targets

| Metric | Target |
|---|---|
| Precision@10 | > 0.80 |
| Recall@10 | > 0.85 |
| Citation F1 | >= 0.85 |
| Hallucination rate | < 5% |
| Retrieval latency | < 100ms |
| End-to-end cited synthesis latency | < 1s |

Retrieval benchmarks report `precision_at_k`, `recall_at_k`, `ndcg_at_k`,
`mrr`, `mean_latency_sec`, plus bootstrap `ndcg_ci95` and `mrr_ci95`.
Citation extraction reports edge-level precision/recall/F1, DOI resolution,
per-field accuracy, and per-field precision/recall/F1.

The original spec's Elasticsearch baseline is deliberately represented here by
in-process pure-Python keyword indexes, TF-IDF and BM25, which are better suited
to single-node evaluation while using the same ranking families.

## Retrieval Benchmarks

`BeirBenchmark` evaluates a BEIR-format dataset directory:

```text
<dataset_dir>/
  corpus.jsonl
  queries.jsonl
  qrels/
    test.tsv
```

Known dataset names are registered in `evaluation/beir_benchmark.py`:
`scifact` and `trec-covid`. Use `scripts/download_beir.py` to fetch them.

`CitationPairsBenchmark` builds query/relevance pairs from resolved citation
links already stored in the database. It uses `Citation.context_sentence` first.
When no context sentence exists, it extracts key phrases from the citing paper's
abstract rather than using the full raw abstract. `generate_citation_pairs`
also supports `require_introduction=True` to keep only citations whose
`section_name` indicates an introduction section.

Run either benchmark through the API:

```bash
curl -X POST http://localhost:8000/evaluate/retrieval \
  -H 'content-type: application/json' \
  -d '{"benchmark": "beir", "dataset_dir": "data/benchmarks/scifact", "mode": "hybrid", "k": 10}'
```

```bash
curl -X POST http://localhost:8000/evaluate/retrieval \
  -H 'content-type: application/json' \
  -d '{"benchmark": "citation_pairs", "mode": "hybrid", "k": 10}'
```

## Retrieval Modes and Ablations

Retrieval modes are defined in `retrieval/base.py`:

- `semantic_only`: dense vector retrieval over chunks, falling back to papers.
- `baseline_bm25`: BM25 keyword retrieval.
- `baseline_tfidf`: TF-IDF keyword retrieval.
- `baseline_dense_general`: dense retrieval over the `general_papers` namespace
  using `Settings.general_embedding_model`.
- `citation_only`: citation-graph neighbors of semantic seeds.
- `graph_expanded`: semantic seeds plus graph expansion, then reranking.
- `hybrid`: semantic + BM25 + graph fusion with reranking.
- `ablation_no_graph`: hybrid without graph signal.
- `ablation_no_reranker`: hybrid without cross-encoder reranking.

`run_ablation(retriever, benchmark, modes, k)` runs a benchmark across modes and
compares each mode against `hybrid`. It reports deltas, paired t-tests for
`precision_at_k`, `recall_at_k`, `ndcg_at_k`, and `mrr`, plus a `ci95` map for
each mode's per-query retrieval metrics.

`run_no_synthesis_ablation` compares full RAG against retrieval-only scoring for
the same query set, so retrieval quality can be separated from cited synthesis
quality.

## Citation Extraction Gold Set

Gold-set tooling lives in `evaluation/citation_quality.py` and
`data/benchmarks/citation_gold/`.

Use `load_citation_gold(path)` to read a JSON file of manually verified papers.
Each paper entry must include `paper_id` or `pdf_path` and a `references` list.
Each reference must include `author`, `title`, `venue`, `year`, and `doi`; use
`null` when a value is genuinely unavailable. See
`data/benchmarks/citation_gold/README.md` and `example.json` for the annotation
shape.

Run citation scoring through the API:

```bash
curl -X POST http://localhost:8000/evaluate/citations \
  -H 'content-type: application/json' \
  -d '{"predicted": [...], "gold": [...]}'
```

## Synthesis, Context, and Consistency

`evaluate_synthesis(results)` reports hallucination rate, citation validity,
support distribution, and refusal count for `SynthesisResult` objects.

`POST /evaluate/context-relevance` embeds citation context sentences and cited
abstracts, then reports mean context relevance and a bootstrap CI:

```bash
curl -X POST http://localhost:8000/evaluate/context-relevance \
  -H 'content-type: application/json' \
  -d '{"records": [{"context_sentence": "Neural retrieval improves search.", "cited_abstract": "Neural retrieval improves search."}]}'
```

`POST /evaluate/self-consistency` samples papers, synthesizes or falls back to
queries from abstracts, and measures whether the original paper is retrieved:

```bash
curl -X POST http://localhost:8000/evaluate/self-consistency \
  -H 'content-type: application/json' \
  -d '{"sample_size": 50, "mode": "hybrid", "k": 10, "seed": 13, "use_llm": false}'
```

The CLI equivalent is `scripts/run_self_consistency.py`.

## Load and Memory Profiling

`run_load_test(request_fn, queries, concurrency=100)` is a Python harness. It
returns latency percentiles, throughput, failure rate, queue-delay metrics, and
RSS memory before/peak/after.

`scripts/profile_index_memory.py` builds synthetic HNSW indexes at fixed corpus
sizes and writes an RSS profile report.

## How to Produce Measured Results

Download BEIR data:

```bash
uv run python scripts/download_beir.py scifact
uv run python scripts/download_beir.py trec-covid
```

Optional download root:

```bash
uv run python scripts/download_beir.py scifact --root data/benchmarks
```

Run BEIR evaluation:

```bash
uv run python scripts/run_beir_eval.py scifact
uv run python scripts/run_beir_eval.py trec-covid --mode hybrid --k 10 --reports-dir reports
```

BEIR evaluation runs in an isolated workdir by default:
`data/benchmarks/<dataset>/workdir/`. The script points SciQuery at a dedicated
`data/`, `index/`, and SQLite database under that directory so benchmark corpus
upserts and HNSW indexes do not touch the production database or index. If the
existing isolated index or database directory is non-empty, the script fails
fast; pass `--reuse` only when you explicitly want to reuse those benchmark
artifacts.

Run self-consistency:

```bash
uv run python scripts/run_self_consistency.py
uv run python scripts/run_self_consistency.py --sample-size 50 --mode hybrid --k 10 --seed 13 --reports-dir reports
```

Add `--use-llm` when the configured LLM provider should generate queries instead
of using abstract-derived fallback queries.

Profile index memory:

```bash
uv run python scripts/profile_index_memory.py
uv run python scripts/profile_index_memory.py --dim 768 --seed 13 --reports-dir reports
```

Run the load-test harness:

```bash
uv run python - <<'PY'
from sciquery.api.container import AppState
from sciquery.evaluation import load_multihop_queries, run_load_test
from sciquery.retrieval import RetrievalMode

state = AppState()
queries = [record["query"] for record in load_multihop_queries()]
stats = run_load_test(
    lambda query: state.retriever.retrieve(query, mode=RetrievalMode.hybrid, top_k=10),
    queries,
    concurrency=100,
)
print(stats)
PY
```

Call the context-relevance endpoint after the API is running:

```bash
curl -X POST http://localhost:8000/evaluate/context-relevance \
  -H 'content-type: application/json' \
  -d '{"records": [{"context_sentence": "A citation context sentence.", "cited_abstract": "The cited paper abstract."}]}'
```

## Persisting and Reporting

`save_run(session, result, ...)` writes an `EvaluationRun` row with
`benchmark_name`, `retrieval_mode`, `embedding_model`, `index_version`, and the
metrics dict. `/evaluate/retrieval` calls it automatically.

For offline reporting:

- `render_report(results)` produces a Markdown metrics table.
- `export_csv(results, path)` writes the same rows to CSV.
- BEIR and self-consistency scripts write Markdown reports under `reports/` by
  default.
