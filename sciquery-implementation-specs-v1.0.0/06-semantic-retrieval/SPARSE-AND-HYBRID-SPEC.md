# Sparse and hybrid retrieval

## PostgreSQL FTS core implementation

Build a paper search document with weighted fields:

- title weight A;
- abstract weight B;
- headings/keywords/categories weight C;
- body chunks weight D.

Use an English configuration and preserve a raw-token field for identifiers/model names. Search combines `websearch_to_tsquery` or a safely constructed query with `ts_rank_cd`. Exact arXiv ID and normalized-title lookups are separate deterministic channels.

## OpenSearch full-profile implementation

Create an immutable index per build with explicit mappings:

- keyword: paper/version IDs, categories, year, readiness, snapshot IDs;
- text: title, abstract, headings, body with declared analyzer;
- stored metadata needed to reconstruct candidate IDs only;
- canonical text remains in PostgreSQL/object storage.

Use BM25 as the baseline with fixed parameters for the primary comparison; parameter tuning occurs on a development split only. Aliases activate a validated build atomically.

## TF-IDF baseline

For the proposal baseline, build a scikit-learn or equivalent TF-IDF matrix over title+abstract with a frozen vocabulary/settings per snapshot. It is an offline evaluation baseline, not necessarily an online service.

## Hybrid experiments

Compare:

1. sparse only;
2. generic dense only;
3. scientific dense only;
4. sparse + scientific dense RRF;
5. hybrid + reranker;
6. hybrid + reranker + graph.

Candidate counts and latency budgets must remain comparable. Report both effectiveness and cost; a better metric achieved by an unbounded candidate pool is not a fair engineering comparison.
