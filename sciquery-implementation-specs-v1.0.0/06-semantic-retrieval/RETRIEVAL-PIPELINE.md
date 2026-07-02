# Retrieval pipeline specification

## Query modes

| Mode | Dense | Sparse | Rerank | Graph | Typical use |
|---|---|---|---|---|---|
| `fast` | top 80–100 | top 80–100 | top 20, deadline-aware | optional one-hop, small budget | interactive search, p95 <1 s target |
| `balanced` | top 150 | top 150 | top 50 | one-hop + citation-context features | default research search |
| `deep` | top 300 | top 300 | top 100 | depth up to two, higher node budget | exploratory analysis; asynchronous allowed later |

Exact K values are configuration and benchmark variables. Response size remains bounded independently of candidate size.

## Query normalization

- Unicode NFKC and whitespace normalization;
- preserve punctuation meaningful to model names, formulas, and versions;
- no aggressive stemming before dense embedding;
- sparse tokenizer/analyzer has its own versioned pipeline;
- reject control characters and excessive repeated tokens;
- treat a direct arXiv ID as an identifier lookup plus optional related search;
- language detection is advisory; first release warns/rejects clearly non-English queries according to policy.

## Candidate retrieval

### Dense paper retrieval

Primary representation is title+abstract. Use cosine distance with HNSW. Query embedding uses the model's declared query instruction/adapter when required. Retrieve more than final K to permit filtering, deduplication, reranking, and graph analysis.

### Dense passage retrieval

Optional second channel retrieves chunks for evidence. Paper ranking aggregates top passage scores using a declared method (max plus capped mean of top N). Passage retrieval must not allow one long paper to dominate through chunk count.

### Sparse retrieval

Core profile uses PostgreSQL FTS. Full evaluation uses OpenSearch BM25. Paper title and abstract receive higher field weights than body. Query and document analyzer versions are recorded.

## Fusion

Default RRF score:

`rrf(d) = Σ_i w_i / (k_rrf + rank_i(d))`

where `i` is a retrieval channel, absent candidates contribute zero, `k_rrf` defaults to 60, and channel weights default to 1 until validated. RRF is chosen because raw dense/BM25 scores are not directly calibrated.

Tie-breaking order is deterministic: fused score, best rerank score where present, best source rank, updated date only when explicitly configured, then canonical paper ID.

## Reranking

The cross-encoder input is query plus a bounded paper representation: title, abstract, optional matched passage, and selected metadata. It never receives hundreds of full papers. Scores are stored raw and optionally calibrated on a held-out set. Reranking runs in batches, honors deadline/cancellation, and returns per-item failures without dropping the entire query.

## Graph expansion

Seeds are the top fused/reranked papers before graph expansion. Eligible neighbors come from high-confidence citations and, in deep mode, active semantic edges. Candidate graph features include seed rank, direction, edge confidence, citation-context relevance, path length, independent retrieval evidence, and duplicate-seed support.

A graph-only candidate must meet a minimum textual relevance threshold unless the query explicitly asks for citation lineage/foundational work. This prevents graph popularity from replacing topical relevance.

## Final selection

Final score is a versioned policy, not an implicit formula hidden in code. Initial policy:

- reranker or fused relevance is primary;
- graph feature supplies a capped boost;
- exact identifier/title match supplies a transparent boost;
- optional recency is off by default;
- duplicate versions collapse to canonical paper;
- final result preserves the version used for evidence.

Use max marginal relevance only as an optional diversity experiment; it must not be enabled in baseline comparisons without declaration.
