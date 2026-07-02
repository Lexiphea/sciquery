# Metric definitions

For query `q`, ranked list `R_q`, and relevance judgments `rel_q(d)`:

- `Precision@K`: relevant documents in first K divided by K.
- `Recall@K`: relevant documents in first K divided by number of judged relevant documents.
- `MRR@K`: reciprocal rank of first relevant result, zero if none in K.
- `DCG@K`: sum of graded gain discounted by rank; `nDCG@K` divides by ideal DCG.
- `AP@K`: average precision over relevant hits through K; `MAP@K` averages AP across queries.
- `Success@K`: fraction of queries with at least one relevant document in first K.
- candidate recall: fraction of relevant documents present before reranking/final selection.

Undefined cases are handled consistently and documented. Macro averages treat queries equally. Micro metrics are used for extraction field/edge counts and accompanied by macro/per-paper values.

Latency uses wall-clock samples and reports percentiles, not percentile of per-run averages. Throughput excludes failed requests only when error rate is reported alongside. GPU memory uses peak allocated/resident measurement with method stated.

Unsupported-claim rate denominator includes all material claims in verified and partial outputs; failed outputs receive failure/abstention metrics instead of being silently omitted.
