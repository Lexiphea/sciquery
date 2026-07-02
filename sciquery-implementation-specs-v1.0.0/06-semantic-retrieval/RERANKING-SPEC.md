# Cross-encoder reranking specification

## Input template

```text
[QUERY]
{normalized_query}

[DOCUMENT]
Title: {title}
Abstract: {abstract}
Best passage: {passage_if_enabled}
Year: {year_or_unknown}
Categories: {categories}
```

Metadata such as citation count is excluded from the relevance reranker to avoid conflating popularity with relevance. Graph features are added later and exposed separately.

## Candidate policy

- fast: top 20 when budget permits;
- balanced: top 50;
- deep: top 100;
- truncate document by preserving full title, then abstract, then best passage;
- use a stable token-budget allocation and record truncation.

## Batch and deadline behavior

Group similar lengths, cap total tokens per batch, and start no batch that cannot reasonably finish before the request deadline. A timeout returns fused ranking with `reranker_timeout` diagnostics. Per-item inference errors retain candidates with fused scores and mark missing rerank values.

## Calibration

Raw cross-encoder scores are not assumed comparable across models. The first release can rank by raw score within one query. If scores are blended numerically with graph features, calibrate on held-out data using an explicit method and version. Calibration data cannot overlap final test queries.

## Evaluation

Measure incremental quality and latency over the same fused candidate set. Report the fraction of queries whose top result changes, per-query metric deltas, and error categories where reranking harms relevant niche papers.
