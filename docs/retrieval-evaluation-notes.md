# Retrieval and evaluation notes

## What happens when the LLM searches

Corpus-wide search uses the hybrid retriever:

```text
LLM calls search_corpus
  -> POST /internal/chat-tools/search-corpus
    -> state.retriever.retrieve(mode=hybrid)
      -> retrieve SPECTER semantic candidates
      -> retrieve BM25 keyword candidates
      -> expand through the citation graph, when a graph is available
      -> fuse the candidate rankings
      -> rerank candidates with the cross-encoder
    -> return papers to the LLM
  -> LLM uses the retrieved evidence to produce a cited answer
```

Searching within one selected PDF is scoped to that paper:

```text
LLM calls search_paper
  -> hybrid retrieval filtered to one paper
    -> primarily semantic chunk retrieval and reranking
  -> return passages with section and page provenance
```

The `similar_papers` tool separately combines vector similarity with citation-graph neighbours.

## Important BEIR limitation

Hybrid retrieval is citation-aware when the active corpus has a citation graph. The current BEIR ingestion does not construct one, so the completed BEIR evaluations measured:

```text
SPECTER + BM25 + cross-encoder reranking
```

They did not measure the graph contribution. This distinction must be stated in reports and presentations.

## Current BEIR evidence

At `k=10`, hybrid retrieval remained around 90–110 ms after model warm-up.

- **SciDocs:** hybrid significantly improved Hit Rate and NDCG over BM25, although fusion without reranking performed slightly better than full hybrid.
- **SciFact:** hybrid was slightly better than BM25, but the difference was not statistically significant.
- **TREC-COVID:** hybrid significantly improved ranking quality. NDCG@10 increased from `0.567` to `0.680`, while both systems achieved 100% Hit Rate@10.

These results support the claim that hybrid retrieval can improve ranking quality within sub-second retrieval latency. They do not prove that it is universally better than BM25.

## How to support the capstone proposal

Use three separate evaluations:

1. **BEIR text retrieval**
   - Compare BM25, SPECTER, fusion without reranking, and hybrid.
   - Report NDCG@10, MRR, Hit Rate@10, recall, precision, and latency.

2. **Citation-aware retrieval**
   - Use the proposal's citation-derived query/document pairs.
   - Compare BM25, SPECTER + BM25, SPECTER + BM25 + graph, and full hybrid.
   - Mask gold/test citation edges where necessary to prevent leakage.

3. **End-to-end synthesis**
   - Compare answers generated from BM25 evidence with answers generated from hybrid evidence.
   - Measure answer correctness, citation validity, evidence coverage, hallucination rate, token use, and total latency.

A defensible summary is:

> SciQuery uses hybrid retrieval for LLM tool searches, combining lexical, semantic, citation-graph, and reranking signals. BEIR demonstrates improved ranking quality on two datasets within sub-second latency, while a citation-derived benchmark evaluates the graph-specific contribution.

The proposal's target of "30% more relevant papers" is not currently supported by the measured results. It should remain identified as a proposal target and be replaced by measured outcomes in the final report.

## TREC-COVID at `k=5` versus `k=10`

Hybrid retrieval performed well when returning only five results. Across all 50 TREC-COVID queries, it found at least one relevant result for every query at both cutoffs.

| Cutoff | Hit Rate | Precision | MRR | NDCG | AP | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `k=5` | 100% | 78.4% | 0.884 | 0.712 | 0.725 | 64.7 ms |
| `k=10` | 100% | 75.4% | 0.889 | 0.680 | 0.678 | 89.4 ms |

At `k=5`, the returned set was smaller but more concentrated: precision, NDCG, and AP were higher, latency was lower, and query coverage was unchanged. MRR was nearly identical. For an interface intended to show a concise set of sources, these results favor returning five hybrid results rather than ten.

This is an end-to-end comparison, not a simple truncation of one fixed ranking. `top_k` affects the number of candidates fetched and reranked, and the first five hybrid results differed between the two runs for 31 of 50 queries. The result therefore supports the observed `k=5` configuration, but does not prove that removing the bottom five items from every `k=10` result would improve ranking quality.
