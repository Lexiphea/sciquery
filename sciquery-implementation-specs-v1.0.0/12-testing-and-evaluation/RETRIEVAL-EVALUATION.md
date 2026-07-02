# Retrieval evaluation specification

## Datasets

### Primary 1 — SciFact

Use the BEIR SciFact retrieval task as the established scientific benchmark. It is not computer-science-specific but tests scientific claim/document retrieval with provided relevance judgments. Record the exact dataset version/hash and BEIR implementation revision.

### Primary 2 — SciQuery arXiv citation-context set

Create an in-domain dataset from high-confidence resolved citations in the sealed arXiv corpus. The query is derived from the citation context, and the cited paper is a positive. This tests terminology mismatch and citation-aware discovery within the actual domain.

Minimum final size: 200 query-positive pairs. Target: 1,000+ if corpus/quality permits. Split by citing paper and preferably temporal/category strata so near-duplicate contexts cannot cross tuning/test.

### Secondary — TREC-COVID

Run as a cross-domain robustness diagnostic because it appears in the proposal. It must not determine release acceptance or be represented as target-domain evidence.

## Citation-context dataset construction

1. Select `VERIFIED/HIGH` resolved citation edges with linked contexts.
2. Exclude self-citations for the primary set or report separately.
3. Build query from sentence/paragraph, removing citation markers.
4. Mask/remove cited title, exact arXiv/DOI, author names, distinctive identifier strings, and verbatim bibliography fragments.
5. Reject contexts too short, generic, malformed, or still trivially leaking the target.
6. Create positives from the cited paper; optionally include multiple cited targets when a context genuinely cites multiple works, with clear qrels.
7. Build hard negatives from same-category/year/title-similar retrieved papers not cited, without assuming every uncited paper is irrelevant.
8. Manually audit a stratified sample for query coherence and leakage.
9. Freeze JSONL/qrels and manifest with construction code/config/hashes.

Citation is an implicit relevance signal, not perfect ground truth. Report this limitation and complement it with benchmark/manual audits.

## Variants

- `V0_RANDOM` sanity check;
- `V1_TFIDF_TITLE_ABSTRACT`;
- `V2_BM25_TITLE_ABSTRACT_BODY`;
- `V3_GENERIC_DENSE`;
- `V4_SCIENTIFIC_DENSE`;
- `V5_HYBRID_RRF`;
- `V6_HYBRID_RERANK`;
- `V7_HYBRID_RERANK_GRAPH_CITATION`;
- `V8_FULL_GRAPH_SEMANTIC` optional;
- ablations: no body, no citation contexts, no graph, no rerank, exact versus ANN.

## Metrics

Primary: nDCG@10, Recall@10, Recall@100, MRR@10.  
Secondary: P@5/10, MAP@100, success@K, candidate recall before rerank, latency/resource cost.  
Graph analysis: graph-only relevant discoveries, relevant displacement, path length/direction, effect by seed relevance/degree/category.

## Statistical analysis

- per-query metric values preserved;
- 95% paired bootstrap confidence intervals on deltas;
- paired randomization test or Wilcoxon signed-rank where appropriate;
- effect size and win/tie/loss counts;
- multiple-comparison correction for a large variant matrix;
- no sole reliance on a paired t-test without distribution checks.

## Tuning discipline

Use development splits for model/index/K/threshold/weight selection. Run the final test split only after configuration freeze. Every exploratory run is labeled and cannot be upgraded to “final” after inspecting results.
