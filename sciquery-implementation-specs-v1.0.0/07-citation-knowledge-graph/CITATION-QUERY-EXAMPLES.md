# Citation query examples

## Foundational work around a topic

1. Text-retrieve high-relevance seed papers.
2. Expand outgoing citations under high-confidence threshold.
3. Count support across independent seeds with degree normalization.
4. Require title/abstract relevance to the query.
5. Return candidates with paths and citation contexts.

## Follow-up literature

Use incoming citations to seeds, filter by submitted date after the seed, then rank by query relevance and multiple-seed support. The system describes these as papers that cite the seed, not necessarily replications or improvements.

## Intersection of methods A and B

Retrieve seeds for each concept, identify papers citing at least one seed from each group, then rerank paper text against the combined query. This operationalizes the proposal example “papers that cite both A and B” without claiming semantic intent solely from edges.

## Contradictions

Graph structure alone cannot identify contradictions. SciQuery may retrieve papers connected by citations and pass relevant result/evaluation passages to synthesis, but the generated output must label contradiction as a model-supported interpretation with source spans. A future stance/claim extraction module is required for robust automated contradiction detection.
