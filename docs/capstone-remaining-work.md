# Capstone Remaining Work

This checklist records everything that is not yet implemented, populated, executed, or
demonstrated against the requirements in
[`Capstone Project-1.pdf`](Capstone%20Project-1.pdf).

Audit basis: current repository and local runtime data as of 2026-07-19. A checked item
should only be marked complete when the corresponding implementation and reproducible
evidence are both available.

## 1. Comparative benchmarking

- [ ] Manually execute all 20 multi-hop queries against Google Scholar.
- [ ] Manually execute all 20 multi-hop queries against Consensus AI.
- [ ] Capture the returned results, answers, citations, execution date, and account/tier
      used for each baseline run.
- [ ] Score the captured baseline outputs for semantic match, cross-paper synthesis,
      citation support, and graph traversal.
- [ ] Replace the predicted baseline behavior in `docs/baseline_comparison.md` with
      measured results, or add a separate measured-results report.
- [ ] Compare SciQuery against the same 20-query set and report per-query successes and
      failure modes.

Current evidence only contains the query set, feature-gap matrix, and predicted baseline
behavior. The baseline document explicitly states that its predictions are not tested
results.

## 2. Corpus and citation graph

- [x] Resolve extracted references to papers in the corpus so citation edges can be built.
      Reference-following expansion resolved 76 citations.
- [x] Rebuild and persist a knowledge graph containing both `CITES` and
      `SEMANTICALLY_SIMILAR_TO` edges. The graph now contains 76 citation edges and 149
      semantic-similarity edges across 178 paper nodes.
- [x] Demonstrate multi-hop retrieval over real citation edges rather than semantic edges
      alone. The citation-only directed graph contains 15 real two-hop paths.
- [ ] Populate enough connected papers to support the 20 lineage-oriented multi-hop
      queries.
- [x] Produce graph-quality statistics, including resolved-reference rate, citation-edge
      count, semantic-edge count, connected components, isolated-node rate, and edge
      confidence distribution. The results are stored in `reports/graph-quality.json`.
- [ ] Decide whether the proposal timeline's 5,000-paper corpus remains a required
      milestone. If it does, expand the current 178-paper corpus to at least 5,000 papers.
      If it does not, document the approved deviation and justify the smaller corpus.
- [ ] Either implement the timeline's fine-tuned citation-extraction model or document the
      approved deviation to the current PyMuPDF-based extraction approach.

The engineering rationale for the connected-corpus and PyMuPDF approaches is recorded
in [`capstone-implementation-deviations.md`](capstone-implementation-deviations.md);
supervisor acceptance is still required.

## 3. Retrieval evaluation

- [ ] Download and prepare the BEIR SciFact dataset.
- [ ] Download and prepare the BEIR TREC-COVID dataset.
- [ ] Build the general-purpose dense baseline index. The current
      `general_papers` namespace is empty.
- [ ] Run SciQuery on SciFact and TREC-COVID using:
  - [ ] Hybrid retrieval.
  - [ ] Semantic-only retrieval.
  - [ ] BM25.
  - [ ] TF-IDF.
  - [ ] General-purpose dense embeddings.
  - [ ] No-graph ablation.
  - [ ] No-reranker ablation.
- [ ] Generate approximately 200 citation-derived query-document pairs. The connected
      corpus now has 76 resolved citations, but it has not yet reached the proposal's
      approximately 200-pair target.
- [ ] Evaluate the citation-derived test set using the same retrieval modes and baselines.
- [ ] Report Precision@K, Recall@K, NDCG@10, and Mean Reciprocal Rank for every dataset
      and retrieval mode.
- [ ] Run paired significance tests for the ablations and report p-values.
- [ ] Report bootstrap 95% confidence intervals for retrieval metrics and metric deltas.
- [ ] Demonstrate whether the required targets are met:
  - [ ] Precision@10 greater than 0.80.
  - [ ] Recall@10 greater than 0.85.
- [ ] Quantify the proposal's expected 30% improvement in relevant-paper discovery
      against the selected baselines.
- [ ] Quantify the proposal's expected 50% reduction in search time against the selected
      baselines.

The evaluation framework and scripts exist, but there are currently no BEIR datasets,
retrieval result reports, or persisted `evaluation_runs`.

## 4. Citation extraction evaluation

- [ ] Create the required gold-standard set of 100 manually verified papers spanning
      multiple venues and PDF/reference formats. Only an example annotation file currently
      exists.
- [ ] Annotate the expected bibliographic fields for every reference: author, title, venue,
      year, and DOI.
- [ ] Run the extraction pipeline on all 100 gold-standard papers.
- [ ] Report edge-level and per-field precision, recall, and F1.
- [ ] Report DOI-resolution accuracy.
- [ ] Categorize errors by missing author, venue parsing, incorrect year, unresolved DOI,
      malformed record, and incorrect link.
- [ ] Add bootstrap 95% confidence intervals to the reported citation-quality metrics.
- [ ] Demonstrate whether citation extraction reaches the required F1 score of at least
      0.85.

## 5. Synthesis and citation-attribution evaluation

- [x] Configure and verify a real synthesis provider for the final evaluation environment.
      Pi subscription authentication completed a live cited-synthesis smoke using
      `gpt-5.6-luna` without an API key.
- [ ] Generate a fixed, reproducible set of multi-paper SciQuery syntheses for evaluation.
- [ ] Recruit or formally assign the required three graduate-student raters.
- [ ] Finalize the rating guide for direct support, indirect support, and unsupported
      claims.
- [ ] Have all three raters independently annotate the same synthesis claims.
- [ ] Compute and report Fleiss' kappa.
- [ ] Demonstrate whether inter-rater reliability exceeds 0.75.
- [ ] Compute and report citation validity, citation completeness, source coverage, and
      hallucination rate.
- [ ] Demonstrate whether hallucination rate is below 5%.
- [ ] Run citation-context relevance evaluation against cited-paper abstracts.
- [ ] Demonstrate whether mean citation-context similarity exceeds 0.70.
- [ ] Report bootstrap 95% confidence intervals for synthesis and context-relevance
      metrics.

The metric functions exist, including Fleiss' kappa and synthesis scoring, but no rater
annotations or measured synthesis-quality report is present.

The live Pi smoke verified schema-valid cited output and persisted retrieval/evidence
provenance. It is an operational check, not a synthesis-quality benchmark.

## 6. Automated usability and system validation

- [ ] Generate 50 natural-language queries from paper abstracts using the configured
      language model.
- [ ] Run the 50-query self-consistency experiment and report Top-1, Top-5, and Top-10
      retrieval rates.
- [ ] Run an end-to-end load test at 100 concurrent queries.
- [ ] Measure and report p50, p95, and p99 API latency.
- [ ] Measure and report throughput, queue delay, error rate, CPU/RSS use, and GPU memory
      where applicable.
- [ ] Measure end-to-end cited-synthesis latency, not retrieval latency alone.
- [ ] Demonstrate whether cited synthesis is returned in under one second, or document the
      measured result and the reason the target was missed.
- [ ] Run the HNSW memory profile at the proposal's planned corpus checkpoints, including
      5,000, 10,000, and 15,000 papers.
- [ ] Record the evaluation hardware, model versions, configuration, dataset hashes,
      random seeds, code commit, and index revision.

The self-consistency, load-test, and memory-profile harnesses exist, but no measured
result artifacts are present.

## 7. Final evaluation deliverables

- [ ] Produce the expert heuristic evaluation report.
- [ ] Produce the synthetic user-simulation report.
- [ ] Produce the 100-concurrent-query load-test report.
- [ ] Produce the citation-extraction evaluation report.
- [ ] Produce the BEIR and citation-pair retrieval benchmark reports.
- [ ] Produce the ablation and statistical-significance report.
- [ ] Produce one comprehensive evaluation report containing quantitative results,
      qualitative findings, limitations, deviations, and failure analysis.
- [ ] Check reproducible report artifacts or manifests into `reports/`. Raw PDFs and large
      benchmark corpora may remain ignored, but the measured results and provenance must
      be version-controlled.
- [ ] Persist final benchmark runs in `evaluation_runs` or export equivalent immutable run
      manifests.
- [ ] Update the feature-gap matrix so SciQuery cells report measured capabilities rather
      than target capabilities.

## 8. Repository readiness

- [x] Fix the formatting gate. All 129 Python files now satisfy Ruff formatting.
- [x] Re-run all required quality gates after the non-benchmark implementation changes:
  - [x] `uv run ruff check`
  - [x] `uv run ruff format --check`
  - [x] `uv run pytest`
  - [x] `docker compose config --quiet`
- [x] Verify the Docker/RQ/Redis deployment with an actual queued ingestion job, not only
      configuration validation and unit tests. An isolated Compose smoke ran a real Redis
      broker, RQ worker, API, and alert receiver.
- [x] Verify that failure alerts reach the configured webhook in a deployed environment.
      The smoke receiver persisted an alert matching the durable failed ingestion job.
- [x] Verify a complete production-like flow: ingest PDF, parse references, resolve
      citations, index content, rebuild the graph, retrieve across graph edges, synthesize
      a cited answer, and persist evaluation provenance. The connected-corpus operator
      flow and Pi synthesis smoke jointly exercise these stages with real arXiv PDFs,
      real graph edges, live Pi output, and persisted search/evidence linkage.
- [x] Update documentation examples and final operating instructions to match the exact
      request schemas and final deployment configuration. The repository now includes
      reproducible connected-corpus, Pi synthesis, and Docker/RQ/alert smoke commands.

## Completion definition

The capstone should not be declared complete merely because the framework and tests
exist. Completion requires:

1. A real connected citation graph.
2. Reproducible benchmark datasets and runs.
3. Measured results for every stated metric and target.
4. Human-rated synthesis evidence where required by the proposal.
5. Final reports with provenance and documented deviations.
6. Passing repository quality gates.
