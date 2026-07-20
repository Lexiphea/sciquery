# SciQuery Part 2 Implementation Plan

## 1. Document purpose

This plan defines the engineering work that remains for SciQuery Part 2.

The proposal in `docs/Capstone Project-1.pdf` is a historical source. Do not edit the proposal. Do not use its numeric targets as automatic release gates.

This plan uses ASD-STE100 principles:

- Use short sentences.
- Use one instruction for each step.
- Use the same term for the same item.
- Use active voice.
- Define abbreviations before use.
- Do not use vague words such as *adequate*, *normal*, *usually*, or *as needed*.

This document is an implementation plan. It is not the final evaluation report.

## 2. Requirement words

The following words have fixed meanings in this plan:

- **MUST** identifies required engineering work.
- **MUST NOT** identifies prohibited work.
- **SHOULD** identifies recommended work.
- **MAY** identifies optional work.
- **STOP** identifies a condition that blocks the next phase.
- **PASS** identifies an acceptance condition.

## 3. Scope

### 3.1 Required scope

Complete these workstreams:

1. Correct paper-level retrieval metrics.
2. Validate Benchmarking IR (BEIR) datasets before each run.
3. Produce clean and reproducible BEIR evidence.
4. Enforce corpus, index, and graph generation consistency.
5. Record graph traversal diagnostics.
6. Create a leakage-controlled citation benchmark.
7. Add a real two-hop integration test.
8. Make corpus expansion retryable and resumable.
9. Record reference-resolution provenance.
10. Compare the full retriever with the strongest simple baseline.
11. Export one canonical evidence bundle for each evaluation run.

### 3.2 Work that is not required for Part 2

Do not block Part 2 on these items:

- A 5,000-paper corpus.
- A human synthesis study.
- A Google Scholar or Consensus experiment.
- A fine-tuned citation model.
- A positive graph result.
- A fixed Precision@10 or Recall@10 target.
- Sub-100 ms hybrid retrieval.
- Sub-second cited synthesis.
- A rewrite of the proposal.

A negative graph result is valid. The implementation MUST report the result without concealment.

### 3.3 Product boundary

Do not remove multiple evidence passages from the user-facing search and synthesis flow.

Apply paper-level deduplication only to paper-level evaluation rankings. Keep passage-level evidence for synthesis.

## 4. Fixed engineering decisions

### D-01: Evaluation unit

Use one paper as one retrieval result for all paper-level metrics.

Keep only the highest-ranked occurrence of each paper. Perform this operation before the cutoff at `k`.

### D-02: BEIR purpose

Use BEIR to evaluate text retrieval. Do not use BEIR to claim citation-graph benefit unless the run has a declared external graph.

### D-03: Graph purpose

Use a separate citation benchmark to evaluate graph retrieval. Remove held-out citation edges and held-out citation contexts from all comparison cohorts.

Include every accepted held-out pair in the product-representative default-decision cohort. Keep target-paper text equally available to graph and no-graph modes in this cohort.

Also run a mechanistic cohort that admits only pairs with a verified alternate path from a frozen no-graph seed and removes target-paper text from text retrieval structures. Give graph credit only when the recorded traversal reaches the target through that alternate path. Do not use the mechanistic cohort to select the product default. Report alternate-path eligibility for the full product-representative cohort.

### D-04: Baseline

Use `baseline_dense_general` and `baseline_bm25` as primary simple baselines. Select one global simple baseline by NDCG@10 on the frozen citation development split. Freeze that choice before any final citation or BEIR test result is inspected.

BEIR SciFact and TREC-COVID provide test-only evidence in this plan. Do not use either official test set to select a baseline or tune a mode. Report both simple baselines on BEIR even after the global baseline is frozen.

### D-05: Canonical evidence

Use schema-versioned JSON as the canonical evaluation artifact. Generate Markdown and HTML from the JSON artifact.

### D-06: Failure behavior

Abort an evaluation when a required artifact is missing or inconsistent. Do not silently use a degraded mode in a final run.

### D-07: Maintenance and activation

Build and validate database, index, and graph changes in a staging generation while the old generation remains searchable.

Acquire the exclusive maintenance lock only for `CURRENT` replacement, handle reopening, and the bounded activation canary. Reject search requests with HTTP 503 only during this bounded activation window.

Keep the last verified sealed generation for pointer rollback. Activate a new artifact generation only after all consistency checks pass.

## 5. Current implementation points

The plan starts from the current repository state. Do not replace working scaffolding with parallel implementations.

Current deltas are:

- Phase 1 is partly implemented. `_dedupe_ranked()` already exists and is used by `recall_at_k()`, `ndcg_at_k()`, and `average_precision_at_k()`. Add the public helper or rename the existing helper. Apply it to `precision_at_k()` and `mrr()`. Add `mrr_at_k()`. `ap_at_k()` already exists. Add it to `RETRIEVAL_METRICS`.
- Phase 2 has persistence scaffolding. `EvaluationRun` already stores the commit, dirty state, dataset hash, configuration hash, seed, hardware, and corpus snapshot ID. Extend this model and export it through the canonical manifest. Do not create duplicate fields.
- The current working tree contains partial Phase 3 work. It adds work-directory preflight, BEIR ingest and mapping checks, index-readiness checks, `--reuse` gates, judged-query filtering, and five tests. Review and retain correct changes. The `--final` flow, canonical manifest, and `reports/final/` bundle still remain.
- Phase 4 is a new subsystem. The repository has no generation directory, `CURRENT` pointer, staging generation, or maintenance lock. Budget design, migration, storage, and integration work before scheduling Phases 6, 8, or 9.
- Phase 5 already has `retrieve_with_diagnostics()` and `RetrievalReport`. Extend them with a graph path trace. Do not add a second diagnostics entry point.
- Phase 9 already has citation resolution method and confidence fields, edge resolver method, a combined parser/resolver revision marker, and ambiguity parameters. Add a distinct persisted resolver revision, the remaining provenance fields, and backfill rules.
- Citation extraction evaluation is a separate non-blocking workstream. Preserve `citation_gold` data and `scripts/run_citation_extraction_eval.py`. Report its field-level F1 separately from retrieval evidence.

Use these files as the initial change points:

| Area | Current file |
| --- | --- |
| Retrieval metrics | `src/sciquery/evaluation/metrics.py` |
| BEIR benchmark | `src/sciquery/evaluation/beir_benchmark.py` |
| Citation benchmark | `src/sciquery/evaluation/citation_pairs.py` |
| Ablation statistics | `src/sciquery/evaluation/ablation.py` |
| Evaluation result schema | `src/sciquery/evaluation/base.py` |
| Report output | `src/sciquery/evaluation/report.py` |
| BEIR runner | `scripts/run_beir_eval.py` |
| Multi-hop query loader | `src/sciquery/evaluation/multihop.py` |
| Retrieval diagnostics | `src/sciquery/retrieval/base.py` |
| Retrieval execution | `src/sciquery/retrieval/service.py` |
| Graph traversal | `src/sciquery/graph/knowledge_graph.py` |
| Graph build | `src/sciquery/graph/builder.py` |
| Corpus snapshots | `src/sciquery/models.py` |
| Database upgrades | `src/sciquery/db.py` |
| Index management | `src/sciquery/index/manager.py` |
| Full index rebuild | `src/sciquery/ingestion/pipeline.py` |
| Expansion adapter | `src/sciquery/ingestion/expand.py` |
| Ingestion jobs | `src/sciquery/ingestion/jobs.py` |
| Ingestion API | `src/sciquery/api/routes/ingest.py` |
| Internal citation resolution | `src/sciquery/api/routes/ingest.py` |
| External metadata resolution | `src/sciquery/parsing/resolve.py` |
| Existing metric tests | `tests/test_evaluation.py` |
| Existing BEIR runner tests | `tests/test_run_beir_eval_script.py` |
| Existing graph tests | `tests/test_graph_subsystem.py` |
| Existing retrieval tests | `tests/test_retrieval_subsystem.py` |
| Existing expansion tests | `tests/test_ingestion_expand.py` |
| Existing database tests | `tests/test_db.py` |

## 6. Delivery sequence

Complete the phases in this order:

```text
Phase 0: Preserve the baseline
  -> Phase 1: Correct paper-level metrics
    -> Phase 2: Add dataset integrity and evidence manifests
      -> Phase 3: Run a clean BEIR canary
        -> Phase 4: Enforce artifact generations
          -> Phase 5: Add graph diagnostics
            -> Phase 6: Build the citation holdout benchmark
              -> Phase 7: Add multi-hop integration
                -> Phase 8: Make expansion resumable
                  -> Phase 9: Add resolution provenance
                    -> Phase 10: Run the comparison matrix
                      -> Phase 11: Close Part 2
```

Do not start an expensive benchmark before Phases 1 and 2 pass.

Do not interpret graph quality before Phases 5 and 6 pass.

## 7. Phase 0 — Preserve the baseline

### 7.1 Objective

Preserve current data and label current reports as exploratory evidence.

### 7.2 Instructions

1. Record the current Git commit.
2. Record the current dirty state.
3. Run `docker compose stop api worker`. Do not run a standalone ingestion or maintenance command until step 13 completes.
4. Use `fuser` for the database and graph files and `lsof +D` for the index directory. STOP if any process still has an active artifact open. Phase 0 does not depend on the Phase 4 lock.
5. Use the SQLite online backup API to copy `data/sciquery.db` to a timestamped backup under `data/backups/`.
6. Copy the active index directory to the same backup set.
7. Copy the active graph artifact to the same backup set.
8. Hash the source index and graph before and after copying. STOP if either source hash changes.
9. Record SHA-256 hashes for all backup files. Record legacy artifact labels when they exist. Do not require generation IDs before Phase 4.
10. Restore the backup into a temporary directory.
11. Run a database integrity check and the source-versus-restored search canary defined below.
12. Run `docker compose up -d api worker` only after backup validation completes.
13. Permit standalone ingestion and maintenance commands only after the application health check passes.
14. Do not delete the current files in `reports/`.
15. Do not use current retrieval reports as final evidence.
16. Create `reports/final/` for new compact artifacts.
17. Update `.gitignore` to permit files under `reports/final/`.
18. Keep raw corpora, databases, and index files ignored.
19. Add `basedpyright` to the development dependency group in `pyproject.toml`.
20. Set `typeCheckingMode = "standard"` in the checked-in Basedpyright configuration.
21. Create `docs/part2-typecheck-scope.txt` with one Python path per line. Include every Python file touched by a Part 2 pull request. Update the file in each phase.
22. Record full-repository diagnostics as a non-blocking debt baseline.
23. Add `scripts/prepare_part2_baseline.py`.
24. Make the script accept `--db`, `--index-dir`, optional `--graph`, and `--output-dir`.
25. Make the script create `backup-manifest.json` with source paths, commit, dirty state, hashes, byte counts, source-hash rechecks, and legacy labels.
26. Make the script restore into `<output-dir>/restore-canary/` and run `PRAGMA integrity_check`.
27. Run the query `graph neural networks` at `k=10` against the quiesced source and restored copy. Record both ranked paper-ID lists and scores. Require identical paper IDs and absolute score differences no greater than `1e-6`.
28. When a graph exists, also require the source and restored graph canary to return the same path paper IDs and stable edge IDs.
29. Return nonzero when a source is missing, a source changes during copy, a copied hash differs, integrity check fails, or a canary comparison fails.
30. Regenerate `uv.lock`.

Use these `.gitignore` rules:

```gitignore
reports/*
!reports/.gitkeep
!reports/feature_gap_matrix.csv
!reports/corpus-expansion.json
!reports/graph-quality.json
!reports/final/
!reports/final/**
```

### 7.3 Baseline commands

```bash
git rev-parse HEAD
git status --short
docker compose stop api worker
test -z "$(fuser data/sciquery.db 2>/dev/null)"
test -z "$(lsof -t +D data/index 2>/dev/null)"
# Repeat the fuser check for the active graph path when one exists.
uv run python scripts/prepare_part2_baseline.py \
  --db data/sciquery.db \
  --index-dir data/index \
  --output-dir data/backups/part2-<timestamp>
# Add --graph <active-graph-path> only when an active graph exists.
docker compose up -d api worker
uv run ruff check
uv run ruff format --check
xargs uv run basedpyright < docs/part2-typecheck-scope.txt
uv run pytest
```

Do not claim a repository-wide type-check pass from this scoped command. The scope file is the auditable Part 2 gate.

### 7.4 Acceptance

PASS when all conditions are true:

- The database backup exists.
- The index backup exists.
- The graph backup exists, if an active graph exists.
- The backup hashes and available legacy artifact labels exist.
- The restored database passes `PRAGMA integrity_check`.
- The restored search canary passes.
- The commit and dirty state are recorded.
- `basedpyright` is present in `pyproject.toml` and `uv.lock`.
- `docs/part2-typecheck-scope.txt` exists and `typeCheckingMode` is `standard`.
- Existing diagnostics outside that scope are recorded as non-blocking debt.
- The existing test suite result is recorded.

STOP if a backup cannot be read after creation.

### 7.5 Commit

Use this commit message:

```text
chore: prepare part 2 evidence workspace
```

## 8. Phase 1 — Correct paper-level retrieval metrics

### 8.1 Objective

Make all retrieval metrics use the same unique-paper ranking.

### 8.2 Required code changes

Reuse the existing `_dedupe_ranked()` behavior. Rename it to the public helper below or make the public helper its only implementation. Do not add a second deduplication algorithm.

Modify these files:

- `src/sciquery/evaluation/metrics.py`
- `src/sciquery/evaluation/beir_benchmark.py`
- `src/sciquery/evaluation/citation_pairs.py`
- `tests/test_evaluation.py`

Modify `src/sciquery/evaluation/ablation.py` only if it creates a ranking independently.

### 8.3 Ranking helper

Add this public helper to `src/sciquery/evaluation/metrics.py`:

```python
def unique_paper_ranking(ranked_paper_ids: Sequence[str]) -> list[str]:
    """Return the first occurrence of each paper ID in rank order."""
```

The helper MUST satisfy these rules:

1. Preserve the first occurrence.
2. Preserve input order.
3. Remove later occurrences.
4. Do not remove an empty string unless the caller rejects it.
5. Return a new list.
6. Do not apply `k` in the helper.

### 8.4 Metric behavior

Apply `unique_paper_ranking()` before the cutoff in these functions:

- `precision_at_k()`
- `recall_at_k()`
- `ndcg_at_k()`
- `average_precision_at_k()`

Apply `unique_paper_ranking()` before rank inspection in the existing unbounded `mrr()` function.

Add `mrr_at_k(ranked_paper_ids, qrels, k)`. Deduplicate first. Apply `k` second. Use `mrr_at_k()` in `retrieval_metrics_at_k()`.

Store the deduplicated ranking in each `EvalResult.per_query` entry. Use the field name `ranked_paper_ids`.

Keep `ranked_doc_ids` for one compatibility release only if an existing consumer requires it. If you keep it, set it to the same unique-paper list and mark it deprecated in code comments.

### 8.5 Required tests

Add these exact cases to `tests/test_evaluation.py`:

| Ranked IDs | Relevant IDs | k | Expected result |
| --- | --- | ---: | --- |
| `[]` | `p1` | 10 | All metrics are `0.0` |
| `p1,p1` | `p1` | 2 | Precision is `0.5` |
| `x,x,p1` | `p1` | 2 | MRR is `0.5` |
| `x,x,p1` | `p1` | 2 | Recall is `1.0` |
| `p1,p1,p2` | `p1,p2` | 2 | Recall is `1.0` |
| `p2,p1,p2` | `p1` | 2 | Ranking is `p2,p1` |
| `p1,p2` | `p1` | 2 | Results do not change |
| ten distinct nonrelevant IDs, then `p1` | `p1` | 10 | MRR@10 is `0.0` |

Add a property-style test with generated duplicate sequences. Compare the result with a simple trusted reference function in the test file.

Add an invariant for citation-pair data with one relevant paper:

```text
Precision@10 = Recall@10 / 10
```

### 8.6 Compatibility rule

Do not change the result list that the synthesizer receives. Change only the ranking that evaluation code sends to metric functions.

### 8.7 Validation

```bash
uv run pytest tests/test_evaluation.py
uv run pytest tests/test_retrieval_subsystem.py
uv run ruff check src/sciquery/evaluation tests/test_evaluation.py
xargs uv run basedpyright < docs/part2-typecheck-scope.txt
```

### 8.8 Acceptance

PASS when all conditions are true:

- All metric functions use a unique-paper ranking.
- Duplicate passages do not consume cutoff slots.
- All table cases pass.
- Existing no-duplicate metric tests do not change.
- User-facing passage retrieval does not change.

STOP if any benchmark runs before this phase passes.

### 8.9 Report invalidation

Mark all existing retrieval reports as exploratory. Do not convert old metric values to new values.

### 8.10 Commit

```text
fix: normalize paper-level retrieval metrics
```

## 9. Phase 2 — Add dataset integrity and evidence manifests

### 9.1 Objective

Make each run reproducible from its input files and configuration. Extend the existing `EvaluationRun` persistence fields instead of duplicating them.

### 9.2 New module

Create:

```text
src/sciquery/evaluation/manifest.py
```

Use Pydantic models. Use one top-level model named `EvaluationRunManifest`.

Use schema version `1`.

### 9.3 Required manifest fields

The manifest MUST contain these fields:

```json
{
  "schema_version": 1,
  "run_id": "uuid",
  "run_kind": "retrieval|citation|multihop|load",
  "status": "exploratory|final|failed|invalid",
  "started_at": "RFC3339",
  "completed_at": "RFC3339|null",
  "command": ["argv", "items"],
  "code": {
    "commit": "hex",
    "dirty": false
  },
  "dataset": {
    "name": "string",
    "split": "string",
    "files": [{"path": "relative/path", "sha256": "hex", "bytes": 0}],
    "manifest_sha256": "hex",
    "counts": {
      "corpus": 0,
      "queries": 0,
      "qrels": 0,
      "evaluated_queries": 0,
      "excluded_queries": 0
    }
  },
  "corpus": {
    "snapshot_id": "string|null",
    "manifest_sha256": "hex",
    "paper_count": 0
  },
  "configuration": {
    "sha256": "hex",
    "effective": {
      "modes": ["mode"],
      "semantic_candidates": 0,
      "sparse_candidates": 0,
      "graph_seed_k": 10,
      "graph_max_hops": 0,
      "graph_candidate_budget": 0,
      "reranker_candidates": 0,
      "fusion_weights": {"channel": 0.0}
    }
  },
  "models": [{
    "role": "string",
    "name": "string",
    "revision": "hex|test",
    "dimension": 0,
    "artifact_sha256": "hex"
  }],
  "indexes": [{
    "namespace": "string",
    "implementation": "string",
    "generation_id": "string",
    "member_count": 0,
    "parameters": {"name": "value"},
    "manifest_sha256": "hex"
  }],
  "graph": {
    "available": false,
    "required": false,
    "generation_id": null,
    "manifest_sha256": null
  },
  "load": null,
  "resource_preflight": null,
  "citation_split": null,
  "holdout": null,
  "statistics": null,
  "latency": null,
  "decision": null,
  "method": {
    "seed": 42,
    "k": 10,
    "bootstrap_samples": 10000,
    "latency_protocol_revision": "part2-v1",
    "latency_warmup_queries": 20,
    "latency_repetitions": 7,
    "latency_concurrency": 1
  },
  "hardware": {
    "cpu_model": "string",
    "physical_cores": 0,
    "logical_cores": 0,
    "ram_bytes": 0,
    "accelerator": "string|null",
    "accelerator_memory_bytes": 0,
    "storage_type": "string",
    "filesystem": "string",
    "cpu_governor": "string",
    "hostname_hash": "hex"
  },
  "software": {
    "os": "string",
    "kernel": "string",
    "python": "string",
    "torch": "string|null",
    "faiss": "string|null",
    "sqlite": "string",
    "container_image": "string|null",
    "accelerator_driver": "string|null",
    "accelerator_runtime": "string|null",
    "thread_environment": {
      "omp_num_threads": "string|null",
      "mkl_num_threads": "string|null",
      "openblas_num_threads": "string|null",
      "torch_num_threads": 0
    }
  },
  "outputs": [],
  "failures": []
}
```

Define all manifest collections as Pydantic submodels with unknown fields rejected. Do not leave placeholder objects in a final schema. The effective configuration MUST contain every setting read by the selected retrieval modes; reject a final run when a consumed setting is absent.

- `run_kind=retrieval` means a text or hybrid retrieval matrix.
- `run_kind=citation` means the held-out citation benchmark.
- `run_kind=multihop` means the cited-synthesis benchmark.
Use these exact submodel contracts. `str` fields are non-empty. Hash fields are 64 lowercase hexadecimal characters. Counts and byte values are nonnegative integers.

- `LoadRecord`: `acquisition_job_id: str`, `source_adapter_revision: str`, `requested_ids_sha256: str`, `staged_generation_id: str`, `activated_generation_id: str | None`, and `terminal_counts: dict[TerminalItemStatus, int]`. `TerminalItemStatus` is `processed|not_found|invalid_id|quarantined|retry_exhausted`.
- `ResourcePreflight`: `source_document_count: int`, `estimated_embedding_calls: int`, `staged_database_bytes: int`, `staged_index_bytes: int`, `staged_graph_bytes: int`, `temporary_download_bytes: int`, `required_free_bytes: int`, `available_free_bytes: int`, `safety_multiplier: Literal[1.25]`, and `passed: bool`.
- `CitationSplitRecord`: `schema_version: Literal[1]`, `artifact_sha256: str`, `seed: int`, `assignment_rule: Literal["sha256-group-30-70-v1"]`, `development_queries: int`, `test_queries: int`, `development_groups: int`, `test_groups: int`, and typed overlap counts for citing papers, cited papers, citation fingerprints, context hashes, and connected components.
- `HoldoutRecord`: `parent_generation_id: str`, `derived_generation_id: str`, `cohort: Literal["default_decision", "mechanistic"]`, `held_out_pair_fingerprints: list[str]`, `removed_artifacts: list[OutputArtifact]`, `target_text_policy: Literal["available", "removed"]`, `seed_policy: Literal["ablation_no_graph_top_10_v1"]`, `eligible_pairs: int`, and `ineligible_pairs: int`.
- `StatisticsRecord`: `primary_estimand: str`, `secondary_families: list[str]`, `cluster_unit: Literal["citing_paper"]`, `bootstrap_method: Literal["percentile_cluster_v1"]`, `bootstrap_samples: int`, `power_analysis: PowerAnalysisRecord`, `required_clusters: int`, and `correction_method: Literal["holm"]`.
- `PowerAnalysisRecord`: `code_revision: str`, `seed: int`, `target_ndcg_delta: float`, `target_discovery_rate: float`, `target_power: float`, `outer_trials: int`, `inner_bootstrap_samples: int`, `candidate_cluster_counts: list[int]`, `required_clusters: int | None`, and `passed: bool`.
- `LatencyRecord`: `protocol_revision: Literal["part2-v1"]`, `query_order_sha256: str`, `mode_schedule: list[list[str]]`, `raw_observations_path: str`, `cache_policy: Literal["warm"]`, `validity_thresholds: dict[str, float]`, `valid: bool`, and `invalidation_reasons: list[str]`.
- `DecisionRecord`: `cohort: Literal["default_decision"]`, `left_mode: str`, `right_mode: str`, `metric: Literal["ndcg_at_10"]`, `effectiveness_lower_bound: float`, `discovery_lower_bound: float`, `latency_ratio: float | None`, `selected_default: str`, and `reason_code: str`.
- `OutputArtifact`: `path: str`, `media_type: str`, `bytes: int`, and `sha256: str`.
- `FailureRecord`: `check_code: str`, `message: str`, `phase: str`, and `timestamp: datetime`.

`load` is required only for `run_kind=load`. `citation_split`, `holdout`, `statistics`, and `decision` are required for `run_kind=citation`. `latency` is required for every final retrieval or citation run. `resource_preflight` is required for every run that ingests or builds artifacts. Fields that are not applicable MUST be `null`. `outputs` is `list[OutputArtifact]`. `failures` is `list[FailureRecord]`.

- Each `models` item MUST contain role, name, pinned revision, dimension, and local artifact hash.
- Each `indexes` item MUST contain namespace, implementation, generation ID, member count, parameters, and manifest hash.

Do not store secrets. Redact tokens, passwords, cookies, and provider credentials.

### 9.4 Hash rules

Use SHA-256 for all hashes.

Hash file bytes. Do not hash only identifiers.

For a directory manifest:

1. Sort files by relative path.
2. Hash each file.
3. Create one canonical JSON array of path, hash, and byte count.
4. Serialize with sorted keys and compact separators.
5. Hash the serialized bytes.

For BEIR, hash these files separately:

- `corpus.jsonl`
- `queries.jsonl`
- `qrels/<split>.tsv`

### 9.5 BEIR integrity checks

Add a validation function to `src/sciquery/evaluation/beir_benchmark.py` or `manifest.py`.

The function MUST reject these conditions:

- A duplicate corpus ID.
- A duplicate query ID.
- A duplicate `(query_id, document_id)` qrel pair.
- Conflicting relevance values for one qrel pair.
- A qrel query ID that does not exist.
- A qrel document ID that does not exist.
- An evaluated query without at least one positive relevance value.
- An empty evaluated query set.
- An internal paper ID without a BEIR ID.
- Two internal paper IDs with the same BEIR ID.
- A source corpus ID without one internal paper ID.

Define the evaluated query set as queries with at least one qrel value greater than zero. Export included and excluded query IDs.

Return a structured count object. Include the count object in the manifest.

### 9.6 Model revisions

Add these settings to `src/sciquery/config.py`:

- `paper_embedding_revision`
- `general_embedding_revision`
- `reranker_revision`

Use a pinned Hugging Face commit SHA for each production model. Pass the revision to each model loader. Store the model name, revision, dimension, and local artifact hash in `EmbeddingRegistry` or the artifact-generation manifest.

Use revision value `test` for deterministic test doubles. Do not use a moving branch name such as `main` in a final run.

### 9.7 Final-run rules

Add `--final` to evaluation scripts.

When `--final` is active:

- Reject a dirty tree without exception.
- Reject a missing model revision.
- Reject a missing dataset hash.
- Reject a missing per-query output.
- Reject a manifest mismatch.

### 9.8 Output layout

Use this directory layout:

```text
reports/final/<run-id>/
  manifest.json
  results.json
  per-query.jsonl
  report.md
  report.html
  checksums.sha256
```

Write the temporary directory under `reports/final/` so the temporary and final paths are on the same filesystem. Assert equal device IDs before rename. Stop if the assertion fails. Rename the directory after all files pass validation.

### 9.9 Tests

Add tests for:

- Stable hashes with stable input.
- A changed file hash after one byte changes.
- A changed `dataset.manifest_sha256` after one byte changes.
- Fixed `run_id` and timestamps during the one-byte mutation test.
- Stable directory ordering.
- Secret redaction.
- Duplicate corpus IDs.
- Duplicate query IDs.
- Missing qrel documents.
- Dirty final runs.
- Incomplete output directories.
- Missing or nonpositive resource estimates.
- Insufficient free space exits before the first database or artifact write.
- Recalculation of aggregate metrics from `per-query.jsonl`.

Use these files:

- `tests/test_evaluation.py`
- `tests/test_run_beir_eval_script.py`
- A new `tests/test_evaluation_manifest.py` if the first file becomes difficult to navigate.

### 9.10 Validation

```bash
uv run pytest tests/test_evaluation.py tests/test_evaluation_manifest.py tests/test_run_beir_eval_script.py
uv run ruff check src/sciquery/evaluation scripts/run_beir_eval.py tests
xargs uv run basedpyright < docs/part2-typecheck-scope.txt
```

Omit a command only when the named new test file does not exist.

### 9.11 Acceptance

PASS when a one-byte change to corpus, queries, or qrels changes the run manifest.

PASS when aggregate metrics can be recalculated from exported per-query rows.

STOP when a final run has an incomplete manifest.

### 9.12 Commit

```text
feat: add reproducible evaluation manifests
```

## 10. Phase 3 — Run a clean BEIR canary

### 10.1 Objective

Verify clean BEIR preparation and retrieval plumbing before strict artifact generations exist. Do not compute or inspect official-test relevance metrics in this phase. Mark all Phase 3 bundles as `exploratory`.

### 10.2 Runner changes

Modify `scripts/run_beir_eval.py`.

Add `--prepare-only` and `--canary-documents` to the runner. In prepare-only mode, do not load qrels into metric code and do not emit relevance metrics. Select canary documents by sorted source ID before taking the first `N`.

Add these preflight checks:

1. Confirm that the work directory is empty for a new run.
2. Validate the dataset before ingestion.
3. Confirm a one-to-one BEIR mapping after ingestion.
4. Confirm each required index contains the same paper set.
5. Confirm the index model and dimension match the manifest.
6. Confirm the evaluated query count matches the judged query count.
7. Confirm every mode uses the same prepared state.

Do not use `--reuse` for the first final run.

Permit `--reuse` only when the stored manifest matches all input and artifact hashes.

### 10.3 BEIR mode policy

Label BEIR as text retrieval.

Do not claim a citation-graph effect from BEIR.

Use this primary matrix:

- `baseline_bm25`
- `baseline_tfidf`
- `baseline_dense_general`
- `semantic_only`
- `ablation_no_graph` as the text hybrid with reranking
- `ablation_no_reranker` as the text hybrid without reranking

A run MAY include `hybrid` for a compatibility comparison. The manifest MUST show `graph.available=false`. The report MUST state that the mode degraded to text-only retrieval.

Do not include `citation_only` or `graph_expanded` in a final BEIR run without a declared graph input.

### 10.4 Resource and isolation preflight

Run evaluation against an isolated database and artifact root. Do not ingest a benchmark into production data.

Before each run, record:

- Source document count from the hashed BEIR files.
- Estimated embedding calls and bytes.
- Free disk bytes.
- Expected peak disk use for the active and staged generations.
- Model cache state.

Estimate required free bytes as:

```text
required_free_bytes = ceil(1.25 * (staged_database_bytes + staged_index_bytes + staged_graph_bytes + temporary_download_bytes))
```

Derive per-document database and index estimates from the completed SciFact canary. Record the formula inputs. STOP before ingestion when available free bytes are lower than `required_free_bytes`.

TREC-COVID is approximately 171,000 documents and is more than 30 times larger than SciFact. Do not start a full run unless the disk estimate includes both the active generation and staged work.

Phase 10 performs the first full official-test metric run. Use reduced deterministic preparation-only canaries in Phase 3.

### 10.5 Run commands

Run a deterministic SciFact preparation canary first:

```bash
uv run python scripts/run_beir_eval.py scifact \
  --workdir tmp/eval/scifact-part2-canary-v1 \
  --reports-dir tmp/eval/scifact-part2-canary-v1/reports \
  --prepare-only \
  --canary-documents 1000
```

Run a deterministic TREC-COVID preparation canary only after SciFact passes:

```bash
uv run python scripts/run_beir_eval.py trec-covid \
  --workdir tmp/eval/trec-covid-part2-canary-v1 \
  --reports-dir tmp/eval/trec-covid-part2-canary-v1/reports \
  --prepare-only \
  --canary-documents 1000
```

Run all retrieval modes against a checked-in synthetic qrel fixture to validate metric plumbing. Do not use SciFact or TREC-COVID qrels for this smoke test.

### 10.6 Acceptance

PASS SciFact when all conditions are true:

- Source corpus IDs are unique.
- The full source document count and deterministic canary-selection hash are recorded in the manifest.
- The database contains exactly one unique BEIR mapping for each selected canary document.
- Each required paper index contains the same internal paper IDs as the selected source mapping.
- All smoke-test modes use one prepared synthetic fixture.
- The synthetic run bundle contains per-query rankings.
- Synthetic aggregate metrics recalculate from per-query rows.
- The BEIR canary bundle contains no official-test relevance metric.
- The manifest contains a passing `resource_preflight` record with positive estimates.
- An insufficient-space fixture exits before creating a database or artifact file.

PASS TREC-COVID when the same preparation integrity rules pass for its deterministic canary selection.

The Phase 3 bundles are canary artifacts. Do not publish them under `reports/final/`. Run the official-test BEIR matrix for the first time in Phase 10 after Phase 4 passes and after the baseline and configuration are frozen.

Do not use the historical Recall@10 target as a TREC-COVID acceptance condition.

### 10.7 Failure and rollback

If ingestion or index validation fails:

1. Keep the failed run manifest.
2. Set `status=failed`.
3. Record the exact failed check.
4. Do not publish report Markdown as final.
5. Delete the failed work directory only after diagnostic capture.
6. Start the next attempt in a new work directory.

### 10.8 Commit

```text
feat: produce clean beir evidence bundles
```

## 11. Phase 4 — Enforce corpus, index, and graph generations

### 11.1 Objective

Prevent an evaluation from using inconsistent database, index, and graph artifacts.

### 11.2 Snapshot manifest

Extend the snapshot implementation in `src/sciquery/models.py`.

Do not use a paper-ID-only hash as a strict snapshot hash.

Separate three manifests:

1. The corpus manifest covers canonical database content.
2. The artifact-generation manifest covers indexes, models, and the graph.
3. The evaluation-run manifest binds the first two manifests to the evaluation configuration.

The strict corpus manifest MUST cover:

- Paper identity and normalized metadata.
- Paper title and abstract.
- Chunk identity and chunk text hash.
- Citation identity and endpoint IDs.
- Citation confidence and resolution method.
- Citation-context identity and text hash.
- Parser revision.
- Resolver revision.

The artifact-generation manifest MUST cover:

- Corpus manifest hash.
- Embedding model names and pinned revisions.
- Namespace member IDs and file hashes.
- Index parameters and dimensions.
- Active graph-edge identity, type, weight, and endpoints.
- Graph generation ID and file hash.

The evaluation-run manifest MUST cover the effective retrieval configuration hash.

Use canonical JSON. Sort records by stable IDs.

Do not treat `Citation.citation_id` as stable. It is a row UUID and can change after re-extraction.

Normalize fingerprint text by decoding UTF-8, applying Unicode NFKC, converting CRLF to LF, collapsing all Unicode whitespace to one ASCII space, and trimming. Preserve case and punctuation. Hash canonical JSON with sorted keys and compact separators.

Define a content-derived citation fingerprint from the source paper ID, normalized reference content hash, normalized context hash when present, and resolved target paper ID when present. Use this fingerprint in strict manifests. Keep row UUIDs only as traceable database provenance.

### 11.3 Snapshot states

Use these states:

- `building`
- `sealed`
- `invalid`
- `legacy`

Mark existing ID-only snapshots as `legacy`.

A final evaluation MUST use a `sealed` snapshot.

### 11.4 Generation layout

Store generated search artifacts in versioned directories:

```text
<data-index-dir>/generations/<generation-id>/
  papers/
  chunks/
  citation_contexts/
  general_papers/
  bm25/
  tfidf/
  sciquery.db
  graph.json
  embedding_registry.json
  generation.json
```

Use a `CURRENT` file that contains one generation ID.

Build in:

```text
<data-index-dir>/generations/.staging-<uuid>/
```

Copy the active database with the SQLite online backup API. Apply long-running mutations only to the staged copy. Build all indexes and the graph from that copy.

Create staging under the same filesystem as `generations/`. At startup, compare device IDs for the staging path, generation path, and `CURRENT` parent. Stop if they differ. Rename the staging directory after validation. Replace `CURRENT` with an atomic file rename.

### 11.5 Activation checks

Before activation, check these conditions:

- All required namespaces exist.
- Namespace members match the sealed snapshot.
- Model dimensions match the registry.
- The graph member set is a subset of the snapshot member set.
- All citation-edge endpoints exist.
- The graph hash matches `generation.json`.
- The staged database strict corpus manifest hash matches the corpus hash in `generation.json`.
- A fixed search canary passes.
- A fixed graph-path canary passes when the graph is required.

### 11.6 Runtime rule

Keep the old generation active and searchable during the staged build.

Support POSIX Linux deployments on ext4 or XFS in Part 2. Use `fcntl.flock()` on `<data-dir>/maintenance.lock` for cross-process exclusion. Check the filesystem type at startup. Fail startup with a clear configuration error on another operating system or filesystem. Do not silently run without a lock.

Because `flock()` does not provide thread-level exclusion inside one process, guard activation with one process-wide mutex as well as the file lock. The API and worker MUST use the same lock path. Search requests MUST attempt a nonblocking shared lock. Return HTTP 503 only while activation owns the exclusive lock.

Before taking the lock, verify that the old sealed generation remains complete and usable as the rollback set. Seal and rename the new staging generation before taking the lock.

Under the exclusive lock:

1. Recheck the active generation and source revision.
2. Replace `CURRENT` with the new sealed generation ID.
3. Reopen the active database and artifact handles from that generation.
4. Run a bounded in-memory activation canary.
5. Release the lock.

Record the activation-window duration. Set an explicit maximum activation-window budget before the TREC-COVID run. Do not copy a database, index, or graph while the exclusive lock is held.

If activation fails, replace `CURRENT` with the old sealed generation ID and reopen its handles before releasing the lock. Perform diagnostic copies after service has resumed.

### 11.7 Database changes

Add only the fields that are necessary to identify and validate a generation.

Add these fields:

- `corpus_snapshots.manifest_version`
- `corpus_snapshots.content_manifest_sha256`
- `corpus_snapshots.state`
- `evaluation_runs.generation_id`
- `evaluation_runs.run_manifest_sha256`
- `evaluation_runs.run_group_id`

Use additive SQLite migration logic in `src/sciquery/db.py`.

If PostgreSQL upgrades are in scope, add a real migration before deployment. `create_all()` is not an existing-table migration.

### 11.8 Tests

Add tests for:

- Two idempotent database upgrades.
- Legacy snapshot readability.
- Content mutation after sealing.
- Citation mutation after sealing.
- Missing index namespace.
- Index member mismatch.
- Graph endpoint mismatch.
- Failed staging validation.
- Atomic `CURRENT` replacement.
- Rollback to the previous generation.
- A search request receives HTTP 503 during exclusive maintenance.
- Two independent processes cannot acquire the exclusive activation lock.
- Two threads in one process cannot activate concurrently.
- Startup rejects cross-device staging and `CURRENT` paths.
- A failed activation restores `CURRENT` and all handles to the old sealed generation.

Use:

- `tests/test_db.py`
- `tests/test_index_subsystems.py`
- `tests/test_graph_subsystem.py`
- `tests/test_ingestion_expand.py`

### 11.9 Acceptance

PASS when a changed paper, citation, index, or graph causes strict verification to fail.

PASS when a failed activation restores `CURRENT` and all handles to the previous sealed generation and then makes that generation searchable.

STOP if an evaluation can name one snapshot and search another generation.

### 11.10 Required delivery slices

Deliver Phase 4 as four separately accepted pull requests:

1. **Phase 4a — Manifest and migration.** Add strict content manifests, states, additive migrations, and legacy-read tests.
2. **Phase 4b — Staged generation builder.** Add the generation layout, staged database copy, index and graph build, resource checks, sealing, and validation.
3. **Phase 4c — Activation runtime.** Add `CURRENT`, same-device assertions, process and thread locking, handle reopening, bounded 503 behavior, and activation canaries.
4. **Phase 4d — Rollback and fault injection.** Add pointer rollback, old-generation retention, failure injection, and process-level recovery tests.

Do not start the next slice until the prior slice acceptance tests pass. Do not combine these slices into one pull request.

### 11.11 Commits

```text
feat: add strict artifact manifests
feat: build staged search generations
feat: activate search generations atomically
feat: verify generation rollback
```

## 12. Phase 5 — Add graph traversal diagnostics

### 12.1 Objective

Make each graph contribution inspectable.

### 12.2 Diagnostic schema

Extend `RetrievalReport` in `src/sciquery/retrieval/base.py`.

Add an optional graph trace. Keep it disabled for user-facing API responses unless the caller requests diagnostics.

For each graph candidate, record:

- Candidate paper ID.
- Seed paper ID.
- Graph-only status.
- Hop count.
- Traversal direction.
- Edge type.
- Stable content-derived edge ID, contributing citation fingerprints, and current citation row UUIDs.
- Path paper IDs.
- Graph score contribution.
- Final fused score.

For the query, record:

- Graph generation ID.
- Graph manifest hash.
- Seed count.
- Candidate count.
- Candidate count by edge type.
- Budget limit.
- Budget truncation.
- Degradation code.

Use these degradation codes:

- `graph_unavailable`
- `graph_empty`
- `no_graph_seed`
- `no_graph_candidate`
- `graph_budget_exhausted`
- `graph_generation_mismatch`

### 12.3 Direction rule

Do not label an undirected path as a directed citation path.

Record one of these values:

- `outgoing`
- `incoming`
- `mixed`
- `undirected_fallback`

Graph-effect reports MUST separate these values.

Redesign `src/sciquery/graph/builder.py` so one `CITES` edge retains every contributing citation row instead of silently collapsing rows without provenance.

For each contribution, retain:

- The current `Citation.citation_id` as non-stable row provenance.
- The content-derived citation fingerprint from Section 11.2.
- The normalized reference-content hash.
- The normalized context hash when present.

Build the stable edge ID as the SHA-256 hash of canonical JSON containing edge type, source paper ID, target paper ID, and the sorted unique contributing content fingerprints. Do not include random citation UUIDs or duplicate-row counts in the stable edge ID. Retain every duplicate row UUID as provenance. Identical citation content MUST produce the same edge ID after re-extraction. A changed unique contribution MUST produce a changed edge ID.

### 12.4 Retrieval changes

Use `retrieve_with_diagnostics()` in evaluation benchmarks.

A final graph benchmark MUST fail when:

- The graph is required and unavailable.
- The graph generation does not match the snapshot.
- All queries have zero graph candidates.
- A required path trace is missing.

### 12.5 Tests

Add deterministic graph fixtures for:

- One outgoing hop.
- One incoming hop.
- Two outgoing hops.
- A mixed path.
- An undirected fallback.
- Budget truncation.
- A graph-only result.
- A result found by both dense and graph channels.
- Stable edge ID after delete-and-reextract with new citation UUIDs.
- Stable edge ID when duplicate citation rows are added.
- Changed edge ID after normalized reference content changes.

Use:

- `tests/test_graph_subsystem.py`
- `tests/test_retrieval_subsystem.py`
- `tests/test_evaluation.py`

### 12.6 Acceptance

PASS when each graph-only result has a complete path trace.

PASS when graph and no-graph differ in the controlled fixture at the expected paper.

STOP when a graph benchmark cannot show which path affected a result.

### 12.7 Commit

```text
feat: trace graph retrieval paths
```

## 13. Phase 6 — Build a leakage-controlled citation benchmark

### 13.1 Objective

Measure graph retrieval without exposing the target edge or target context. Use the full accepted population for the product-default decision. Use a separate alternate-path, target-text-free cohort to measure the graph mechanism directly.

### 13.2 New files

Create:

```text
scripts/run_citation_pairs_eval.py
src/sciquery/evaluation/citation_split.py
tests/test_citation_pairs_eval.py
```

Create a versioned split artifact under:

```text
data/benchmarks/citation_pairs/
```

Do not commit private PDF content. Commit compact query, split, ID, and hash metadata.

### 13.3 Pair construction

For each candidate citation:

1. Require a resolved cited paper.
2. Record `citation_id` and the content-derived citation fingerprint.
3. Record `citing_paper_id`.
4. Record `cited_paper_id`.
5. Record `context_id` or a stable context hash.
6. Mask citation markers.
7. Mask DOI values.
8. Mask arXiv identifiers.
9. Mask the cited title.
10. Mask every cited-author surname and given name.
11. Mask the cited publication year and venue.
12. Build a deterministic target-term denylist from distinctive target-title and target-abstract terms. Include proper nouns, alphanumeric method or dataset names, and token or phrase features whose corpus document frequency is at most five.
13. Mask denylist terms, including case-insensitive variants.
14. Reject a query with fewer than three useful tokens.
15. Reject a query that still contains a target identifier or denylist term.
16. Record the rejection reason.
17. Build the stable pair fingerprint as SHA-256 of canonical JSON containing citing paper ID, cited paper ID, citation content fingerprint, and context hash.

Version the masking algorithm and corpus-frequency table.

Use these executable text rules:

- Decode UTF-8 and apply Unicode NFKC.
- Preserve the pre-normalized text for uppercase and alphanumeric feature detection.
- Case-fold for matching.
- Replace non-alphanumeric code points with spaces.
- Collapse whitespace.
- Define a useful token as a remaining token with at least two code points that is not in the versioned stopword set.
- Extract contiguous target-title and target-abstract one-, two-, and three-token phrases.
- Add a phrase to the denylist when its source form contains an uppercase letter, digit, or hyphen and its corpus document frequency is at most five.
- Treat missing target metadata as a rejection reason. Do not skip a mask silently.

Audit a fixed sample of accepted development queries before freezing the split. Export the masked query, matched denylist items, useful-token count, and rejection code for every candidate.

### 13.4 Split rule

Use a deterministic seed.

Do not split citation rows independently.

Keep all rows from one citing paper in one split.

Report overlap counts for:

- Citing papers.
- Cited papers.
- Citation IDs.
- Context hashes.
- Connected components.

The citing-paper overlap between development and test MUST be zero.

Build normalized-token near-duplicate groups before split assignment. First union all rows from one citing paper. Then union rows when a query or context pair has Jaccard similarity of `0.90` or greater.

For each group, create canonical JSON with one field, `pair_fingerprints`, whose value is the sorted unique list of stable pair fingerprints in that group. Hash its UTF-8 bytes to produce `group_sha256`. Then hash the UTF-8 bytes of canonical JSON array `[split_seed, group_sha256]`. Assign a group to development when the first unsigned assignment-hash byte modulo 10 is `0`, `1`, or `2`. Assign it to test otherwise. This fixes a 30:70 development:test rule. Do not inspect retrieval outcomes during assignment. If a cross-split near-duplicate is found later, invalidate and regenerate the split. Do not choose one side to drop after test inspection.

A stricter graph connected-component split MAY be an additional analysis. Do not make it the only first implementation because it can remove all useful graph structure.

### 13.5 Holdout rule

For each final test fold, build and seal two derived evaluation generations. Record the parent corpus manifest and both holdout manifests.

Apply these rules to both cohorts:

- Keep the target paper as a graph node and valid result identity.
- Remove the complete `CITES` edge for each held-out `(citing_paper_id, cited_paper_id)` pair from the evaluation graph.
- Remove all contributing citation UUIDs and content fingerprints for that held-out paper pair from the graph trace source.
- Remove each held-out citation context from the context index.
- Remove exact duplicate context hashes.
- Produce seeds from the frozen top 10 unique-paper outputs of the `ablation_no_graph` pre-graph candidate stage. Do not inject the citing paper, target paper, or any qrel-derived seed.
- Export the complete pre-traversal seed ranking and its score components.
- Test for an alternate path from one frozen seed to the target after all fold removals. The path MUST fit the configured traversal directions, edge types, hop limit, and candidate budget.
- Record alternate-path eligibility for every accepted pair.

For the product-representative default-decision cohort, include every accepted pair. Keep target title, abstract, and chunks available equally to graph and no-graph modes.

For the mechanistic cohort, admit only alternate-path-eligible pairs. Remove the target paper's title, abstract, chunks, and citation contexts from every dense, sparse, metadata, and reranker lookup structure. Keep only its result identity and graph node. Do not use this cohort for the product-default decision.

Normalize text with lowercase Unicode text, collapsed whitespace, and alphanumeric tokens. Remove the existing citation-query stopword set before Jaccard comparison. Compute Jaccard similarity on the remaining token sets before split assignment.

The graph receives a relevant discovery only when the target first enters the candidate set through a recorded alternate path. A target introduced by text retrieval, metadata lookup, reranker lookup, or an untraced fallback receives no graph credit. In the product-representative cohort, text retrieval of the target remains a valid no-graph result but is not a graph-only discovery.

Text masking is not a substitute for structural holdout.

### 13.6 Evaluation matrix

Run these modes separately in each cohort. Use one sealed generation for all modes within that cohort:

- `baseline_bm25`
- `baseline_tfidf`
- `baseline_dense_general`
- `semantic_only`
- `citation_only`
- `graph_expanded`
- `hybrid`
- `ablation_no_graph`
- `ablation_no_reranker`

Use one frozen order of queries.

Tune fusion and select the global simple baseline only on the frozen development split. Use NDCG@10 as the selection metric. Resolve an exact tie in favor of BM25. Record the choice before any final test bundle is opened.

### 13.7 Statistics

Report:

- NDCG@10.
- Recall@10.
- Recall@100 when retrieval supports 100 papers.
- MRR@10.
- AP@10.
- Success@10.
- Candidate recall before reranking.
- Mean latency.
- p50, p95, and p99 latency.
- Win, tie, and loss counts.
- Citing-paper-clustered bootstrap confidence intervals for deltas.
- Grouped permutation results by citing paper.

Pre-register one primary confirmatory comparison: full hybrid minus `ablation_no_graph` for NDCG@10 on the product-representative default-decision cohort of the final citation test. This is the only effectiveness comparison that can change the graph default. Treat other mode, metric, and dataset comparisons as secondary. Define one secondary family per dataset that contains all non-primary mode-by-metric deltas. Apply Holm correction within each family and report unadjusted and adjusted values.

Before freezing the final split, use development clusters to simulate the complete decision rule with this algorithm:

1. For each development citing-paper cluster, store query count, sum of paired NDCG@10 deltas, and sum of graph-only discovery indicators.
2. Find maximum-entropy nonnegative cluster sampling weights that sum to one and make the weighted query-level NDCG delta `0.02` and weighted query-level discovery rate `0.10`.
3. STOP and mark the planned confirmatory decision infeasible when those targets are outside the convex support of the development clusters.
4. Search candidate cluster counts `50, 75, 100, 150, 200, 300, 400, 500`. After the first passing count, bisect at multiples of 10 to find the smallest passing count.
5. For each candidate count, run 2,000 outer trials. In each trial, sample complete clusters with replacement using the calibrated weights.
6. Within each outer trial, run 2,000 uniform cluster-bootstrap resamples. Compute query-weighted estimands. Use the 2.5th percentile as the two-sided 95% NDCG interval lower bound. Use the 5th percentile as the one-sided 95% discovery-rate lower bound.
7. Mark an outer trial successful only when the NDCG lower bound is greater than `0.0` and the discovery lower bound is at least `0.05`.
8. The candidate count passes when at least 80% of outer trials succeed. Use the smallest passing count. Mark the study exploratory when no count through 500 passes.

Use the same estimands and confidence-bound definitions in the final 10,000-sample analysis. Do not use final-test outcomes in the power calculation. Store the simulation code revision, seed, calibrated weights hash, inputs, candidate results, and selected count.

Include `ap_at_k` in `RETRIEVAL_METRICS` in `src/sciquery/evaluation/ablation.py`; `ap_at_k()` already exists.

### 13.8 Leakage assertions

The run MUST assert:

- No test citation ID exists in the evaluation graph.
- No test context ID exists in the context index.
- No test context hash exists in the context index.
- No citing paper crosses development and test.
- No exact query hash crosses development and test.
- No cross-split query or context pair has normalized-token Jaccard similarity of `0.90` or greater.
- No query contains a target DOI, arXiv ID, exact title, author name, year, venue, or target-term denylist item after masking.
- Target-paper text availability is identical between graph and no-graph modes in the default-decision cohort.
- Every accepted pair is present in the default-decision cohort.
- No target-paper text or context exists in a mechanistic-cohort text, metadata, or reranker lookup.
- Every mechanistic-cohort pair has a verified alternate path from an exported frozen seed under the configured traversal budget.

One failed assertion invalidates the complete run.

### 13.9 Acceptance

PASS when all leakage assertions pass.

Set the required test cluster count to the larger of 50 and the simulated requirement. The 50-cluster floor protects the clustered-bootstrap approximation. Query count is descriptive and is not an independent gate. Mark a run with fewer required clusters as `exploratory`.

PASS when all modes within a cohort use one sealed generation and both cohorts use one split manifest and parent generation.

Do not require graph improvement for PASS.

If the default-decision cohort graph delta confidence interval contains zero, report `no demonstrated graph gain`.

### 13.10 Rollback

If leakage is detected:

1. Set the run status to `failed`.
2. Preserve the failed manifest.
3. Do not publish aggregate results as final.
4. Correct the split or holdout builder.
5. Create a new split version.
6. Do not overwrite the old split artifact.

### 13.11 Commit

```text
feat: add held-out citation retrieval benchmark
```

## 14. Phase 7 — Add real multi-hop integration

### 14.1 Objective

Prove that a second-hop paper reaches the evidence package and supports a cited claim.

### 14.2 Deterministic test corpus

Create three papers:

```text
Paper A
  -> CITES Paper B
      -> CITES Paper C
```

The fixture MUST contain:

- Stable paper IDs.
- Stable titles and abstracts.
- Two resolved citation rows.
- Two citation contexts.
- A graph with both directed edges.
- Search text that makes A a seed.
- Search text that does not place C in the initial semantic seed set.

Do not use a network call in this test.

### 14.3 Test flow

Implement this flow:

```text
fixture setup
  -> build paper indexes
    -> build citation-context index
      -> build graph
        -> retrieve at depth 0
          -> assert C is absent
        -> retrieve at depth 1
          -> assert C is absent when the fixture requires two hops
        -> retrieve at depth 2
          -> assert C is present
          -> assert the path is A -> B -> C
          -> build evidence package
          -> synthesize with a deterministic mock provider
          -> assert a claim cites evidence from C
```

### 14.4 Files

Modify or create:

- `tests/test_retrieval_subsystem.py`
- `tests/test_graph_subsystem.py`
- `tests/test_synthesis.py`
- `tests/test_smoke_synthesis_e2e.py`
- `scripts/run_multihop_eval.py`
- `src/sciquery/evaluation/multihop.py`

### 14.5 Multi-hop gold data

No checked-in set of 20 historical questions exists. Do not make one a hidden prerequisite.

Create and version a small adjudicated question set at:

```text
data/benchmarks/multihop/v1/questions.jsonl
```

Add `data/benchmarks/multihop/v1/manifest.json` with schema version, file hash, adjudication date, and query count.

Use these fields:

```json
{
  "schema_version": 1,
  "query_id": "mh-gold-001",
  "query": "text",
  "seed_paper_ids": ["A"],
  "required_paper_ids": ["C"],
  "required_path": [
    {"source": "A", "target": "B", "edge_type": "CITES"},
    {"source": "B", "target": "C", "edge_type": "CITES"}
  ],
  "minimum_hops": 2,
  "required_claim_sources": ["C"]
}
```

Add more adjudicated questions only when the current corpus contains the required papers and paths.

### 14.6 Acceptance

PASS when the deterministic test proves all conditions:

- C is not an initial seed.
- C is not available at the prohibited lower depth.
- C is available at depth two.
- The trace contains the expected directed edges.
- The evidence package contains C.
- The final claim cites C.

STOP if the test passes only because semantic retrieval already returns C.

### 14.7 Commit

```text
feat: verify two-hop cited synthesis
```

## 15. Phase 8 — Make corpus expansion retryable and resumable

### 15.1 Objective

Resume a failed expansion without duplicate work or mixed active artifacts.

### 15.2 Expansion adapter

Modify `src/sciquery/ingestion/expand.py`.

Change `ExpansionAdapter` to support fixed-ID pagination.

Use an ordered immutable list of selected arXiv IDs.

Use a default page size of 10 IDs. Make the page size configurable.

For each page, record:

- Page start index.
- Page end index.
- Requested IDs.
- Returned IDs.
- Missing IDs.
- Retry count.
- Response status.
- Adapter revision.

### 15.3 Retry policy

Retry these failures:

- HTTP 429.
- HTTP 500.
- HTTP 502.
- HTTP 503.
- HTTP 504.
- Connection timeout.
- Read timeout.

Use `Retry-After` when the server provides it.

Otherwise use bounded exponential backoff with jitter.

Use five attempts for HTTP 429, HTTP 5xx, connection timeout, and read timeout. Use three attempts for an ID that is missing from a successful batch response. Record the attempt limits in the job manifest.

Do not retry these conditions without a separate rule:

- Invalid arXiv ID.
- Permanent HTTP 404.
- Unsupported PDF.
- Corrupt PDF after the quarantine attempt limit.

### 15.4 Job reconstruction

Modify `src/sciquery/api/routes/ingest.py` and `src/sciquery/api/container.py`.

Add a job-aware adapter factory. The factory MUST reconstruct source `expand` from the stored ordered `arxiv_ids` and page size.

Do not call `adapter_for("expand")` without job parameters.

### 15.5 Durable item records

Add an `ingestion_job_items` table in `src/sciquery/models.py`. Add its additive SQLite migration in `src/sciquery/db.py`. Use the unique key `(job_id, source_id)`.

Add `maintenance_failed` to the ingestion job status contract.

Store these fields:

- `ordinal`
- `status`
- `attempt_count`
- `last_http_status`
- `error_code`
- `paper_id`
- `updated_at`

Use these terminal states:

- `processed`
- `not_found`
- `invalid_id`
- `quarantined`
- `retry_exhausted`

Use these nonterminal states:

- `pending`
- `in_progress`
- `retryable`

Advance progress by requested ID ordinals. Do not advance progress by the number of returned records.

On resume:

1. Load the original ordered ID list.
2. Load persisted item records from the database.
3. Verify the adapter revision.
4. Reset stale `in_progress` items to `retryable`.
5. Select the next 10 nonterminal items by ordinal.
6. Deduplicate by stable external identity.
7. Do not reset successful counters.
8. Mark an absent ID as `not_found` after three successful batch responses omit it.

### 15.6 Artifact activation

Do not rebuild and activate indexes after each page.

Complete acquisition first. Build one staged generation after acquisition.

If generation build fails, restore the complete backup set. Mark the expansion job as `maintenance_failed`.

### 15.7 Tests

Add tests for:

- A 25-ID run with three pages.
- HTTP 429 on page two.
- A process termination after ID 10 followed by a new process that uses the same database.
- Resume at ID 11.
- Duplicate returned IDs.
- Missing returned IDs.
- Reordered API results.
- One corrupt PDF.
- One permanent 404.
- Failure during generation build.
- Retry through `POST /jobs/{id}/retry`.
- Stable counters after resume.

Use:

- `tests/test_ingestion_expand.py`
- `tests/test_ingestion_adapters.py`
- `tests/test_ingestion_queue.py`
- `tests/test_expand_corpus_script.py`

### 15.8 Acceptance

PASS when an interrupted 25-ID test produces exactly 25 terminal ID outcomes.

PASS when no paper identity is duplicated.

PASS when the old active generation remains searchable after a staged-build failure.

### 15.9 Canary

Run a five-paper dry run:

```bash
uv run python scripts/expand_corpus.py \
  --dry-run \
  --max-papers 5 \
  --report tmp/part2-expansion-dry-run.json
```

Run a five-paper isolated live canary after the dry run passes.

Increase from 5 to 25 only after all five IDs have terminal outcomes and artifact manifests match.

### 15.10 Commit

```text
feat: resume paged corpus expansion
```

## 16. Phase 9 — Add reference-resolution provenance

### 16.1 Objective

Make each resolved citation explainable and reproducible.

### 16.2 Resolver terms

Use two distinct terms:

- **Bibliographic resolver** means external Crossref or OpenAlex metadata enrichment.
- **Corpus linker** means a link from an extracted reference to a paper in the local corpus.

Do not call both components `ReferenceResolver` in new interfaces.

### 16.3 Canonical link order

Use this match order for the corpus linker:

1. Exact DOI.
2. Exact arXiv identifier.
3. Normalized title with year and author checks.
4. Unresolved.
5. Ambiguous.

Do not create a graph edge for an ambiguous match.

### 16.4 Stored provenance

Add these fields to each resolved citation or its resolution record:

- Resolver revision.
- Match method.
- Candidate paper IDs.
- Candidate scores.
- Acceptance threshold.
- Ambiguity margin.
- Selected paper ID.
- Resolution timestamp.
- Source reference hash.

Do not infer the match method from the confidence value.

### 16.5 Repair behavior

Modify:

- `scripts/reprocess_citations.py`
- `scripts/reextract_citations.py`
- `src/sciquery/ingestion/expand.py`

A repair that changes citation endpoints MUST mark the graph generation stale.

The repair MUST either build a new staged graph generation or stop before activation.

Do not change citation endpoints while the active graph claims the new database revision.

### 16.6 Tests

Add deterministic tests for:

- Exact DOI success.
- Exact arXiv success.
- Same title with wrong year.
- Same title with wrong author.
- Two candidates inside the ambiguity margin.
- External resolver timeout.
- External resolver malformed response.
- Reprocessing idempotency.
- Resolver revision change.
- Graph invalidation after endpoint change.

Use:

- `tests/test_graph_subsystem.py`
- `tests/test_parsing.py`
- `tests/test_reprocess_citations.py`
- `tests/test_api_ingest.py`

### 16.7 Independent link sample

Create a compact validation artifact that groups links by method:

- DOI.
- arXiv.
- Heuristic.
- Unresolved.
- Ambiguous.

Record correct link, wrong link, and unresolved outcomes for a fixed sample.

This sample is engineering validation. It is not a required human study.

### 16.8 Acceptance

PASS when every active citation edge has a resolver revision and match method.

PASS when ambiguous matches produce no active edge.

Before activation, backfill provenance for existing citation rows or exclude rows without provenance from the new graph.

Validate all heuristic links when fewer than 100 exist. Otherwise validate a frozen stratified random sample of at least 100 heuristic links. Record the seed and strata before adjudication.

Enable heuristic edges only when the point precision is at least `0.95` and the one-sided 95% exact binomial lower confidence bound is at least `0.95`. If the available population is too small to meet this evidence gate, keep heuristic edges disabled by default. Keep exact DOI and arXiv edges active.

### 16.9 Commit

```text
feat: record citation resolution provenance
```

## 17. Phase 10 — Run the retrieval comparison matrix

### 17.1 Objective

Determine the simplest retrieval mode that gives the best verified result.

### 17.2 Preconditions

Do not start this phase until these conditions pass:

- Phase 1 metric tests pass.
- Phase 2 manifest tests pass.
- The final-run resource preflight exists, has positive inputs, and passes before any ingestion write.
- Phase 4 generation verification passes.
- Phase 5 graph traces pass.
- Phase 6 leakage assertions pass.
- The Phase 6 global simple baseline and retrieval configuration are frozen.
- Phase 7 two-hop integration passes.

Rerun SciFact and TREC-COVID with `--final`. Use new empty work directories. Use the Phase 3 mode matrix. Write each matrix to one run-ID directory under `reports/final/`. Do not reuse the Phase 3 canary work directories.

### 17.3 Primary metrics

Declare these metrics before test inspection:

- Sole confirmatory effectiveness metric: NDCG@10 for full hybrid minus `ablation_no_graph` on the leakage-controlled citation test.
- Primary descriptive coverage metric: Recall@10.
- Deep coverage metric: Recall@100 for runners that request at least 100 unique papers.
- First-hit metric: MRR@10.
- Cost metric: p95 retrieval latency.

Use the Phase 1 `mrr_at_k()` function in all comparison bundles. Do not label the unbounded `mrr()` result as MRR@10.

### 17.4 Comparison order

Compare in this order:

1. BM25.
2. General dense.
3. Scientific dense.
4. Text hybrid without reranker.
5. Text hybrid with reranker.
6. Graph expanded.
7. Full hybrid.

Do not tune a later mode by inspecting the final test split.

### 17.5 Required output

For each mode, report:

- Aggregate metrics.
- Per-query metrics.
- Paired delta against BM25.
- Paired delta against general dense.
- Paired delta of full hybrid against `ablation_no_graph` with all non-graph settings equal.
- Confidence interval for each delta.
- Win, tie, and loss count.
- Mean latency.
- p50, p95, and p99 latency.
- Graph-only relevant discoveries.
- Relevant-result displacement caused by graph candidates.
- Graph path length and direction.
- Failure and degradation counts.

### 17.6 Latency protocol

Measure all compared modes on the same sealed generation and host. Do not run acquisition, indexing, or unrelated workloads during measurement.

Use this protocol:

1. Pin model revisions, thread counts, and accelerator settings.
2. Use concurrency one.
3. Warm each mode with the same 20 non-test canary queries.
4. Run the frozen test query order seven times per mode.
5. Use a complete seven-period Latin-square schedule for the seven compared modes. Record the schedule before measurement.
6. Record wall-clock retrieval time around the same API boundary. Exclude report serialization.
7. Record every query latency. Compute each mode's p95 from all measured test-query runs.
8. Record cache policy and whether model and index caches are warm.
9. Record the hardware and software fields from Section 9.3.

Sample host load, available memory, swap input/output, CPU throttling flags, and accelerator throttling flags before and after each mode period. Invalidate the latency comparison when any condition occurs:

- A hardware or software manifest field changes.
- Available memory falls below 20% of total memory.
- Swap input or output is nonzero during a period.
- The operating system or accelerator reports a throttling event.
- Non-benchmark process CPU use exceeds 10% of one logical core for more than 5% of samples.
- A measurement process restarts or reloads a model unexpectedly.

Record raw monitoring samples and the invalidation reason. Do not use an invalid latency result to select a default.

### 17.7 Default-mode decision

Use this default-mode rule only on the product-representative default-decision cohort. Do not use the target-text-free mechanistic cohort to select a default. Compare full hybrid with `ablation_no_graph`. Keep all embedding, sparse retrieval, reranking, candidate-budget, and fusion settings equal. Change only graph traversal and graph-derived features:

Define the graph-only relevant-discovery rate as the number of accepted default-decision test queries whose target first enters through a traced alternate graph path, divided by all accepted default-decision test queries. Resample complete citing-paper clusters when calculating its confidence bound.

1. Make graph retrieval the default only when the 95% citing-paper-clustered bootstrap interval for the hybrid-minus-no-graph NDCG@10 delta has a lower bound greater than `0.0`.
2. Also require the one-sided 95% citing-paper-clustered bootstrap lower confidence bound for the graph-only relevant-discovery rate to be at least `0.05`.
3. Also require graph p95 latency to be no more than `2.0` times the text-hybrid p95 latency under Section 17.6.
4. Make graph retrieval an optional deep mode when the first two conditions pass and only the valid latency condition fails.
5. Disable graph retrieval by default when the NDCG@10 interval includes `0.0` or the graph-discovery confidence bound is below `0.05`.

Only the pre-registered NDCG@10 comparison can satisfy the effectiveness condition. Secondary comparisons cannot flip the product default. Record all thresholds, confidence methods, cluster counts, and the power analysis in the run manifest. A confidence interval that contains zero is not evidence of a reliable gain.

### 17.8 Acceptance

PASS when one default mode is selected by a recorded rule.

PASS when negative results remain in the report.

STOP if the selected default depends on an invalid run or a post-hoc metric.

### 17.9 Commit

```text
feat: select verified retrieval defaults
```

## 18. Phase 11 — Close Part 2

### 18.1 Objective

Produce one auditable implementation result.

### 18.2 Canonical artifacts

One evaluation command produces one matrix bundle and one `run_id`. Store all mode results in `results.json`. Store one JSONL row per `(mode, query_id)` in `per-query.jsonl`. Persist one `EvaluationRun` row per mode with the common `run_group_id`.

Each final run MUST contain:

- `manifest.json`
- `results.json`
- `per-query.jsonl`
- `report.md`
- `report.html`
- `checksums.sha256`

The JSON files are authoritative. The Markdown and HTML files are views.

### 18.3 Validator

Create:

```text
scripts/validate_evaluation_bundle.py
```

The validator MUST:

1. Validate the schema version.
2. Recalculate all file hashes.
3. Recalculate aggregate metrics.
4. Verify query and qrel counts.
5. Verify artifact generation IDs.
6. Verify the required resource preflight and its formula.
7. Verify graph requirements.
8. Verify leakage assertions for citation runs.
9. Verify the Git state rule.
10. Verify that Markdown values match JSON values.
11. Verify that `checksums.sha256` lists all bundle files except itself.
12. Verify the hash of `manifest.json` from `checksums.sha256`.
13. Do not include `checksums.sha256` in its own checksum list.
14. Do not include the hash of `manifest.json` inside `manifest.json`.
15. Return a nonzero exit status on failure.

### 18.4 Final quality gates

Run:

```bash
uv run ruff check
uv run ruff format --check
xargs uv run basedpyright < docs/part2-typecheck-scope.txt
uv run pytest
docker compose config --quiet
```

Validate each final bundle:

```bash
uv run python scripts/validate_evaluation_bundle.py reports/final/<run-id>
```

### 18.5 Part 2 completion criteria

Part 2 is complete when all conditions are true:

- Paper-level metrics are correct.
- Clean final BEIR text-retrieval bundles were rerun after artifact-generation enforcement and exist.
- Final runs use sealed and verified generations.
- Graph results contain path traces.
- Citation evaluation removes held-out edges and contexts, the default decision uses every accepted pair, and the alternate-path mechanistic cohort also removes target text.
- A deterministic two-hop cited-synthesis test passes.
- Expansion resumes after a partial failure.
- Citation links contain resolver provenance.
- The default retrieval mode follows a recorded comparison rule.
- Every final bundle passes the validator.
- Ruff passes.
- Basedpyright passes for every path in `docs/part2-typecheck-scope.txt`.
- Pytest passes.
- Docker Compose configuration validation passes.

The following conditions do not block completion:

- Graph retrieval does not beat the baseline.
- Citation extraction F1 remains below 0.85.
- The corpus contains fewer than 5,000 papers.
- Hybrid retrieval exceeds 100 ms.
- Cited synthesis exceeds one second.

### 18.6 Final commit

```text
feat: complete part 2 implementation evidence
```

## 19. Test matrix

| Requirement | Unit test | Integration test | Runtime check |
| --- | --- | --- | --- |
| Unique paper ranking | `tests/test_evaluation.py` | BEIR per-query replay | Bundle validator |
| BEIR integrity | `tests/test_run_beir_eval_script.py` | Clean SciFact run | Dataset hash check |
| Manifest integrity | `tests/test_evaluation_manifest.py` | Final bundle write | Bundle validator |
| Snapshot consistency | `tests/test_db.py` | Staged generation build | Generation canary |
| Graph trace | `tests/test_graph_subsystem.py` | Two-hop retrieval | Trace assertion |
| Citation holdout | `tests/test_citation_pairs_eval.py` | Held-out fold run | Leakage assertions |
| Multi-hop synthesis | `tests/test_synthesis.py` | Three-paper chain | Multi-hop runner |
| Expansion resume | `tests/test_ingestion_expand.py` | Interrupted 25-ID run | Five-paper canary |
| Resolution provenance | `tests/test_reprocess_citations.py` | Copied-database repair | Link sample report |
| Default selection | `tests/test_evaluation.py` | Comparison matrix | Decision record |

## 20. Rollback rules

### 20.1 Code rollback

Revert one phase at a time. Do not combine unrelated phase rollbacks.

Keep schema additions when old code can ignore them safely. Backfill required status and provenance fields before a new final run.

### 20.2 Data rollback

Never restore only one artifact from a generation.

Restore the database, index, graph, and generation manifest from the same backup set.

### 20.3 Evaluation rollback

Do not overwrite a failed or invalid run.

Set the run status to `failed` or `invalid`. Create a new run ID after correction.

### 20.4 Graph rollback

If graph quality is incorrect, activate the last verified generation. Disable graph retrieval until the issue is corrected.

### 20.5 Heuristic-resolution rollback

If heuristic citation links have poor precision, remove heuristic edges from the active graph. Keep exact DOI and exact arXiv links.

## 21. Risks and controls

| Risk | Control |
| --- | --- |
| Passage duplicates change paper metrics | Normalize before cutoff |
| Stale SciFact work directory | Require a new final work directory |
| BEIR graph claim has no graph | Label BEIR as text retrieval |
| Citation text hides graph mechanism | Use the full population for default decisions and a separate alternate-path, target-text-free mechanistic cohort |
| Citation edge leaks the target | Remove the complete held-out pair and all contributing provenance |
| Correlated citation rows narrow intervals | Power on citing-paper clusters and bootstrap by cluster |
| Graph trace is incomplete | Fail the graph run |
| Snapshot is only an ID label | Hash content and artifact generations |
| Random citation UUID changes an edge ID | Derive citation fingerprints and edge IDs from canonical content |
| Long rebuild blocks search | Build in staging and lock only the activation window |
| Cross-device rename is not atomic | Assert equal device IDs before build and activation |
| Multiple comparisons select a default | Pre-register one confirmatory comparison |
| Expansion receives HTTP 429 | Use paged retry with checkpoints |
| Expansion activates partial indexes | Use staged generation activation |
| Resolver creates a wrong edge | Store method, revision, candidates, and ambiguity |
| Full hybrid does not beat general dense | Select the simpler default |
| Final report cannot be reproduced | Export and validate canonical JSON |

## 22. Required records for each pull request

Each implementation pull request MUST include:

- Scope.
- Files changed.
- Tests added or changed.
- Commands run.
- Test results.
- Migration effect.
- Rollback method.
- Known limitations.
- Follow-up work.

Do not combine more than one high-risk phase in one pull request.

## 23. Recommended pull request sequence

1. `fix: normalize paper-level retrieval metrics`
2. `feat: add reproducible evaluation manifests`
3. `feat: produce clean beir evidence bundles`
4. `feat: add strict artifact manifests`
5. `feat: build staged search generations`
6. `feat: activate search generations atomically`
7. `feat: verify generation rollback`
8. `feat: trace graph retrieval paths`
9. `feat: add held-out citation retrieval benchmark`
10. `feat: verify two-hop cited synthesis`
11. `feat: resume paged corpus expansion`
12. `feat: record citation resolution provenance`
13. `feat: select verified retrieval defaults`
14. `feat: complete part 2 implementation evidence`

## 24. Final instruction

Implement correctness before optimization.

Do not tune retrieval weights before the development split is frozen.

Do not publish an aggregate metric without per-query evidence.

Do not claim graph value without a held-out edge, a held-out context, and a path trace.

Do not activate a partial artifact generation.

Keep the simplest verified retrieval mode as the default.
