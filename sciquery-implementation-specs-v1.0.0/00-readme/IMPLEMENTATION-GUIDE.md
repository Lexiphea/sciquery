# Implementation guide

## Authority order

When documents conflict, use this order:

1. `ASSUMPTIONS-AND-DECISIONS.md` for user-confirmed choices.
2. Accepted ADRs in `15-risks-and-adrs/adrs/`.
3. `09-api-and-contracts/openapi.yaml` for externally observable REST behavior.
4. `04-data-and-storage/canonical-schema.sql` for persistent canonical structure.
5. `MASTER-SPEC.md` and component specifications.
6. Reference implementation code, which is illustrative and may lag a later contract revision.
7. The proposal, whose intent is preserved but whose ambiguities are explicitly resolved.

## How to execute the plan

Work in vertical slices. Each slice must include schema, domain behavior, API or worker entrypoint, telemetry, tests, and operational documentation. Do not build all infrastructure first and leave end-to-end behavior until the end.

Recommended sequence:

1. Establish repository, configuration, test fixtures, PostgreSQL schema, and the health API.
2. Ingest a small arXiv fixture set end to end: discovery → metadata → PDF → parse → chunks → ready.
3. Add lexical and dense retrieval over title/abstract; record search runs and latency.
4. Add full-text chunks, reranking, and explainable score components.
5. Add reference extraction, arXiv resolution, citation contexts, and canonical edges.
6. Add bounded graph expansion and run an early ablation before spending time on graph sophistication.
7. Integrate local Pi/ACP synthesis behind a provider interface and strict evidence package.
8. Add claim/citation verification and fail-closed response policy.
9. Build the benchmark runner, reports, load tests, and corpus snapshot controls.
10. Complete UI, runbooks, release evidence, and final capstone report exports.

## Minimum viable demonstration

A defensible demonstration must show:

- a declared, reproducible corpus snapshot;
- at least one paper version processed from arXiv into structured text;
- lexical and dense search with recorded latency and score provenance;
- a resolved citation edge with its citation context;
- a graph-expanded result that can be compared with graph-disabled retrieval;
- a cited synthesis whose claims map to source snippets;
- one automated benchmark report and one operational failure/retry example.

## Core vs full profile

The **core profile** runs PostgreSQL, pgvector, Redis, object storage, GROBID, API, and workers. PostgreSQL full-text search and PostgreSQL edge tables provide all mandatory capabilities.

The **full profile** adds OpenSearch and Neo4j. It is required for the proposal's BM25 and graph-database comparisons, but it is not required for every developer loop. Both added stores are projections; a failed projection cannot corrupt canonical data.

## Evidence discipline

Every benchmark result must record corpus snapshot ID, code commit, configuration hash, model revisions, index parameters, hardware, warm-up policy, concurrency, query set version, and random seeds. Results lacking this provenance are exploratory and must not be presented as final evidence.
