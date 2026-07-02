# Bounded contexts and module boundaries

SciQuery is deployed as a modular monolith, but the codebase is partitioned into bounded contexts with explicit ports. A context may own tables and domain invariants without becoming a separately deployed service.

## 1. Corpus context

Owns source definitions, discovery cursors, papers, immutable paper versions, metadata normalization, categories, authorship, corpus selection policies, and snapshots.

**Invariants:** base arXiv ID uniquely identifies a paper; versioned arXiv ID uniquely identifies a version; snapshots are immutable after sealing; raw source records are append-only.

## 2. Processing context

Owns artifacts, parser runs, sections, chunks, references, citation markers, processing jobs, task attempts, quality flags, and quarantine.

**Invariants:** each derived artifact names its input hash and processor revision; stage transitions are monotonic except explicit reprocessing generations; task effects are idempotent.

## 3. Representation context

Owns model registry, embeddings, sparse documents, index builds, semantic edges, and projection status.

**Invariants:** embedding dimension and model revision cannot vary within an index; an active index points to a completed immutable build; derived projections can always be rebuilt from canonical data.

## 4. Retrieval context

Owns query normalization, candidate generation, fusion, reranking, graph expansion, result assembly, search runs, and explanations.

**Invariants:** every result records the matched paper/version/chunks and component scores; graph budgets are enforced; no result references a missing canonical paper.

## 5. Citation graph context

Owns reference resolution decisions, citation edge confidence, citation contexts, canonical graph queries, and Neo4j projection.

**Invariants:** exact identifiers outrank heuristic matches; ambiguous candidates remain unresolved; edge provenance is immutable; semantic edges are not confused with citations.

## 6. Synthesis context

Owns evidence packages, provider invocation, prompts, structured responses, claims, claim citations, verification, and publication status.

**Invariants:** provider input is frozen; provider output cannot introduce unknown source IDs; verified status requires policy satisfaction; provider credentials never enter domain entities.

## 7. Evaluation context

Owns datasets, qrels, experiment matrices, runs, metrics, statistical reports, hardware manifests, and exports.

**Invariants:** final runs are immutable; the dataset/snapshot/configuration/code tuple is explicit; exploratory and final results are labeled separately.

## 8. Operations context

Owns health, configuration fingerprints, audit events, outbox delivery, dead letters, administrative commands, retention, and reconciliation.

## Dependency rule

Domain modules may depend only on shared value objects and stable domain events. Application orchestration may call context ports. Infrastructure implements ports. API/UI modules translate transport contracts and must not embed domain rules.

Forbidden examples:

- retrieval importing a Neo4j driver directly;
- ingestion committing OpenSearch documents before canonical PostgreSQL state;
- synthesis reading arbitrary files from the Pi working directory;
- evaluation querying mutable “current” indexes without recording build IDs.
