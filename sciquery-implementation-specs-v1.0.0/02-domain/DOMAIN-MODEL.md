# Domain model

## Aggregate roots

### Paper

Stable scholarly work. Key fields: `paper_id`, `source=arxiv`, `source_key` (base arXiv ID), canonical title, current version ID, first-submitted date, categories, status, created/updated timestamps.

Rules:

- `source + source_key` is unique.
- Canonical title is derived from the latest accepted metadata but historical version titles remain unchanged.
- Deleting a paper from a corpus snapshot does not delete the global paper record.

### PaperVersion

Immutable source version. Key fields: versioned arXiv ID, version number, submitted/updated timestamps, source metadata hash, license code/URI, source links, withdrawal/replacement state.

Rules:

- Input source metadata and PDF hashes are immutable once accepted.
- Reprocessing creates a new processing generation, not a mutation of old results.
- A version may be metadata-only, acquired, parsed, ready, quarantined, or blocked.

### CorpusSnapshot

Sealed set of paper versions plus a selection policy and processing criteria. Used for all final evaluation.

Rules:

- Before sealing, membership can be materialized and reviewed.
- After sealing, membership and configuration are immutable.
- A snapshot records ready, partial, quarantined, excluded, and metadata-only counts.

### ProcessingJob

Durable orchestration record for one operation or batch. Parent/child relationships support ingestion jobs spawning per-version tasks.

Rules:

- `idempotency_key + job_type` is unique within its scope.
- Completion means all required stages reached terminal states; partial success is explicit.
- Attempts are append-only.

### Reference

Bibliographic entry as it appears in one paper version. Fields include ordinal, raw string, parsed title/authors/year/venue/identifiers, confidence, parser provenance, and resolution status.

Rules:

- Raw reference text is never overwritten by normalized fields.
- Multiple identifiers can be preserved, but one resolution decision is active.
- An unresolved reference remains queryable and eligible for later re-resolution.

### CitationEdge

Directed explicit scholarly citation from citing paper/version to a resolved cited paper. Edge identity includes source reference and active resolution generation.

Rules:

- `citing_version_id`, `reference_id`, and `cited_paper_id` determine uniqueness.
- Confidence is based on resolver evidence, not graph popularity.
- An edge may be superseded when resolution improves, but previous decisions remain in history.

### IndexBuild

Immutable representation/index build for a corpus scope. Fields include index type, model revision, preprocessing hash, parameters, item count, status, and artifact references.

### SearchRun

Immutable record of normalized query hash/text-retention mode, filters, retrieval configuration, component timings, result IDs/scores, and diagnostics.

### EvidencePackage

Frozen synthesis input with source list, evidence spans, retrieval metadata, token budget decisions, and content hashes.

### SynthesisRun

Asynchronous aggregate with provider, prompt version, schema version, status, raw response artifact, parsed claims, verifier results, and publication state.

### EvaluationRun

Experiment or matrix execution tied to dataset, snapshot, code/config/model/hardware manifests, metrics, and report artifacts.

## Value objects

- `ArxivId(base_id, version)` validates legacy and modern identifiers.
- `ContentHash(algorithm, digest)` uses SHA-256 by default.
- `ModelRef(provider, model_id, revision, dimension, license)`.
- `TextSpan(artifact_id, chunk_id, page_start, page_end, char_start, char_end)`.
- `ScoreComponent(name, raw_score, normalized_score, rank, config)`.
- `Confidence(value, method, calibration_version)` constrained to [0,1].
- `TimeBudget(milliseconds)` and `NodeBudget(max_nodes)` enforce bounded operations.
- `SourceLink(kind, url)` uses allowlisted schemes and hosts.

## Domain events

`PaperDiscovered`, `PaperVersionObserved`, `PdfAcquired`, `PdfBlockedByPolicy`, `DocumentParsed`, `DocumentQuarantined`, `ChunksCreated`, `ReferencesExtracted`, `ReferenceResolved`, `EmbeddingsGenerated`, `IndexProjectionRequested`, `IndexProjectionCompleted`, `PaperReady`, `SnapshotSealed`, `SearchExecuted`, `EvidencePackageFrozen`, `SynthesisRequested`, `SynthesisVerified`, `EvaluationCompleted`.

Events are written to a transactional outbox with the canonical state change. Consumers must be idempotent and use event IDs for deduplication.
