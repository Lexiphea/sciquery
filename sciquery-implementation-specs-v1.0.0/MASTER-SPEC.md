# SciQuery master implementation specification

**Version:** 1.0.0  
**Generated:** 2026-07-14  
**Authority:** This consolidated document is a navigation convenience. Where it differs from a component file, the component file, machine-readable contract, or accepted ADR is authoritative in that order.

## Reading order

The sections below are concatenated from the implementation package. SQL, Cypher, OpenAPI, JSON Schema, CSV backlog, individual ADRs, diagrams, runbooks, and reference source code remain separate artifacts and are linked from their respective sections.

---


---

<!-- BEGIN ASSUMPTIONS-AND-DECISIONS.md -->

# Assumptions and resolved decisions

## User-confirmed decisions

| Topic | Decision |
|---|---|
| Deliverable | High-detail specifications plus a runnable project skeleton |
| Architecture | Capstone-feasible modular monolith, not microservices-first |
| Stack authority | Opinionated stack permitted |
| Agent integration | Pi Agent via ACP; use ChatGPT/Codex subscription for the local capstone profile |
| Non-LLM models | Local hosting is acceptable |
| Corpus size | Unknown; specification must use progressive evidence gates rather than promise a fixed scale |
| Latency | Under one second applies to search, not complete LLM synthesis |
| Interface | REST API plus minimal researcher/evaluation interface |
| Initial source | arXiv only |
| Evaluation | Design authority delegated to this specification |
| Schedule | Proposal timeline ignored; implementation is phase/gate based |
| External verification | Current official technical documentation may supplement the proposal |
| Packaging | Structure and file formats delegated to this specification |

## Design assumptions

1. SciQuery is deployed initially for one trusted researcher on a private machine or private network.
2. A GPU may be available for embeddings and reranking, but the core pipeline must run functionally on CPU.
3. Full-text PDFs are processing inputs, not redistributable application assets. The UI links users back to arXiv.
4. PostgreSQL remains authoritative. Neo4j and OpenSearch are derived, rebuildable projections.
5. The local Pi/ACP process can be unavailable, rate-limited, or unauthenticated without breaking search and ingestion.
6. The proposal's empirical targets are hypotheses until measured on a declared corpus snapshot and hardware profile.
7. The first release accepts arXiv identifiers as the primary paper identifier. DOI support is stored where present but is not required for successful ingestion.
8. A paper version is immutable. A later arXiv version creates a new `paper_version` and a new processing lineage.
9. Citation extraction quality is measured at separate layers: reference detection, field parsing, identifier resolution, and edge correctness.
10. Search results are useful without synthesis; search and generation are separate endpoints and failure domains.

## Progressive corpus gates

| Gate | Intended use | Minimum evidence |
|---|---|---|
| G0 — fixture | 20–100 papers | deterministic local tests, schema and workflow validation |
| G1 — pilot | 500–1,000 papers | parser error taxonomy, retrieval smoke benchmarks, resource profile |
| G2 — capstone target | up to 5,000 papers | primary evaluation, graph ablations, search SLO measurement |
| G3 — stretch | up to 15,000 papers | memory/index build profiling and degradation analysis |
| G4 — architecture simulation | 100,000 metadata records and synthetic vectors | storage/index sizing and query-plan validation; not a claim of a fully downloaded corpus |

Advancing a gate is conditional on storage, ingestion throughput, arXiv rate limits, extraction quality, and hardware. Failure to reach G2 is reported as a measured limitation rather than hidden.

## Reconciled proposal ambiguities

| Proposal ambiguity | Resolution |
|---|---|
| Abstract describes four objectives; section 1.3 enumerates three | This package defines four implementation workstreams: product benchmarking; ingestion/indexing; citation-aware retrieval and synthesis; evaluation/validation. |
| Abstract asks for cited synthesis under one second | The hard SLO applies to non-generative search. Synthesis is asynchronous/streamed with separate latency targets. |
| Network visualization appears in background, while advanced visualization is excluded | Minimal one-hop/two-hop graph inspection is allowed; real-time interactive graph visualization is deferred. |
| TREC-COVID is outside the target domain | It remains a secondary robustness diagnostic, not a release gate. SciFact and an arXiv-derived set are primary. |
| Three graduate raters conflict with exclusion of human participant studies | Manual expert review is treated as system-quality annotation, kept optional, minimized, and subject to institutional guidance. Two raters plus overlap is the minimum practical design; three is ideal. |
| Citation extraction F1 is presented as a single number | Metrics are decomposed by task and confidence; no edge is treated as verified solely because a parser emitted it. |
| “Autonomous” ingestion could imply unlimited crawling | Automation is bounded by arXiv terms, a global single-connection throttle, quotas, checkpoints, and explicit corpus selection policy. |
| “Thirty percent more relevant papers” and “half the search time” are stated as outcomes | Both are hypotheses and are reported with confidence intervals; neither is assumed in advance. |

## Deferred decisions

The following are deliberately selected through benchmark evidence rather than preference: exact embedding model, exact cross-encoder, chunking constants, HNSW parameters, semantic-edge threshold, graph blend weight, final corpus categories, and whether OpenSearch materially improves over PostgreSQL full-text search at the achieved corpus size.

<!-- END ASSUMPTIONS-AND-DECISIONS.md -->

---

<!-- BEGIN 01-product/PRODUCT-VISION-AND-SCOPE.md -->

# Product vision and scope

## Product statement

SciQuery converts a bounded, reproducible corpus of arXiv computer-science papers into a searchable semantic citation network. It helps a researcher discover conceptually relevant work, follow explicit scholarly lineage, inspect the evidence behind ranking, and request a multi-paper synthesis whose claims are linked to source spans.

## Research question translated into product behavior

The proposal asks whether a domain-specific RAG architecture can improve the efficiency, comprehensiveness, and discoverability of literature synthesis. The product therefore must produce measurable artifacts for three comparisons:

1. lexical versus domain-aware semantic retrieval;
2. flat retrieval versus citation-aware graph expansion;
3. ranked sources alone versus constrained, attributed synthesis.

The product is not considered successful merely because it generates fluent text. It must expose the retrieved evidence, record the exact retrieval configuration, and support repeatable ablation experiments.

## In-scope capabilities

- Discover arXiv metadata for selected CS/ML/AI categories and date ranges.
- Track immutable arXiv versions and maintain canonical paper identity.
- Acquire PDFs for private research processing under a throttled policy.
- Parse structured text, sections, references, in-text citation markers, and page coordinates when available.
- Normalize titles, authors, categories, dates, identifiers, and versions.
- Chunk scholarly text with section and offset provenance.
- Generate locally hosted scientific embeddings and store model/revision metadata.
- Build HNSW indexes and sparse indexes.
- Execute fast, balanced, and deep search modes.
- Rerank candidate papers with a local cross-encoder.
- Resolve references to corpus papers and preserve unresolved references.
- Construct and traverse citation and semantic-similarity relations.
- Assemble evidence packages and generate cited synthesis through a provider-neutral interface.
- Use a local Pi/ACP adapter authenticated interactively through the user's ChatGPT/Codex entitlement.
- Run retrieval, extraction, synthesis, ablation, latency, throughput, and resource evaluations.
- Expose REST APIs and a minimal browser interface for search, source inspection, synthesis, ingestion status, and evaluation reports.

## Explicitly out of scope for first release

- Non-English processing and multilingual retrieval.
- Domains outside selected arXiv CS categories except external benchmark diagnostics.
- Publisher or paywalled crawling.
- Public redistribution or serving of arXiv PDFs without explicit license permission.
- Knowledge-graph completion, inductive link prediction, GNN recommendation, or probabilistic discovery of unstated citations.
- Full production identity management, organizations, billing, or multi-tenancy.
- An unattended public LLM service backed by personal ChatGPT subscription credentials.
- Advanced collaborative review workflows, annotations, saved projects, or systematic-review protocol management.
- Real-time force-directed graph visualization.
- Fine-tuning large language models.
- Training a new embedding model from scratch. Model adaptation is optional and evidence-gated.

## Primary user

A computer-science researcher or student who needs to scope a topic, discover related papers using different terminology, trace citations, compare findings, and produce a source-grounded starting point for a literature review. SciQuery assists discovery and synthesis; it does not replace reading or scholarly judgment.

## Product principles

1. **Search remains useful without generation.**
2. **Every derived result is reproducible.**
3. **Every generated claim must be inspectable.**
4. **Canonical data precedes projections.**
5. **Automation respects source limits and rights.**
6. **Small-corpus correctness precedes scale claims.**
7. **Negative and inconclusive experimental results remain valid outcomes.**
8. **Optional infrastructure must not become a single point of truth.**

<!-- END 01-product/PRODUCT-VISION-AND-SCOPE.md -->

---

<!-- BEGIN 01-product/REQUIREMENTS-CATALOGUE.md -->

# Requirements catalogue

| ID | Status | Area | Requirement | Acceptance/evidence |
|---|---|---|---|---|
| BR-001 | Required | Product | SciQuery must test whether domain-aware semantic retrieval, citation-aware graph expansion, and attributed synthesis improve scholarly discovery over defined baselines. | EV-RET-001; EV-GRAPH-001; EV-SYN-001 |
| BR-002 | Required | Product | The system must preserve source provenance so an evaluator can reconstruct every result from an immutable paper version and corpus snapshot. | AT-DATA-004; EV-REP-001 |
| BR-003 | Required | Product | Research targets must be reported as measured outcomes with uncertainty, not represented as guaranteed product claims. | EV-REP-002 |
| FR-001 | Required | Search | Accept a UTF-8 natural-language query of 3–2,000 characters and return ranked paper-level results. | AT-API-SEARCH-001 |
| FR-002 | Required | Search | Support `fast`, `balanced`, and `deep` retrieval modes with declared stage behavior. | AT-SEARCH-MODE-001 |
| FR-003 | Required | Search | Retrieve dense and sparse candidates concurrently when both are enabled. | AT-SEARCH-PIPE-001 |
| FR-004 | Required | Search | Fuse independent rankings without assuming score calibration; RRF is the default fusion method. | AT-SEARCH-FUSION-001 |
| FR-005 | Required | Search | Apply a local cross-encoder to a bounded candidate set in balanced/deep modes. | AT-SEARCH-RERANK-001 |
| FR-006 | Required | Search | Deduplicate results by canonical paper while retaining the matched version and passages. | AT-SEARCH-DEDUP-001 |
| FR-007 | Required | Search | Return score components, matched evidence snippets, model/index revisions, and degradation diagnostics. | AT-API-SEARCH-002 |
| FR-008 | Required | Search | Apply filters for arXiv category, submitted/update year, processing readiness, and full-text availability. | AT-SEARCH-FILTER-001 |
| FR-009 | Required | Search | Permit graph expansion to be disabled per query for ablation and user inspection. | AT-GRAPH-TOGGLE-001 |
| FR-010 | Required | Search | Bound graph traversal by depth, fan-out, node budget, time budget, and edge confidence. | AT-GRAPH-BOUND-001 |
| FR-011 | Required | Ingestion | Create an ingestion job from arXiv categories/date/query/max-count selection. | AT-API-INGEST-001 |
| FR-012 | Required | Ingestion | Harvest arXiv metadata with checkpointed pagination and a global single-connection, one-request-per-three-seconds limiter. | AT-ARXIV-RATE-001 |
| FR-013 | Required | Ingestion | Use base arXiv ID as paper identity and versioned arXiv ID as immutable source-version identity. | AT-IDENTITY-001 |
| FR-014 | Required | Ingestion | Persist raw source responses and normalized metadata with source timestamps and adapter revision. | AT-DATA-PROV-001 |
| FR-015 | Required | Ingestion | Acquire PDFs only into private processing storage and record source license metadata where available. | AT-LICENSE-001 |
| FR-016 | Required | Ingestion | Process each version through an idempotent, resumable state machine. | AT-JOB-IDEMP-001 |
| FR-017 | Required | Ingestion | Parse PDF to TEI through GROBID and validate/fallback with PyMuPDF. | AT-PARSE-001 |
| FR-018 | Required | Ingestion | Store parser revision, input hash, output hash, warnings, duration, and quality flags. | AT-PARSE-PROV-001 |
| FR-019 | Required | Ingestion | Extract title, abstract, sections, paragraphs, bibliography, in-text markers, and page/offset provenance when available. | AT-PARSE-CONTENT-001 |
| FR-020 | Required | Ingestion | Chunk text without crossing paper versions and retain section, page, character, and token offsets. | AT-CHUNK-001 |
| FR-021 | Required | Ingestion | Generate embeddings in deterministic batches and bind every vector to model ID, revision, preprocessing hash, and dimension. | AT-EMBED-001 |
| FR-022 | Required | Ingestion | Synchronize derived search/graph projections through outbox events and make projection retries safe. | AT-OUTBOX-001 |
| FR-023 | Required | Ingestion | Expose job, stage, attempt, failure code, retry eligibility, and quarantine status. | AT-API-JOBS-001 |
| FR-024 | Required | Citation | Preserve every parsed bibliography entry even when unresolved. | AT-REF-001 |
| FR-025 | Required | Citation | Resolve arXiv identifiers exactly before applying normalized-title/author heuristics. | AT-REF-RESOLVE-001 |
| FR-026 | Required | Citation | Represent edge confidence, resolver method, source marker, context, and parser revision. | AT-CITE-EDGE-001 |
| FR-027 | Required | Citation | Prevent low-confidence or ambiguous matches from becoming high-confidence graph edges. | AT-CITE-CONF-001 |
| FR-028 | Required | Citation | Extract sentence and paragraph citation contexts and link them to bibliography entries. | AT-CITE-CTX-001 |
| FR-029 | Required | Citation | Create semantic edges only for a named snapshot/model/threshold and make them rebuildable. | AT-SEM-EDGE-001 |
| FR-030 | Conditional | Citation | Project canonical paper and edge data to Neo4j when the graph profile is enabled. | AT-NEO4J-PROJ-001 |
| FR-031 | Required | Synthesis | Create synthesis as a separate asynchronous resource from search. | AT-API-SYN-001 |
| FR-032 | Required | Synthesis | Freeze an evidence package before invoking any LLM provider. | AT-EVIDENCE-FREEZE-001 |
| FR-033 | Required | Synthesis | Constrain provider output to a versioned structured schema containing answer, claims, citations, caveats, and coverage. | AT-SYN-SCHEMA-001 |
| FR-034 | Required | Synthesis | Reject citations to source IDs or span IDs absent from the evidence package. | AT-SYN-CITE-001 |
| FR-035 | Required | Synthesis | Verify each material claim against at least one cited evidence span before publishing as verified. | AT-SYN-VERIFY-001 |
| FR-036 | Required | Synthesis | Return partial or failed status when verification cannot satisfy policy; do not silently fabricate support. | AT-SYN-FAILCLOSED-001 |
| FR-037 | Required | Synthesis | Implement the LLM behind a provider-neutral interface with local Pi/ACP and deterministic fake adapters. | AT-SYN-PORT-001 |
| FR-038 | Required | Synthesis | Keep Pi/ACP disabled unless explicitly configured and healthy. | AT-AGENT-FLAG-001 |
| FR-039 | Required | Synthesis | Deny or avoid agent terminal/filesystem tool execution for synthesis requests. | AT-AGENT-PERM-001 |
| FR-040 | Required | Synthesis | Stream provider progress internally while exposing stable job events/status to the UI. | AT-SYN-EVENT-001 |
| FR-041 | Required | API | Expose versioned REST endpoints and machine-readable OpenAPI. | AT-OPENAPI-001 |
| FR-042 | Required | API | Use stable error codes, correlation IDs, validation details, and retry guidance. | AT-API-ERROR-001 |
| FR-043 | Required | API | Use idempotency keys for ingestion and synthesis creation. | AT-IDEMP-API-001 |
| FR-044 | Required | API | Support cursor pagination for mutable/large collections and bounded offset pagination only for small reports. | AT-PAGE-001 |
| FR-045 | Required | UI | Provide minimal search, result inspection, synthesis status, ingestion status, and evaluation report views. | AT-UI-SMOKE-001 |
| FR-046 | Required | UI | Link to arXiv abstract/PDF pages instead of serving source PDFs. | AT-UI-LICENSE-001 |
| FR-047 | Required | Evaluation | Create immutable evaluation runs with dataset, snapshot, configuration, code, hardware, and seed provenance. | AT-EVAL-PROV-001 |
| FR-048 | Required | Evaluation | Run TF-IDF, BM25, generic dense, scientific dense, hybrid, reranked, and graph-enabled variants where dependencies are available. | EV-RET-MATRIX-001 |
| FR-049 | Required | Evaluation | Calculate P@K, Recall@K, nDCG@10, MRR, MAP, latency, throughput, and resource metrics. | AT-METRIC-001 |
| FR-050 | Required | Evaluation | Support per-query paired analysis, bootstrap confidence intervals, and a nonparametric/randomization significance method. | AT-STATS-001 |
| FR-051 | Required | Evaluation | Evaluate citation parsing, field extraction, identifier resolution, context linkage, and final edge correctness separately. | EV-CITE-001 |
| FR-052 | Required | Evaluation | Evaluate synthesis claim support, citation validity, source coverage, abstention, and unsupported-claim rate. | EV-SYN-001 |
| FR-053 | Required | Evaluation | Export machine-readable JSON/CSV and human-readable Markdown/HTML reports. | AT-EVAL-EXPORT-001 |
| FR-054 | Required | Operations | Provide liveness/readiness endpoints and component health details without secrets. | AT-HEALTH-001 |
| FR-055 | Required | Operations | Emit structured logs, metrics, and trace correlation across API, workers, stores, and agent gateway. | AT-OBS-001 |
| FR-056 | Required | Operations | Support retry, backoff, dead-letter/quarantine, replay, and reconciliation workflows. | OE-QUEUE-001 |
| FR-057 | Required | Operations | Back up canonical PostgreSQL and object manifests; derived indexes must be rebuildable. | OE-RESTORE-001 |
| NFR-001 | Target | Performance | Warm `fast` search p95 must be below 1,000 ms on the declared capstone hardware and G2-or-smaller snapshot. | EV-LAT-001 |
| NFR-002 | Target | Performance | Warm vector retrieval alone should have p95 below 150 ms for the declared snapshot. | EV-LAT-002 |
| NFR-003 | Target | Performance | Balanced search should have p95 below 1,500 ms; deep mode may exceed this but must obey a server timeout. | EV-LAT-003 |
| NFR-004 | Target | Performance | Synthesis should emit first visible progress within 3 seconds when provider capacity is available; full completion target is 20 seconds, not a hard search SLO. | EV-SYN-LAT-001 |
| NFR-005 | Required | Reliability | No acknowledged job may be lost after process restart; effects must be idempotent under at-least-once delivery. | AT-RESTART-001 |
| NFR-006 | Required | Reliability | A failed optional projection must not mark canonical paper processing failed when canonical data is intact. | AT-DEGRADE-001 |
| NFR-007 | Required | Reproducibility | All model and parser artifacts must be identified by immutable revision or content hash. | AT-REVISION-001 |
| NFR-008 | Required | Maintainability | Domain and application modules must not import concrete database, queue, LLM, or source clients. | AT-ARCH-IMPORT-001 |
| NFR-009 | Required | Portability | The core profile must run on Linux with Docker Compose and also support native Python development. | AT-COMPOSE-001 |
| NFR-010 | Required | Accessibility | The minimal UI must support keyboard navigation, labels, focus visibility, and non-color status indicators. | AT-A11Y-001 |
| NFR-011 | Required | Resource control | Every batch, graph traversal, provider call, and user request must have explicit time, size, and concurrency limits. | AT-LIMITS-001 |
| NFR-012 | Required | Data quality | Ready-paper counts and evaluation denominators must exclude or separately report quarantined, unresolved, and partially processed items. | AT-DQ-DENOM-001 |
| SEC-001 | Required | Security | Personal ChatGPT/Pi credentials must remain outside the repository, application database, logs, API responses, and browser storage. | AT-SECRET-001 |
| SEC-002 | Required | Security | The Pi/ACP gateway must bind to loopback/private interfaces, require a service token, and never be directly internet-exposed. | AT-AGENT-NET-001 |
| SEC-003 | Required | Security | Synthesis prompts must treat paper text as untrusted data and must not grant tool authority based on document instructions. | AT-PROMPT-INJECT-001 |
| SEC-004 | Required | Security | Uploaded/source PDFs must be size-limited, type-validated, malware-scanned where available, and processed with CPU/memory/time limits. | AT-PDF-SAFE-001 |
| SEC-005 | Required | Licensing | SciQuery must not serve stored arXiv PDFs unless the specific license and deployment policy permit redistribution. | AT-LICENSE-SERVE-001 |
| SEC-006 | Required | Licensing | The UI and API must preserve arXiv attribution and provide source links. | AT-ATTRIB-001 |
| SEC-007 | Required | Privacy | Search and synthesis logs must be redacted by default; full query text retention requires explicit local opt-in. | AT-LOG-REDACT-001 |
| SEC-008 | Required | Security | Dependency, container, and secret scanning must run in CI or the release checklist. | AT-SUPPLY-001 |
| OPS-001 | Required | Operations | Alert on sustained queue age, failure ratio, source-throttle violations, projection lag, disk pressure, and agent auth failure. | AT-ALERT-001 |
| OPS-002 | Required | Operations | Provide documented recovery for PostgreSQL restore, projection rebuild, stuck jobs, corrupt PDF, and model rollback. | OE-RUNBOOK-001 |
| OPS-003 | Required | Operations | All destructive administrative actions require confirmation, audit record, and dry-run where practical. | AT-ADMIN-SAFE-001 |
| EVAL-001 | Required | Evaluation | SciFact and the in-domain arXiv citation-context dataset are primary retrieval evidence. | EV-DATASET-001 |
| EVAL-002 | Conditional | Evaluation | TREC-COVID is a secondary cross-domain diagnostic and must not determine release acceptance. | EV-DATASET-002 |
| EVAL-003 | Required | Evaluation | Citation-derived queries must remove direct title, author, identifier, and citation-marker leakage from query text. | AT-LEAKAGE-001 |
| EVAL-004 | Required | Evaluation | The arXiv citation-context set must contain at least 200 resolved query-positive pairs for a final graph/retrieval comparison; 1,000 is the target. | EV-ARXIVSET-001 |
| EVAL-005 | Target | Evaluation | Verified unsupported-claim rate should be below 5%; 10% is the maximum release threshold for high-confidence published claims. | EV-HALL-001 |
| EVAL-006 | Target | Evaluation | Citation extraction should reach at least 85% F1 on the declared field/edge task, with stratified reporting and no concealment of long-tail failures. | EV-CITE-F1-001 |
| EVAL-007 | Hypothesis | Evaluation | Graph expansion improves Recall@10 or nDCG@10 over the same retrieval pipeline without graph expansion. | EV-GRAPH-001 |
| EVAL-008 | Hypothesis | Evaluation | SciQuery discovers 30% more relevant papers than selected baselines and reduces search effort; both claims require predeclared operational definitions. | EV-HYP-001 |

<!-- END 01-product/REQUIREMENTS-CATALOGUE.md -->

---

<!-- BEGIN 01-product/ACCEPTANCE-AND-SUCCESS-MODEL.md -->

# Acceptance and success model

## Release acceptance versus research success

A software release can be accepted even when a research hypothesis is not supported. Release acceptance concerns correctness, reproducibility, safety, operability, and completion of the declared evaluation. Research success concerns measured improvements. The final report must preserve this distinction.

## Mandatory release gates

| Gate | Pass condition |
|---|---|
| RG-01 Reproducible corpus | snapshot manifest can be rematerialized from source metadata; every member has an inclusion/exclusion status |
| RG-02 End-to-end ingestion | fixture and pilot sets complete with idempotent retry and visible failure taxonomy |
| RG-03 Search correctness | API contract tests pass; result provenance and deduplication are correct |
| RG-04 Citation integrity | unresolved references are preserved; resolved edges carry evidence/confidence; no silent ambiguous match promotion |
| RG-05 Synthesis safety | output schema, evidence freezing, citation ID validation, and fail-closed verification pass |
| RG-06 Evaluation reproducibility | primary benchmark matrix completes with manifests, per-query metrics, confidence intervals, and ablations |
| RG-07 Operations | backup/restore exercise and projection rebuild exercise complete |
| RG-08 Source compliance | arXiv throttle and non-redistribution controls pass; UI links to source |
| RG-09 Agent isolation | personal credentials absent from artifacts; gateway private and permission-restricted |
| RG-10 Documentation | requirement, design, test, risk, and decision traceability has no unexplained mandatory gaps |

## Performance gates

The under-one-second objective is tested only for `POST /v1/search` using `mode=fast`, warm services and models, a declared snapshot no larger than the largest successfully profiled corpus, and a fixed concurrency profile. Network time between the test driver and local deployment is included; LLM synthesis is excluded.

A failed performance target does not invalidate all research. The release may be labeled **functionally complete, target not achieved** when correctness gates pass and the bottleneck is measured and discussed.

## Search quality decision rule

For each primary dataset, report mean metric, 95% bootstrap confidence interval, per-query delta distribution, and an effect size. Graph or reranking is declared beneficial only when its benefit is not explained solely by retrieving more candidates or increasing latency beyond the compared budget.

## Synthesis publication policy

A synthesis may be returned as:

- `verified`: all material claims have valid evidence links and pass configured support checks;
- `partial`: verified claims are returned, with unsupported/uncertain claims removed and limitations stated;
- `failed`: evidence is insufficient, provider output is invalid, or verifier confidence is below policy.

The UI must not display `partial` as equivalent to `verified`.

<!-- END 01-product/ACCEPTANCE-AND-SUCCESS-MODEL.md -->

---

<!-- BEGIN 02-domain/BOUNDED-CONTEXTS.md -->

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

<!-- END 02-domain/BOUNDED-CONTEXTS.md -->

---

<!-- BEGIN 02-domain/DOMAIN-MODEL.md -->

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

<!-- END 02-domain/DOMAIN-MODEL.md -->

---

<!-- BEGIN 02-domain/PROCESSING-STATE-MACHINE.md -->

# Paper-version processing state machine

## States

| State | Meaning | Required persisted evidence |
|---|---|---|
| `DISCOVERED` | normalized metadata exists | raw response hash, adapter revision |
| `POLICY_CHECKED` | category/date/license/source policy evaluated | policy version and decision |
| `PDF_QUEUED` | private acquisition task scheduled | source URL, throttle scope |
| `PDF_ACQUIRED` | PDF stored and hashed | object key, content hash, size, MIME validation |
| `PDF_BLOCKED` | acquisition/storage prohibited or unavailable | reason code, source link |
| `PARSE_QUEUED` | parser work scheduled | parser profile |
| `PARSED` | structured parse accepted | TEI/text artifacts, parser run and quality report |
| `PARSE_PARTIAL` | fallback text accepted with limitations | missing structures and quality flags |
| `PARSE_FAILED` | all parser attempts exhausted | attempt/error taxonomy |
| `REFERENCES_EXTRACTED` | bibliography and markers persisted | counts, linkage coverage |
| `CHUNKED` | chunk set built | chunker revision and boundaries |
| `EMBEDDED` | required embeddings persisted | model/build IDs and vector counts |
| `PROJECTION_PENDING` | derived index/graph synchronization outstanding | outbox events |
| `READY` | mandatory search assets and metadata available | readiness policy version |
| `QUARANTINED` | operator or policy excludes version from ready corpus | reason and review history |
| `SUPERSEDED` | newer version is current, but this version remains immutable | successor version ID |

## Transition rules

- Transitions require optimistic version checks.
- A worker may repeat a stage with the same input and processor revision; the resulting output hash must match or trigger a nondeterminism warning.
- Reprocessing after parser/model/chunker changes creates a new `processing_generation`. The active generation switches only after all mandatory outputs validate.
- `READY` does not require every reference to resolve, Neo4j projection, OpenSearch projection, or synthesis availability.
- `PARSE_PARTIAL` can become `READY` only under a readiness policy that explicitly permits abstract/title-only or degraded full text; evaluation must report this population separately.
- `QUARANTINED` is terminal for a generation but may be superseded by a reviewed new generation.

## Standard failure codes

`SOURCE_RATE_LIMIT`, `SOURCE_HTTP_TRANSIENT`, `SOURCE_NOT_FOUND`, `PDF_CONTENT_TYPE_INVALID`, `PDF_TOO_LARGE`, `PDF_ENCRYPTED`, `PDF_MALFORMED`, `OBJECT_STORE_UNAVAILABLE`, `GROBID_TIMEOUT`, `GROBID_INVALID_TEI`, `PYMUPDF_FAILURE`, `EMPTY_TEXT`, `REFERENCE_LINKAGE_LOW`, `CHUNK_LIMIT_EXCEEDED`, `MODEL_OOM`, `MODEL_REVISION_MISSING`, `VECTOR_DIMENSION_MISMATCH`, `PROJECTION_REJECTED`, `POLICY_LICENSE_BLOCK`, `OPERATOR_QUARANTINE`, `UNKNOWN`.

Each code declares retryability, maximum attempts, backoff, escalation, and whether fallback is permitted.

<!-- END 02-domain/PROCESSING-STATE-MACHINE.md -->

---

<!-- BEGIN 03-architecture/ARCHITECTURE-OVERVIEW.md -->

# Architecture overview

## Architectural style

SciQuery uses a modular monolith with process separation:

- `api`: synchronous REST and static UI;
- `worker-default`: metadata, orchestration, projections, evaluation coordination;
- `worker-cpu`: PDF validation/parsing post-processing, chunking, lexical work;
- `worker-model`: embeddings, reranking, local NLI/verification on GPU when available;
- `agent-gateway`: local Node ACP client, optional and isolated;
- external infrastructure processes: PostgreSQL/pgvector, Redis, S3-compatible storage, GROBID, and optional OpenSearch/Neo4j.

Deployment separation exists for workload control, not because the domain is split into distributed microservices. All Python processes use the same versioned application package and canonical database schema.

## Components

### API composition root

Creates request-scoped units of work, authenticates the single-user service token when enabled, validates Pydantic contracts, calls application services, emits correlation IDs, and serves the minimal UI. It does not perform PDF parsing or model inference inline except query embeddings in the fast path when configured.

### Ingestion orchestrator

Materializes source selections, creates child jobs, enforces stage prerequisites, and advances paper readiness. It does not call arXiv without the global rate limiter.

### Source adapter

Encapsulates arXiv Atom API and OAI-PMH behavior, identifier parsing, source links, response caching, checkpoints, and conditional requests. It returns canonical source DTOs and preserves raw responses.

### Document pipeline

Acquires private research PDFs, validates and hashes them, sends them to GROBID, validates TEI, uses PyMuPDF for page/text cross-checks and fallback, builds structured document objects, extracts references/citation markers, and chunks content.

### Representation pipeline

Loads a declared local model revision, embeds title/abstract and optionally chunks, writes canonical vector rows, builds HNSW indexes, and emits projection events. It has deterministic test and CPU/GPU profiles.

### Retrieval engine

Coordinates candidate providers through ports: dense retriever, sparse retriever, reranker, graph expander, and result assembler. It measures every stage independently and supports feature flags for ablation.

### Citation resolver/graph

Resolves exact arXiv IDs first, then DOI if present, then conservative title/author/year matching. It stores canonical edges in PostgreSQL. A projection worker mirrors eligible nodes/edges to Neo4j.

### Synthesis service

Builds evidence packages, invokes providers, validates response schemas, verifies claims, and persists publication state. Provider adapters include deterministic fake and local Pi/ACP. Search never depends on this service.

### Evaluation runner

Reads immutable dataset/snapshot/configuration manifests, executes experiment matrices, calculates metrics/statistics, and exports reports. Final-run writes are append-only.

## Canonical and derived stores

| Store | Role | Failure effect | Recovery |
|---|---|---|---|
| PostgreSQL + pgvector | canonical metadata, workflow, text/chunks, references/edges, embeddings, search/evaluation records | system not ready | restore backup/WAL, then reconcile |
| Object storage | private source and derived artifacts | affected processing/synthesis unavailable | restore objects or reacquire permitted inputs; verify hashes |
| Redis | transient queue/broker, locks/caches where safe | workers pause; no canonical loss | restart and replay undispatched/outstanding jobs |
| GROBID | stateless parse service | ingestion parser stages pause/fallback | restart; jobs retry |
| OpenSearch | optional sparse/hybrid projection | degrade to PostgreSQL FTS | rebuild from canonical chunks/metadata |
| Neo4j | optional graph projection | graph disabled or PostgreSQL traversal | rebuild from canonical edges |
| Pi/ACP gateway | optional synthesis provider | synthesis unavailable; search remains available | reauthenticate/restart or use alternate provider |

## Consistency model

Canonical transactions are strongly consistent within PostgreSQL. Derived stores are eventually consistent. Search defaults to an active sealed index build; it must never mix vector dimensions or model revisions. A response includes projection watermarks so evaluation can reject stale runs.

## Scalability posture

At capstone scale, one PostgreSQL instance and one worker host are sufficient. Horizontal worker scaling is safe because leases/idempotency prevent duplicate effects. The architecture can later split contexts, but no split is required before evidence demonstrates a bottleneck.

<!-- END 03-architecture/ARCHITECTURE-OVERVIEW.md -->

---

<!-- BEGIN 03-architecture/RUNTIME-FLOWS.md -->

# Runtime flows

## Fast search critical path

1. API validates and resolves active snapshot/index build.
2. Query normalizer creates canonical text and filter predicate.
3. Query embedding executes locally or through model worker with a strict deadline.
4. Dense HNSW and sparse retrieval execute concurrently.
5. Candidate sets are converted to paper-level candidates and fused with RRF.
6. A small rerank set is scored if its remaining budget permits; otherwise the response declares rerank skipped.
7. One-hop graph expansion may run under a small node/time budget, depending on profile.
8. Results are assembled with stored passages and score components.
9. Search run is persisted asynchronously or in a bounded write transaction.

No Pi/ACP call appears in the search path.

### Reference latency budget for `fast`

| Stage | p95 budget |
|---|---:|
| request/auth/validation | 25 ms |
| query embedding | 120 ms |
| dense + sparse candidate retrieval (parallel wall time) | 180 ms |
| fusion/filter/dedup | 35 ms |
| bounded reranking | 400 ms |
| bounded graph expansion | 100 ms |
| assembly/persistence/serialization | 90 ms |
| contingency | 50 ms |
| total | 1,000 ms |

The budget is a design allocation, not an achieved measurement. When a stage exceeds its deadline, mode policy decides whether to skip it, degrade, or return timeout.

## Ingestion flow

Source harvest is serialized globally per arXiv policy. Downstream processing is parallelized by paper version with separate queues. Each stage commits canonical outputs before emitting the next event. Large model batches group ready chunks across papers while retaining per-item failure mapping.

## Synthesis flow

API creates a job and returns `202`. Worker assembles evidence and calls `agent-gateway` over authenticated localhost/private HTTP. The gateway spawns or connects to `pi-acp`, performs ACP initialize/session/prompt, collects streamed text, denies tool permissions, and returns a bounded raw response. Python validates and verifies. UI polls or uses server-sent events for status; the reference skeleton implements polling first.

## Projection flow

Canonical changes emit outbox events. OpenSearch and Neo4j consumers upsert by canonical IDs/revisions. Projection watermarks are stored in PostgreSQL. Rebuild uses a new index/database namespace; after validation, an atomic alias/pointer switch activates it.

<!-- END 03-architecture/RUNTIME-FLOWS.md -->

---

<!-- BEGIN 03-architecture/DEPLOYMENT-PROFILES.md -->

# Deployment profiles

## Profile D0 — deterministic test

- SQLite/in-memory repositories only in unit tests; no external model or network.
- Hash-based deterministic embeddings and fake reranker/provider.
- Small fixture corpus committed as metadata/text only.
- Purpose: contract, state-machine, and CI speed.

## Profile D1 — CPU development/core

- PostgreSQL + pgvector, Redis, MinIO-compatible object store, GROBID.
- PostgreSQL FTS for sparse retrieval; canonical PostgreSQL graph traversal.
- Small local embedding/reranker models or deterministic adapter.
- Agent gateway optional and run on host, not in shared CI.
- Expected corpus: 100–1,000 papers.
- No sub-second promise; functionality and correctness only.

## Profile D2 — single-GPU capstone/full

- D1 plus OpenSearch and Neo4j for baseline/ablation.
- One CUDA-capable worker for embeddings/reranking/verification.
- Pi/ACP gateway runs on the trusted operator machine, bound to loopback/private network.
- Expected corpus: progressive G1/G2, stretch G3 if resources permit.
- Search SLO measured here after warm-up.

## Profile D3 — production evolution reference

Not a first-release deliverable. Would require managed authentication, tenant boundaries, managed stores, autoscaling, dedicated model serving, API-key or enterprise-token provider authentication, restricted egress, security review, and formal content/licensing policy. Personal subscription credentials are prohibited.

## Resource envelopes

| Component | CPU dev starting allocation | Single-GPU starting allocation | Hard controls |
|---|---:|---:|---|
| PostgreSQL | 2 vCPU / 4–8 GB | 4 vCPU / 12–24 GB | statement timeout; connection pool; disk alert |
| GROBID | 2 vCPU / 4 GB | 4 vCPU / 8 GB | one/few concurrent parses; request timeout |
| OpenSearch | disabled | 2–4 vCPU / 4–8 GB heap | heap cap, circuit breakers, index size alert |
| Neo4j | disabled | 2 vCPU / 4–8 GB | page cache/heap cap; query timeout |
| model worker | CPU constrained | GPU VRAM dependent | batch token/vector cap; OOM retry with smaller batch |
| agent gateway | host process | host process | concurrency 1 by default; prompt/evidence cap; timeout |

Actual limits are calibrated during G1 profiling and recorded in deployment manifests.

<!-- END 03-architecture/DEPLOYMENT-PROFILES.md -->

---

<!-- BEGIN 04-data-and-storage/DATA-ARCHITECTURE.md -->

# Data architecture

## Source-of-truth rules

PostgreSQL is authoritative for identities, normalized metadata, workflow states, structured text, references, edges, model metadata, vector rows, search records, and evaluation manifests. Object storage is authoritative only for named binary/large artifacts whose hashes and metadata are recorded in PostgreSQL. OpenSearch and Neo4j are disposable projections.

## Identity strategy

- Internal IDs are UUIDv7-compatible UUIDs generated by the application.
- `paper(source, source_key)` is unique; initial source is `arxiv` and source key is the base identifier.
- `paper_version(source, source_version_key)` is unique; source version key includes `vN`.
- Authors are not globally resolved in v1. `author` rows represent normalized display entities and retain source-provided names; ORCID may improve identity where present.
- A bibliography entry is local to a citing version and stable by ordinal plus raw-text hash.
- External identifiers are stored in a typed table to avoid overloading DOI/arXiv semantics.

## Immutability and versioning

Raw source records, source versions, artifacts, parser runs, model registry entries, index builds, sealed snapshots, evidence packages, and final evaluation runs are append-only. “Active” pointers select an immutable generation. Corrections supersede prior records and preserve audit history.

## Data quality dimensions

| Dimension | Example signal |
|---|---|
| completeness | abstract present, section count, bibliography count, citation-marker linkage rate |
| validity | arXiv ID syntax, publication dates, vector dimension, non-overlapping chunk offsets |
| consistency | source title versus parsed title, PDF page count versus parser coordinates |
| uniqueness | duplicate source key/version/hash detection |
| timeliness | source update-to-ingestion lag, projection lag |
| provenance | source response, parser/model/chunker/resolver revision and input hashes |
| confidence | reference parsing, resolution, edge and verification confidence |

Quality flags do not disappear when a paper becomes ready. Search/evaluation filters can include or exclude them explicitly.

## Data partitions and indexing

At small scale, ordinary tables are sufficient. High-volume append tables (`job_attempt`, `search_run`, `metric_observation`, `outbox_event`) may be monthly partitioned only after profiling demonstrates benefit. Premature partitioning is avoided.

Required B-tree indexes cover source IDs, foreign keys, job state/next-run time, snapshot membership, active generations, and unresolved references. GIN indexes cover PostgreSQL full-text vectors and JSON fields only where query evidence exists. HNSW is built per active embedding profile.

## Retention defaults

- Metadata and normalized scholarly structure: retained while corpus exists.
- Private source PDFs: retained for the research project or shorter policy; never served directly.
- Raw GROBID TEI and parser reports: retained to support audit/reprocessing.
- Query text: hash-only by default; optional local full-text retention with explicit configuration.
- Raw Pi provider response: 30 days by default, or until verification/debug is complete; access restricted.
- Logs: 14–30 days local; metrics longer where storage permits.
- Derived projections: replaceable; old completed build retained until new build validation plus rollback window.

<!-- END 04-data-and-storage/DATA-ARCHITECTURE.md -->

---

<!-- BEGIN 05-document-ingestion/ARXIV-SOURCE-SPEC.md -->

# arXiv source adapter specification

## Source strategy

The first release uses arXiv only. Metadata acquisition has two modes:

- **OAI-PMH incremental harvest:** preferred for date/category-oriented corpus construction and periodic metadata updates.
- **Atom API targeted discovery:** used for operator queries, specific identifiers, bootstrap samples, and low-volume validation.

The adapter stores raw responses before normalization. It identifies itself using a descriptive user agent and operator contact. All legacy arXiv interfaces share a process-wide limiter: one connection and no more than one request every three seconds. Retries increase delay; they never parallelize around the limit.

## Selection policy

A corpus policy contains:

- included arXiv categories, initially a reviewed subset such as `cs.AI`, `cs.CL`, `cs.CV`, `cs.IR`, `cs.LG`, `cs.NE`, `cs.RO`, and `stat.ML`;
- date interval based on submitted or updated date;
- optional query expression;
- maximum metadata records and maximum PDFs;
- language policy (`en` heuristic/metadata where available);
- version policy (`latest` for active search plus all observed version metadata);
- withdrawal and replacement handling;
- private-PDF retention profile;
- readiness threshold.

The final policy must be frozen and hashed. Category choice is part of research scope and must not be silently expanded.

## Identifier parsing

Support modern IDs (`YYMM.number`) and legacy IDs (`archive/YYMMnumber`), each optionally suffixed with `vN`. Normalization preserves case only where legacy semantics require it, validates version >=1, and separates base/source-version keys.

## Metadata mapping

| arXiv field | Canonical destination |
|---|---|
| id | base ID + versioned ID, abstract link |
| title | version title + normalized title |
| summary | abstract |
| authors | ordered source names; optional affiliations |
| category/primary_category | version categories |
| submitted/updated | version timestamps |
| comment | comments |
| journal_ref | journal reference |
| doi | external identifier |
| license | source license URI/code |
| links | abstract/PDF/source links with rel/type |

Normalization collapses whitespace but retains raw metadata. LaTeX-like title text is preserved and separately normalized for matching.

## Incremental checkpoints

A checkpoint records adapter mode, set/category, from/until date, resumption token or API offset, last successful request hash, last source timestamp, and completion. A failed page is retried with the same cursor. The adapter must not advance the cursor until all records in the page are durably upserted.

## PDF acquisition policy

PDFs are downloaded only for private research processing. The application records license metadata but does not assume that every PDF is redistributable. It validates redirect host, content type/signature, size, page count, encryption, and content hash. The UI returns arXiv links, never application PDF URLs.

## Backoff

- minimum normal interval: 3 seconds plus small jitter;
- transient 429/5xx/network: exponential backoff beginning above the normal interval, capped at 15 minutes;
- `Retry-After`: respected when greater;
- maximum request attempts: 5 by default;
- circuit opens after configured rolling failure threshold;
- a source job preserves its cursor and becomes `RETRY_WAIT` rather than spawning replacements.

<!-- END 05-document-ingestion/ARXIV-SOURCE-SPEC.md -->

---

<!-- BEGIN 05-document-ingestion/INGESTION-PIPELINE.md -->

# Ingestion pipeline

## Stage 0 — plan and preflight

Validate the selection policy, storage capacity estimate, category allowlist, date interval, maximum counts, source user agent/contact, GROBID health, model availability, and database schema. Return an estimate and require explicit execution for large jobs.

## Stage 1 — metadata discovery

Fetch a source page under the global limiter; persist the raw response; parse records; upsert paper and immutable versions; preserve authors/categories/identifiers; classify withdrawn/replaced records; emit `PaperVersionObserved` events. Duplicate observations update only mutable observation metadata, not immutable version content.

## Stage 2 — policy decision

Apply category/date/language/version/license/limit policy. Record a versioned decision with reason codes. Metadata-only records may be retained even when the PDF is not acquired.

## Stage 3 — private PDF acquisition

Stream download with limits, validate `%PDF-` signature and MIME, hash while streaming, reject suspicious redirects, and store under a private prefix. Encrypted, malformed, or oversized files receive explicit failure codes. A hash match reuses an existing object where policy permits.

## Stage 4 — structured parse

Submit PDF to GROBID's full-text endpoint with a bounded timeout and concurrency. Validate XML well-formedness, TEI namespace, title/abstract/body/reference counts, and page coverage. PyMuPDF independently inspects page count and extracts fallback text. The accepted parse profile may be:

- `GROBID_FULL`: structured sections and references accepted;
- `GROBID_WITH_PYMUPDF_TEXT`: GROBID references plus fallback body text;
- `PYMUPDF_PARTIAL`: plain text/title/abstract only, no high-confidence citation graph;
- `REJECTED`: insufficient content.

## Stage 5 — scholarly structure

Convert TEI to normalized internal sections/paragraphs, retaining source XML IDs, page coordinates, and character offsets. Extract bibliography entries and in-text markers. Link markers to references. Compute quality metrics and preserve parser warnings.

## Stage 6 — chunking

Create paper-level representation text and chunk-level evidence spans. The first default profile is section-aware, 384 target tokens, 64-token overlap, maximum 512 tokens, minimum 80 tokens except abstracts/captions. Never cross section boundaries unless a section is shorter than minimum; never cross paper versions.

## Stage 7 — representations

Embed title+abstract for paper retrieval. Optionally embed body chunks for passage retrieval and citation contexts for analysis. Use deterministic preprocessing, length sorting, dynamic batch size, OOM reduction, and per-item result mapping. Store vectors only after dimension and finite-value validation.

## Stage 8 — reference resolution and graph edges

Run exact identifier resolution, then conservative heuristic resolution. Extract citation contexts and create eligible citation edges. Semantic edges are produced as an offline build, not inline per paper, to avoid order-dependent thresholds.

## Stage 9 — projections and readiness

Update PostgreSQL search documents; emit OpenSearch/Neo4j projection events if enabled; mark `READY` when mandatory canonical data and active primary representation exist. Optional projection lag is visible and may restrict final evaluation until caught up.

## Throughput control

Queues are separated to prevent source/API, parser, CPU, GPU, and projection tasks from starving one another. Backpressure pauses scheduling when queue age, disk usage, model memory, or projection lag exceeds configured thresholds.

<!-- END 05-document-ingestion/INGESTION-PIPELINE.md -->

---

<!-- BEGIN 06-semantic-retrieval/RETRIEVAL-PIPELINE.md -->

# Retrieval pipeline specification

## Query modes

| Mode | Dense | Sparse | Rerank | Graph | Typical use |
|---|---|---|---|---|---|
| `fast` | top 80–100 | top 80–100 | top 20, deadline-aware | optional one-hop, small budget | interactive search, p95 <1 s target |
| `balanced` | top 150 | top 150 | top 50 | one-hop + citation-context features | default research search |
| `deep` | top 300 | top 300 | top 100 | depth up to two, higher node budget | exploratory analysis; asynchronous allowed later |

Exact K values are configuration and benchmark variables. Response size remains bounded independently of candidate size.

## Query normalization

- Unicode NFKC and whitespace normalization;
- preserve punctuation meaningful to model names, formulas, and versions;
- no aggressive stemming before dense embedding;
- sparse tokenizer/analyzer has its own versioned pipeline;
- reject control characters and excessive repeated tokens;
- treat a direct arXiv ID as an identifier lookup plus optional related search;
- language detection is advisory; first release warns/rejects clearly non-English queries according to policy.

## Candidate retrieval

### Dense paper retrieval

Primary representation is title+abstract. Use cosine distance with HNSW. Query embedding uses the model's declared query instruction/adapter when required. Retrieve more than final K to permit filtering, deduplication, reranking, and graph analysis.

### Dense passage retrieval

Optional second channel retrieves chunks for evidence. Paper ranking aggregates top passage scores using a declared method (max plus capped mean of top N). Passage retrieval must not allow one long paper to dominate through chunk count.

### Sparse retrieval

Core profile uses PostgreSQL FTS. Full evaluation uses OpenSearch BM25. Paper title and abstract receive higher field weights than body. Query and document analyzer versions are recorded.

## Fusion

Default RRF score:

`rrf(d) = Σ_i w_i / (k_rrf + rank_i(d))`

where `i` is a retrieval channel, absent candidates contribute zero, `k_rrf` defaults to 60, and channel weights default to 1 until validated. RRF is chosen because raw dense/BM25 scores are not directly calibrated.

Tie-breaking order is deterministic: fused score, best rerank score where present, best source rank, updated date only when explicitly configured, then canonical paper ID.

## Reranking

The cross-encoder input is query plus a bounded paper representation: title, abstract, optional matched passage, and selected metadata. It never receives hundreds of full papers. Scores are stored raw and optionally calibrated on a held-out set. Reranking runs in batches, honors deadline/cancellation, and returns per-item failures without dropping the entire query.

## Graph expansion

Seeds are the top fused/reranked papers before graph expansion. Eligible neighbors come from high-confidence citations and, in deep mode, active semantic edges. Candidate graph features include seed rank, direction, edge confidence, citation-context relevance, path length, independent retrieval evidence, and duplicate-seed support.

A graph-only candidate must meet a minimum textual relevance threshold unless the query explicitly asks for citation lineage/foundational work. This prevents graph popularity from replacing topical relevance.

## Final selection

Final score is a versioned policy, not an implicit formula hidden in code. Initial policy:

- reranker or fused relevance is primary;
- graph feature supplies a capped boost;
- exact identifier/title match supplies a transparent boost;
- optional recency is off by default;
- duplicate versions collapse to canonical paper;
- final result preserves the version used for evidence.

Use max marginal relevance only as an optional diversity experiment; it must not be enabled in baseline comparisons without declaration.

<!-- END 06-semantic-retrieval/RETRIEVAL-PIPELINE.md -->

---

<!-- BEGIN 06-semantic-retrieval/HNSW-INDEX-SPEC.md -->

# HNSW index specification

## Index units

Maintain separate logical indexes for paper representations and evidence chunks. Paper retrieval is mandatory. Chunk retrieval is optional but recommended for synthesis evidence.

## Initial parameters

| Parameter | Initial value | Tuning range |
|---|---:|---:|
| distance | cosine | fixed unless model requires dot product |
| `m` | 16 | 8, 16, 24, 32 |
| `ef_construction` | 128 | 64, 128, 256 |
| query `ef_search` | 80 fast / 160 balanced | calibrated by recall-latency curve |
| paper candidate K | 100 | 50–300 |
| chunk candidate K | 150 | 50–500 |

These are starting values, not universal optima.

## Build procedure

1. Select immutable model/preprocessing and corpus scope.
2. Validate vector count, dimension, finite values, duplicate entities, and expected membership.
3. Load vectors before index creation when bulk-building a new profile.
4. Set maintenance memory and worker settings within host limits.
5. Build HNSW concurrently where supported and monitor memory/disk/time.
6. Validate exact-scan recall on a stratified query sample.
7. Benchmark p50/p95 under cold/warm and concurrent load.
8. Record index parameters/artifact manifest.
9. Activate through `active_index` pointer only after validation.

## Filter behavior

Approximate search with restrictive filters can lose candidates if filtering occurs after ANN candidate exploration. The retrieval adapter must oversample under filters, use iterative scans/features supported by the selected pgvector version, or fall back to a two-step/exact strategy for small filtered subsets. Filtered recall receives dedicated tests.

## Memory profiling

At each achieved corpus gate, record table bytes, vector bytes, HNSW index bytes, build peak RSS, build time, query resident memory, and cache state. Estimate rather than assume 100K scale. Synthetic-vector tests may validate architecture but must be labeled as synthetic.

## Index drift

A growing live index is acceptable for interactive use, but final evaluation uses an immutable build over a sealed snapshot. Incremental insertions after sealing require a new build/run designation.

<!-- END 06-semantic-retrieval/HNSW-INDEX-SPEC.md -->

---

<!-- BEGIN 06-semantic-retrieval/SEARCH-SLO-AND-BENCHMARK.md -->

# Search SLO and performance benchmark

## SLO statement

On the declared single-GPU capstone profile, with services healthy, models and indexes warm, and a sealed snapshot no larger than the highest completed corpus gate, `POST /v1/search` in `fast` mode targets:

- p50 ≤ 500 ms;
- p95 < 1,000 ms;
- p99 ≤ 1,500 ms;
- error rate < 1% excluding client validation;
- no deadline violation silently converted to an apparently complete response.

The SLO excludes synthesis, source ingestion, first-time model loading, index builds, and external arXiv network time.

## Load profiles

- single-user interactive: 1 virtual user, think time 2–10 s;
- release load: 5 requests/s sustained 10 minutes;
- burst: 20 requests/s for 30 seconds;
- stress: 100 virtual users ramped gradually, used to locate saturation rather than as a release promise.

## Method

1. Pin snapshot, models, index builds, configuration, and code commit.
2. Record hardware/OS/container resources and thermal/power settings where relevant.
3. Warm each query/model/index with a separate warm-up set.
4. Use a fixed stratified query set not used for tuning.
5. Run at least three repetitions in randomized order.
6. Capture end-to-end and stage-level histograms, queue time, CPU/GPU memory, utilization, disk/cache, and errors.
7. Compare cold-start separately.
8. Save raw samples; do not report only averages.

## Optimization order

Correctness → eliminate accidental serial work → cache query/model initialization → batch reranker → tune candidate K/ef_search → tune indexes → add hardware. Do not lower evidence quality or hide skipped stages merely to claim the SLO.

<!-- END 06-semantic-retrieval/SEARCH-SLO-AND-BENCHMARK.md -->

---

<!-- BEGIN 07-citation-knowledge-graph/GRAPH-MODEL.md -->

# Citation and semantic graph model

## Canonical graph

Nodes are canonical papers. Version details remain on edge provenance and node metadata. This keeps scholarly identity stable while allowing a citation from a specific citing version.

### Edge types

- `CITES`: explicit resolved bibliographic reference; directed.
- `SEMANTICALLY_SIMILAR`: derived model-specific relation; stored as directed top-neighbor edges even when similarity is symmetric, because neighborhood selection/rank is source-specific.

The two types are never collapsed. UI and ranking expose them distinctly.

## Node properties used in projection

`paper_id`, base arXiv ID, canonical title, active version year/date, primary/all categories, readiness, snapshot membership, canonical revision. Full abstract/body are not required in Neo4j.

## Citation edge properties

`citation_edge_id`, citing version, reference ID, confidence/tier, resolver method/revision, active flag, marker/context counts, canonical revision. Citation context text stays canonical in PostgreSQL/object storage; graph can store context IDs or short safe snippets if justified.

## Semantic edge generation

For each active paper representation in a sealed snapshot:

1. retrieve top N neighbors excluding self;
2. apply a similarity threshold and reciprocal/degree controls;
3. limit outgoing edges per paper;
4. record rank, similarity, model, preprocessing, snapshot, and build;
5. validate degree distribution and category/year biases;
6. activate the immutable edge build only after report approval.

A global threshold such as 0.80 is not assumed. The threshold is selected from pilot distributions and retrieval ablation.

## Graph projection consistency

Each projected node/edge includes canonical revision. Projection workers upsert and deactivate superseded edges. A reconciliation query compares counts and sampled hashes against PostgreSQL. Search responses include graph projection watermark/build ID.

## Supported graph queries

- outgoing/incoming citations for a paper;
- one-hop neighbors of seed papers;
- bounded two-hop paths;
- papers cited by multiple seeds;
- co-citation and bibliographic coupling diagnostics computed under budgets;
- intersection: papers citing both A and B;
- graph contribution paths for search explanations.

Unsupported: arbitrary unbounded path queries, graph completion, influence causality claims, or inferred “hidden citations.”

<!-- END 07-citation-knowledge-graph/GRAPH-MODEL.md -->

---

<!-- BEGIN 07-citation-knowledge-graph/MULTI-HOP-RETRIEVAL.md -->

# Multi-hop citation-aware retrieval

## Objectives

Graph expansion should recover relevant lineage or follow-up papers missed by text retrieval without turning popularity into relevance or exceeding the search budget.

## Seed selection

Use top textual candidates after fusion/reranking. Default seed count is 5–10. A seed must meet minimum relevance and not be a duplicate version. Seeds expose rank and score to graph features.

## Expansion policies

### One-hop citation policy

Collect both cited and citing neighbors with high-confidence active edges. Direction is a feature:

- outgoing citations often indicate foundations/related prior work;
- incoming citations may indicate follow-up, replication, or application.

This is not an intent guarantee.

### Two-hop deep policy

Allowed only in `deep`. Expand the best one-hop candidates, not every neighbor. Deduplicate paths, prevent cycles, and cap total nodes. Path length receives a penalty; a two-hop candidate normally requires independent textual relevance.

### Shared-neighbor policy

A candidate referenced by multiple high-ranked seeds can receive a capped support boost. Raw citation degree is normalized/capped to prevent canonical/popular papers from overwhelming niche relevance.

## Reference scoring policy

A graph candidate records:

- maximum/aggregate seed relevance;
- best path length;
- direction sequence;
- minimum/mean edge confidence;
- number of independent seed paths, capped;
- citation-context query relevance where available;
- independent dense/sparse/reranker score;
- degree-normalized features.

An initial rule-based blend is preferred over a trained learning-to-rank model because training labels are limited. Every coefficient is configuration and ablated.

## Budgets

| Mode | depth | seeds | per-seed fan-out | total nodes | graph wall time |
|---|---:|---:|---:|---:|---:|
| fast | 1 | 5 | 10 | 40 | 100 ms |
| balanced | 1 | 10 | 25 | 150 | 250 ms |
| deep | 2 | 15 | 30 then 10 | 500 | 1,000 ms |

Values are initial caps and tightened if hardware requires. Database query timeout is lower than API timeout.

## Ablation fairness

Compare graph-on and graph-off using identical dense/sparse candidates, reranker, final result limit, and total candidate budget where possible. Report graph-only discoveries, displaced relevant documents, latency, and category/degree biases.

<!-- END 07-citation-knowledge-graph/MULTI-HOP-RETRIEVAL.md -->

---

<!-- BEGIN 08-rag-and-synthesis/SYNTHESIS-ARCHITECTURE.md -->

# Synthesis architecture

## Boundary

Synthesis is an optional downstream consumer of search evidence. It never controls corpus membership, citation resolution, or ranking truth. The provider receives a bounded evidence package and returns a proposed structured answer. SciQuery remains responsible for schema validation, source-ID validation, claim verification, status, and publication.

## `SynthesisProvider` port

```python
class SynthesisProvider(Protocol):
    async def health(self) -> ProviderHealth: ...
    async def generate(
        self,
        request: ProviderRequest,
        *,
        timeout_seconds: float,
        cancellation: CancellationToken,
    ) -> ProviderResponse: ...
```

`ProviderRequest` contains prompt version, schema version, system instruction, user question, evidence records, output token limit, temperature policy, and correlation ID. It never contains object-store credentials, database credentials, arbitrary filesystem paths, or raw user secrets.

## Adapters

- `FakeSynthesisProvider`: deterministic CI and contract testing.
- `PiAcpSynthesisProvider`: calls the local Node agent gateway. Selected for the capstone demonstration.
- `OpenAIPlatformProvider`: future/optional usage-based API adapter; separate billing and credentials.
- `LocalModelProvider`: future local inference adapter if a suitable generative model is hosted.

## Evidence package

An evidence package is immutable and includes:

- normalized question and optional synthesis intent;
- snapshot/search/configuration IDs;
- ordered sources with stable `S1`, `S2`, … IDs;
- arXiv ID/version, title, authors, year, source links;
- selected chunks with stable `S1-C1` span IDs, section/page/offset, content hash, and exact text;
- citation paths/context IDs used for graph-informed evidence;
- coverage and truncation decisions;
- total token estimate and package hash.

## Context selection

Use a two-level budget:

1. source budget ensures paper diversity and prevents one paper from consuming all context;
2. span budget selects top evidence chunks using passage relevance, section diversity, and result rank.

Default starting limits: 10 sources, 3 spans/source, 12,000 evidence tokens, 1,500 output tokens. These are provider/model dependent and must be configured below actual context limits.

## Publication rule

The provider response is never returned directly as `verified`. It passes parsing, source/span ID validation, claim normalization, evidence checks, and policy. A raw provider answer may be retained as a restricted artifact for debugging but is not the user-facing final result.

<!-- END 08-rag-and-synthesis/SYNTHESIS-ARCHITECTURE.md -->

---

<!-- BEGIN 08-rag-and-synthesis/PI-ACP-INTEGRATION.md -->

# Pi Agent ACP integration specification

## Selected profile

The capstone uses Pi as the LLM integration layer and `pi-acp` as an ACP bridge to Pi's RPC mode. The user authenticates Pi interactively with the OpenAI ChatGPT/Codex subscription via Pi's `/login` provider flow. This design is limited to one trusted local operator.

## Why a separate gateway

The main application is Python. ACP and Pi are Node-oriented process integrations. A small Node gateway isolates:

- process lifecycle and ACP JSON-RPC;
- subscription-authenticated Pi configuration;
- streaming/event translation;
- permission denial;
- concurrency and timeout enforcement;
- provider volatility from the Python domain/application layer.

The gateway is not a general coding-agent API.

## Process topology

```text
FastAPI/worker --private HTTP + bearer token--> agent-gateway
agent-gateway --ACP JSON-RPC over stdio--> pi-acp
pi-acp --Pi RPC--> pi
pi --interactive local auth cache--> OpenAI/Codex entitlement
```

Pi and `pi-acp` are installed/configured on the trusted host. Their auth/session directories are not mounted into the API/worker containers. The gateway may run natively on the host or in a tightly controlled local container with only required auth mounts.

## Setup sequence

1. Install a locked Node 22+ runtime.
2. Install Pi using the currently documented package name and create a lock/compatibility manifest.
3. Run `pi`, execute `/login`, choose OpenAI ChatGPT/Codex, and complete browser authentication.
4. Confirm a simple interactive prompt.
5. Install/pin `pi-acp`; run its compatibility smoke test against the installed Pi revision.
6. Configure the SciQuery agent gateway with `PI_ACP_COMMAND`, an empty/sandbox working directory, a strong gateway token, allowed origin/service address, timeout, and max concurrency.
7. Start gateway bound to `127.0.0.1` or a private container network.
8. Run `scripts/agent_smoke_test.py` with fake mode, then live mode.

## ACP lifecycle

The gateway acts as an ACP client:

1. spawn `pi-acp` with stdin/stdout pipes;
2. send `initialize` with protocol/client capabilities;
3. create a session with an absolute sandbox `cwd` and no MCP servers;
4. send `session/prompt` with a single text prompt containing the synthesis instruction/evidence envelope;
5. consume session updates, collecting only bounded assistant text and safe status/tool metadata;
6. respond to permission requests by selecting a reject/deny option; no approval is delegated to documents or the model;
7. stop on protocol stop reason, timeout, output limit, cancellation, or child exit;
8. close/kill child and redact diagnostics.

Because ACP and `pi-acp` evolve, all message shapes are isolated in `AcpTransport`, version-negotiated, and checked by golden contract fixtures. A compatibility upgrade requires CI tests plus a live local smoke test.

## Tool policy

Synthesis requires text generation only. Pi's coding tools (`read`, `write`, `edit`, `bash`) are not necessary. The gateway:

- uses an empty non-repository working directory;
- does not expose source PDFs or application code through the cwd;
- supplies no MCP servers;
- advertises no delegated filesystem/terminal capabilities;
- denies permission requests;
- treats tool invocation attempts as a security/quality event;
- can terminate a session after repeated tool attempts.

This is defense in depth; prompts alone are not a security boundary.

## Authentication and safety boundary

Personal ChatGPT/Pi credentials remain local. They are never copied into SciQuery `.env`, database, logs, ZIP artifacts, or browser. The gateway is private, token-authenticated, rate-limited, and disabled by default. A future public/automated deployment must use an approved programmatic authentication method, not a personal subscription session.

## Gateway API

`GET /health` returns process readiness and provider/auth indication without account identity or tokens.  
`POST /v1/generate` accepts a bounded provider request and returns raw text, stop reason, timings, protocol version, and redacted diagnostics. Only the Python synthesis service can call it.

## Timeouts and concurrency

Default maximum concurrent live Pi sessions is one. Queue additional synthesis jobs. Child startup, initialize, prompt, idle-stream, and total deadlines are separate. On timeout, send cancellation if supported, then terminate gracefully, then force kill after a short grace period.

## Known risks

- `pi-acp` describes itself as MVP-style and may introduce minor breaking changes.
- Subscription limits and availability are outside SciQuery's control.
- A coding-agent harness may attempt tools despite a synthesis-only prompt.
- Authentication caches are sensitive local files.
- Output behavior can change with provider/model revisions.

Mitigations are pinning, isolation, fake-provider CI, golden ACP tests, live pre-demo checks, bounded retries, and an alternate provider port.

<!-- END 08-rag-and-synthesis/PI-ACP-INTEGRATION.md -->

---

<!-- BEGIN 08-rag-and-synthesis/CLAIM-VERIFICATION.md -->

# Claim and citation verification

## Verification layers

### V1 Schema validity

The response must parse as JSON and validate against the versioned synthesis schema. Deterministic syntax cleanup may remove code fences or trailing whitespace. Semantic reconstruction of missing claims/citations is prohibited.

### V2 Referential integrity

Every `source_id` and `span_id` must exist in the evidence package; a span must belong to the stated source; claim IDs must be unique; citation arrays must be non-empty for material claims.

### V3 Quote/offset integrity

When a response includes quoted text or offsets, normalize safe whitespace and verify it occurs in the referenced span. Long copied passages are rejected/truncated according to quotation policy.

### V4 Lexical/semantic support

Use a layered, conservative verifier:

1. check key entities/numbers/negation against cited spans;
2. run local NLI/entailment model as a diagnostic score;
3. identify contradiction or insufficient support;
4. aggregate across cited spans without allowing an unrelated span to mask a contradiction;
5. apply calibrated thresholds from a held-out annotated set.

NLI is not treated as infallible. High-risk claims involving quantitative results, comparisons, causation, or “first/best” require direct textual support and stricter checks.

### V5 Coverage and citation placement

Every material sentence/claim has support; citations are attached to the relevant claim, not merely listed globally. Sources named in the answer must be in evidence.

## Policy outcomes

- direct/indirect supported claims remain;
- conflicting claims remain only with explicit uncertainty and both sides cited;
- unsupported claims are removed from the published answer or cause failure if removal breaks coherence;
- excessive unsupported ratio causes `FAILED`;
- low evidence coverage produces a limitations statement;
- verifier errors fail closed for verified publication.

## Manual audit protocol

Sample final syntheses across query types and source counts. Raters view each atomic claim and cited span, label `direct`, `indirect`, `conflicting`, or `unsupported`, and record citation correctness. At least 20% overlap supports inter-rater reliability. Three raters are ideal; two are the minimum practical design. Institutional guidance determines whether formal ethics review is needed.

<!-- END 08-rag-and-synthesis/CLAIM-VERIFICATION.md -->

---

<!-- BEGIN 09-api-and-contracts/API-DESIGN.md -->

# REST API design

## Conventions

- Base path: `/v1`.
- JSON UTF-8 request/response except static UI and metrics.
- RFC 3339 UTC timestamps.
- UUIDs are opaque.
- `X-Correlation-ID` accepted/generated and echoed.
- Creation endpoints accept `Idempotency-Key` where declared.
- Errors use `application/problem+json`-compatible structure with stable SciQuery code.
- Request body, list limits, timeouts, and pagination are bounded.
- The first release uses a single service/user bearer token when authentication is enabled. The contract is authorization-ready but not multi-tenant.

## Resource model

- Search is synchronous and returns a `search_run_id`.
- Synthesis, ingestion, projection rebuilds, and evaluation are asynchronous jobs.
- Paper resources are read-only through the public API.
- Administrative actions use explicit endpoints and audit events.

## Endpoints

| Method/path | Purpose |
|---|---|
| `GET /health/live` | process liveness |
| `GET /health/ready` | dependency/readiness summary |
| `GET /v1/system/capabilities` | enabled profiles, models, indexes, limits, no secrets |
| `POST /v1/search` | ranked search; no LLM |
| `GET /v1/search-runs/{id}` | retrieve recorded search/result details |
| `GET /v1/papers/{id}` | canonical paper/version details |
| `GET /v1/papers/{id}/graph` | bounded neighborhood |
| `POST /v1/syntheses` | create synthesis job from search/query selection |
| `GET /v1/syntheses/{id}` | status and verified/partial result |
| `POST /v1/syntheses/{id}/cancel` | cooperative cancellation |
| `POST /v1/ingestions/arxiv` | create source-selection ingestion job |
| `GET /v1/jobs/{id}` | job tree/status/attempt summary |
| `POST /v1/jobs/{id}/retry` | reviewed retry for eligible terminal job |
| `POST /v1/corpus-snapshots` | create/materialize snapshot |
| `POST /v1/corpus-snapshots/{id}/seal` | validate and seal snapshot |
| `POST /v1/evaluations` | create evaluation matrix run |
| `GET /v1/evaluations/{id}` | status/summary/report links |
| `GET /v1/evaluations/{id}/metrics` | metric observations |
| `GET /metrics` | Prometheus format; private operations endpoint |

## Search request limits

- query: 3–2,000 characters;
- result limit: 1–50, default 10;
- graph depth: 0–2, default by mode;
- selected category filters: max 50;
- timeout: server-controlled; client may request a lower deadline;
- deep mode may return `202` in a future version, but v1 keeps synchronous behavior with a longer bound.

## Error codes

`VALIDATION_ERROR`, `AUTH_REQUIRED`, `FORBIDDEN`, `NOT_FOUND`, `CONFLICT`, `IDEMPOTENCY_CONFLICT`, `SNAPSHOT_NOT_READY`, `INDEX_NOT_READY`, `SEARCH_DEGRADED`, `SEARCH_TIMEOUT`, `SOURCE_RATE_LIMITED`, `PROVIDER_UNAVAILABLE`, `PROVIDER_AUTH_REQUIRED`, `SYNTHESIS_SCHEMA_INVALID`, `SYNTHESIS_VERIFICATION_FAILED`, `JOB_NOT_RETRYABLE`, `LICENSE_POLICY_BLOCK`, `DEPENDENCY_UNAVAILABLE`, `INTERNAL_ERROR`.

## Compatibility

Fields may be added compatibly. Existing enum values are not repurposed. Breaking changes use a new major API path or negotiated media/schema version. Synthesis prompt/schema versions are independent from REST version.

<!-- END 09-api-and-contracts/API-DESIGN.md -->

---

<!-- BEGIN 10-security-privacy-and-licensing/SECURITY-ARCHITECTURE.md -->

# Security architecture

## Security posture

The first release is a trusted single-user research system, not an internet-facing SaaS. It still handles untrusted PDFs, untrusted document text, sensitive provider credentials, local processes with coding-agent capabilities, and multiple infrastructure services. Controls therefore focus on source ingestion safety, agent isolation, secret containment, network boundaries, and evidence integrity.

## Trust zones

1. **User/browser zone:** minimal UI; no provider credentials or source PDF access.
2. **API/application zone:** trusted application code; bearer-authenticated; no Pi auth directory.
3. **Worker/model zone:** parses untrusted content under resource limits; accesses private artifacts as needed.
4. **Data zone:** PostgreSQL/object storage/Redis; private network only.
5. **Projection zone:** OpenSearch/Neo4j; derived data; private network.
6. **Agent zone:** host-local gateway, `pi-acp`, Pi auth/session files; strongest isolation from public network and untrusted filesystem.
7. **External source/provider zone:** arXiv and OpenAI/Codex; egress allowlisted where practical.

## Authentication

- UI/API use a strong local bearer token or reverse-proxy local authentication.
- Tokens are hashed/configured outside source control.
- Operations endpoints may use a distinct admin token.
- Agent gateway uses a separate service token known only to the synthesis worker.
- Pi handles its own interactive authentication; SciQuery does not parse/copy those credentials.

## Authorization-ready design

Tables and services carry an optional owner/scope boundary in application architecture even though v1 has one owner. Future multi-user work requires a formal migration/ADR and cannot be achieved by merely adding a login page.

## Network controls

- Databases, Redis, object storage, GROBID, projections, and agent gateway are not published externally.
- Only API/UI port is exposed to the chosen local/private interface.
- Agent gateway binds to loopback/private network and rejects non-allowlisted hosts.
- Containers use isolated networks; optional services are not on the public edge network.
- Outbound source requests use TLS, host validation, and bounded redirects.

## Input controls

- JSON schema/Pydantic validation and request-size limits.
- PDF MIME/signature/size/page/encryption checks.
- XML parser configured against external entity expansion and oversized output.
- Graph/query/prompt/token/time budgets.
- Safe rendering: user/document text inserted with text nodes, never unsanitized HTML.
- Spreadsheet/CSV exports mitigate formula injection by prefixing dangerous leading characters.

## Audit

Audit events cover login/config changes where observable, corpus policy creation/sealing, destructive retention, job retries/quarantine, index activation, evaluation finalization, agent permission attempts, and export creation. Audit payloads are redacted and append-only.

<!-- END 10-security-privacy-and-licensing/SECURITY-ARCHITECTURE.md -->

---

<!-- BEGIN 10-security-privacy-and-licensing/ARXIV-LICENSING-POLICY.md -->

# arXiv licensing and content policy

## Policy basis

arXiv descriptive metadata may be used for discovery. E-prints remain subject to applicable copyright and license terms. The system therefore distinguishes private research processing from redistribution.

## Allowed first-release behavior

- retrieve/store/transform metadata;
- privately acquire and process PDFs for research;
- build search, citation graph, embeddings, and evaluation artifacts;
- display descriptive metadata and limited evidence snippets required for search/review, subject to project policy;
- direct users to the arXiv abstract page and source PDF;
- record the source-provided license URI/code where available.

## Prohibited default behavior

- serving stored arXiv PDFs or source packages from SciQuery;
- packaging corpus PDFs in exports, backups intended for sharing, or this specification archive;
- assuming “on arXiv” means Creative Commons redistribution;
- bypassing throttles, access mechanisms, robots controls, or source availability;
- representing SciQuery as endorsed by arXiv.

## License-aware fields

Each version/artifact stores source license URI, acquisition purpose, retention class, `redistribution_permitted` tri-state (`true`, `false`, `unknown`), decision basis, and decision timestamp/policy version. Unknown defaults to no redistribution.

## UI/API behavior

- source links prefer abstract page, with external PDF link clearly identified;
- no `/papers/{id}/pdf` application route exists;
- exports include metadata/source links and derived metrics, not source PDFs/full text;
- evidence snippets are bounded and used for research verification rather than full-text replacement;
- deletion/retention controls can remove source PDFs while retaining metadata and hashes.

## Corpus sharing

A reproducible corpus is shared as a manifest of arXiv IDs/versions, metadata hashes, selection policy, and processing configuration. Recipients reacquire content under their own compliant source access and rights assessment.

<!-- END 10-security-privacy-and-licensing/ARXIV-LICENSING-POLICY.md -->

---

<!-- BEGIN 11-observability-and-operations/OBSERVABILITY-SPEC.md -->

# Observability specification

## Correlation model

Every external request receives a correlation ID. Distributed traces propagate W3C trace context through API, queue messages, workers, GROBID, model calls, projection adapters, and agent gateway where supported. Jobs additionally carry stable job/attempt IDs; search and synthesis carry their resource IDs.

## Structured logs

JSON fields include `timestamp`, `severity`, `service`, `environment`, `version`, `event`, `correlation_id`, `trace_id`, `span_id`, safe entity IDs, stage, attempt, duration, status, error code, retryability, and configuration/model/index IDs. Free-form messages are secondary.

## Metrics

### API/search

- request count, error count, active requests;
- latency histogram by endpoint/mode/status;
- search stage latency: normalize, embed, dense, sparse, fusion, rerank, graph, assembly;
- candidate/result counts and degraded component count;
- cache hit/miss and timeout/skip counts.

### Ingestion/jobs

- discovered/processed/ready/partial/quarantined counts;
- queue depth/oldest age by queue;
- job success/retry/failure ratios by stage/code;
- arXiv request count/status/delay and throttle violation counter;
- PDF bytes/pages and acquisition duration;
- GROBID latency/status/quality distributions;
- chunk/vector/reference/edge counts;
- model batch tokens/items, latency, OOM and batch-reduction events.

### Graph/projections

- outbox pending/age, projection lag/watermark;
- OpenSearch/Neo4j upsert failures;
- active graph nodes/edges and reconciliation mismatch;
- graph query nodes expanded, paths, budget exhaustion.

### Synthesis

- jobs by status/provider;
- gateway health, child starts/crashes, ACP protocol errors;
- time to first update, total provider time, output bytes/tokens estimate;
- schema failures, unknown citations, support labels, unsupported-claim rate;
- permission/tool-request attempts;
- evidence sources/spans/tokens and truncation.

### Resources

CPU, RSS, disk, DB connections/locks/query time, Redis memory, object-store errors, OpenSearch heap, Neo4j heap/page cache, GPU utilization/memory/temperature where available.

## Tracing sampling

All error/slow requests are retained. Normal requests use configurable sampling; final performance runs may sample all traces if overhead is measured. Evidence/query content is not placed in span attributes.

## Dashboards

1. System readiness and dependencies.
2. Ingestion funnel and failure taxonomy.
3. Search SLO and stage latency.
4. Model/GPU performance.
5. Projection/graph health.
6. Synthesis verification and agent gateway.
7. Evaluation-run progress and resource utilization.

<!-- END 11-observability-and-operations/OBSERVABILITY-SPEC.md -->

---

<!-- BEGIN 12-testing-and-evaluation/TEST-STRATEGY.md -->

# Test strategy

## Test pyramid

### Unit tests

Pure functions and domain invariants: arXiv ID parsing, normalization, title/author matching features, state transitions, idempotency keys, chunk boundaries, RRF, graph budgets, evidence selection, schema/reference validation, metric calculations, bootstrap/randomization, redaction, and configuration checks.

### Component tests

Adapters against local/fake dependencies: PostgreSQL repositories, pgvector queries, arXiv response fixtures and limiter, GROBID TEI fixtures, PyMuPDF PDF fixtures, OpenSearch/Neo4j projection idempotency, object-store integrity, Dramatiq handler replay, model adapters with deterministic substitutes, ACP transport golden messages.

### Contract tests

OpenAPI request/response validation, JSON schemas, error catalogue, idempotency behavior, gateway HTTP contract, ACP version negotiation/update parsing, and outbox event schemas.

### Integration tests

Docker Compose core/full profiles: ingest a small permitted fixture; parse/chunk/embed; search sparse/dense; resolve a known citation; project and traverse graph; create fake synthesis; backup/restore/rebuild projection.

### End-to-end tests

Minimal UI search→inspect→synthesize flow, ingestion job status, evaluation report view, degraded search when optional components are stopped, and source link behavior.

### Non-functional tests

Security, latency/load, memory/index build, fault injection, recovery, data quality, accessibility, and license controls.

## Test data policy

Committed tests use tiny synthetic or clearly permitted fixtures, plus metadata/text snippets within appropriate limits. Full acquired corpus PDFs are not committed. Network tests are opt-in and never run in normal CI. Final evaluation datasets are materialized by scripts with license/source manifests.

## Quality gates

- formatting/type/lint/static architecture tests;
- unit/contract tests;
- migration and schema validation;
- core-profile integration smoke;
- security/secret/dependency scan;
- final evaluation and release evidence outside routine CI.

## Coverage

Line coverage is diagnostic, not a goal by itself. Mandatory domain/application modules target ≥85% branch coverage; adapters may be lower but require contract/integration coverage. Critical policies—licensing, idempotency, evidence validation, permission denial—require explicit tests regardless of aggregate coverage.

<!-- END 12-testing-and-evaluation/TEST-STRATEGY.md -->

---

<!-- BEGIN 12-testing-and-evaluation/RETRIEVAL-EVALUATION.md -->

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

<!-- END 12-testing-and-evaluation/RETRIEVAL-EVALUATION.md -->

---

<!-- BEGIN 12-testing-and-evaluation/CITATION-EVALUATION.md -->

# Citation extraction and graph evaluation

## Gold-set design

Minimum viable gold: 30 stratified papers. Target: 100 as proposed. Stratify across arXiv categories, years, paper lengths, reference styles, TeX/PDF characteristics, and parser quality. Include common and difficult documents; do not select only famous well-formatted papers.

## Annotation layers

1. bibliography entry boundaries/count;
2. fields: title, authors, year, venue, DOI/arXiv identifier;
3. in-text marker spans;
4. marker-to-bibliography linkage;
5. citation context sentence/paragraph;
6. target paper identity when present in corpus;
7. final citation edge correctness.

Annotation guidelines define normalization, partial fields, multiple works in one entry, repeated markers, author-year versus numeric styles, and ambiguous targets. Double-annotate at least a subset and adjudicate disagreements.

## Metrics

- reference detection precision/recall/F1 by exact/overlap boundary;
- field exact/normalized match and token-level F1;
- marker detection/linkage F1;
- identifier extraction precision/recall;
- resolution top-1 precision/recall/F1 and ambiguity/coverage;
- final active edge precision/recall/F1;
- context sentence/paragraph linkage accuracy;
- metrics stratified by parser profile/category/year/reference style/confidence tier.

## Acceptance interpretation

The proposal's 85%+ F1 target must be attached to a named task. The release target is ≥85% final edge or identifier-resolution F1 on the declared gold set, while reference detection/field results are separately reported. If achieved only for common formats or high-confidence tier, report coverage and strata rather than an unqualified number.

## Error taxonomy

`BIBLIOGRAPHY_MISSED`, `REFERENCE_SPLIT`, `REFERENCE_MERGED`, `TITLE_CORRUPT`, `AUTHOR_CORRUPT`, `YEAR_ERROR`, `IDENTIFIER_MISSED`, `IDENTIFIER_WRONG`, `MARKER_MISSED`, `MARKER_WRONG_REFERENCE`, `CONTEXT_BOUNDARY`, `TARGET_NOT_IN_CORPUS`, `RESOLUTION_FALSE_POSITIVE`, `RESOLUTION_FALSE_NEGATIVE`, `AMBIGUOUS`, `PARSER_NO_STRUCTURE`.

## Graph retrieval ablation

A graph contribution experiment uses only edges above the declared confidence threshold. Repeat the retrieval evaluation with all citation edges, exact-only edges, and graph-off to quantify quality/coverage trade-offs and sensitivity to extraction error.

<!-- END 12-testing-and-evaluation/CITATION-EVALUATION.md -->

---

<!-- BEGIN 12-testing-and-evaluation/SYNTHESIS-EVALUATION.md -->

# Synthesis evaluation

## Dimensions

1. **Schema validity:** parse and schema pass rate.
2. **Citation validity:** every referenced source/span exists.
3. **Claim support:** direct, indirect, conflicting, unsupported.
4. **Citation completeness:** proportion of material claims with adequate support.
5. **Source coverage:** useful retrieved sources represented or intentionally excluded.
6. **Answer relevance:** addresses the question without unsupported scope expansion.
7. **Faithfulness under conflict:** preserves disagreements/uncertainty.
8. **Abstention:** refuses or limits answer when evidence is insufficient.
9. **Latency/cost/usage:** provider time, retries, evidence/output tokens, subscription availability caveat.
10. **Robustness:** prompt injection, malformed evidence, duplicate/contradictory sources.

## Query set

At least 30 final audit queries across overview, comparison, lineage, focused evidence, insufficient evidence, and contradictory evidence. Use a mix of benchmark-derived and manually curated in-domain questions. Do not use provider-generated questions as the only evaluation source.

## Automatic checks

- JSON/schema pass;
- source/span referential integrity;
- claim citation presence;
- exact quote checks;
- named paper/entity/numeric consistency heuristics;
- local NLI support/contradiction diagnostic;
- unknown/fabricated bibliography detection;
- overlap and repetition;
- evidence coverage and truncation.

## Human expert audit

Two raters minimum, three preferred. All claims receive one rating; ≥20% receive overlapping ratings. Raters see the question, claim, cited spans, and limited context, but not system variant during blind comparison. Compute agreement suitable for nominal labels (Fleiss' kappa when three raters; Cohen's kappa for two on overlap) and report confidence interval where practical.

The proposed >0.75 agreement is a target, not a condition that invalidates results. Low agreement triggers guideline refinement and adjudication.

## Unsupported-claim definition

A material claim is unsupported when no cited evidence span entails or reasonably substantiates it, or when it asserts a stronger scope, causality, comparison, number, or certainty than the evidence. Hallucination/unsupported rate is unsupported material claims divided by all material claims, reported per synthesis and aggregate with bootstrap confidence interval.

Target <5%; release ceiling 10% for high-confidence published claims. Responses labeled partial/failed are reported separately and not excluded to improve metrics.

## Variants

- search evidence without graph versus graph-enabled evidence;
- provider raw output versus SciQuery verified output;
- direct evidence chunks versus abstract-only;
- prompt versions only on development set;
- optional provider/model comparison if access permits.

<!-- END 12-testing-and-evaluation/SYNTHESIS-EVALUATION.md -->

---

<!-- BEGIN 12-testing-and-evaluation/LOAD-RESOURCE-AND-SCALABILITY.md -->

# Load, resource, and scalability evaluation

## Corpus gates

Measure G0 fixture, G1 500–1,000, G2 up to 5,000, G3 up to 15,000 if achieved. G4 uses metadata/synthetic vectors to test 100,000-scale schema/index behavior and must be labeled synthetic or partial.

## Measurements by gate

- paper/version/ready/partial/quarantine counts;
- source and derived storage bytes;
- chunks/references/markers/citation/semantic edges;
- metadata harvest and PDF acquisition wall time constrained by source policy;
- GROBID papers/hour and failure distribution;
- embedding items/tokens per second and peak memory;
- HNSW build time/peak memory/index bytes;
- sparse/graph projection time/size;
- search quality and p50/p95/p99 by mode;
- load saturation, throughput, errors, queue time;
- backup/restore and projection rebuild duration.

## Concurrency profiles

- 1, 5, 10, 20 requests/s for search until saturation;
- 100 virtual-user stress ramp as the proposal requests, with no claim that 100 concurrent full LLM syntheses are supported;
- synthesis gateway concurrency 1 default and queue behavior under 5–20 queued jobs;
- ingestion/model workloads separately and co-located with search to quantify interference.

## Resource isolation experiment

Compare search latency with no background work, parsing, embedding, projection, and evaluation loads. Use worker concurrency/resource limits to preserve interactive search. Report contention and selected operational limits.

## Scalability claims

Extrapolation must show assumptions and confidence bounds. A successful 100K synthetic-vector query test demonstrates index/schema feasibility, not successful parsing/citation extraction of 100K papers. The final report uses exact language.

<!-- END 12-testing-and-evaluation/LOAD-RESOURCE-AND-SCALABILITY.md -->

---

<!-- BEGIN 13-infrastructure-and-devops/ENVIRONMENTS-AND-PROFILES.md -->

# Environments and profiles

## `test`

Deterministic adapters, temporary database where required, no internet, no Pi auth, no source PDFs, fixed clock/seeds. CI default.

## `dev-core`

PostgreSQL/pgvector, Redis, object store, GROBID, API/workers. PostgreSQL FTS and canonical citation tables. Optional small/local models. Data is disposable/private.

## `dev-full`

Adds OpenSearch and Neo4j. Used for integration, projection, and evaluation development.

## `capstone`

Pinned full profile, declared model/parser/image revisions, backups, GPU limits, agent gateway on trusted host, final snapshots/experiments. Configuration is frozen per evaluation run.

## `production-evolution`

Reference only. Personal subscription provider is forbidden. Requires managed identity, secret store, TLS, tenant authorization, hardened containers, network policies, managed backups, and formal source-content governance.

## Promotion

Code/config/model/prompt changes promote from test → dev-core → dev-full → capstone after gates. Corpus data is not blindly promoted; snapshots are materialized and hashed in the target environment.

<!-- END 13-infrastructure-and-devops/ENVIRONMENTS-AND-PROFILES.md -->

---

<!-- BEGIN 13-infrastructure-and-devops/CONTAINER-AND-COMPOSE-SPEC.md -->

# Container and Docker Compose specification

## Images

- Python application image: multi-stage, non-root, minimal runtime, locked dependencies, healthcheck.
- Agent gateway image: Node 22+ minimal, non-root. Live Pi auth integration may run on host to avoid unsafe credential mounts.
- No custom database images unless extension installation requires it; pin image digests for final runs.
- GROBID image/revision is pinned and reported.

## Compose files

- `compose.core.yaml`: API, default/CPU/model workers, PostgreSQL/pgvector, Redis, object storage, GROBID.
- `compose.full.yaml`: extends core with OpenSearch and Neo4j, full-profile environment.
- Agent gateway is opt-in via profile or host instructions.
- Only API/UI port is published by default; infrastructure ports bind to loopback only when debugging.

## Volumes

Separate named volumes for PostgreSQL, object storage, Redis (optional durability), OpenSearch, Neo4j. Pi auth is not a general Compose volume. Backups write to a separate host path with access controls.

## Health and dependencies

Compose healthchecks indicate process/dependency readiness, but application startup still handles unavailable optional services. Avoid `depends_on` as a substitute for retry/readiness logic.

## Resource limits

Provide safe starting CPU/memory limits and document that Docker Compose enforcement varies by mode/platform. Model/GROBID/OpenSearch/Neo4j concurrency and internal limits are also configured; container memory alone is insufficient.

<!-- END 13-infrastructure-and-devops/CONTAINER-AND-COMPOSE-SPEC.md -->

---

<!-- BEGIN 14-delivery-plan-and-backlog/IMPLEMENTATION-PLAN.md -->

# High-spec implementation plan

The plan is phase/gate based because the user requested that the proposal timeline be ignored. A phase can overlap another only when its entry criteria are satisfied. Every phase ends with demonstrable evidence; code completion alone is insufficient.

## Phase 0 — decision and repository baseline

**Objective:** establish authority, reproducibility, and a safe development loop.  
**Entry:** specifications accepted.  
**Work:** repository layout; Python/Node toolchains; locked dependencies; configuration model; coding/architecture rules; CI; deterministic adapters; fixture policy; issue/backlog import; ADR process; source/license inventory.  
**Exit evidence:** clean CI; API/worker/gateway skeletons compile; secret scan clean; architecture import test; release manifest template; all mandatory requirements assigned.

## Phase 1 — canonical platform vertical slice

**Objective:** persist one synthetic paper and return it through the API.  
**Work:** PostgreSQL/pgvector schema and migrations; repository/UoW; job/outbox primitives; object-store port; health/readiness; correlation/error model; deterministic paper fixture; minimal UI shell.  
**Exit:** one command starts core profile; migration up/down/restore tested; synthetic paper/search endpoint works; restart/idempotency tests pass.

## Phase 2 — arXiv metadata and corpus controls

**Objective:** materialize a small reproducible arXiv metadata set without violating source constraints.  
**Work:** arXiv ID parser; OAI/API adapter; global limiter; raw response storage; canonical mapping; selection policy; checkpoint/retry; paper/version/author/category upserts; dry-run estimate; snapshot draft/membership.  
**Exit:** G0/G1 metadata job can stop/restart without duplicates or skipped cursor; throttle test proves one connection and ≥3-second spacing; manifest reproduces counts.

## Phase 3 — private PDF and scholarly parsing

**Objective:** turn selected versions into auditable structured documents.  
**Work:** license decision fields; safe download; object storage; PDF validation; GROBID integration; TEI validation/normalization; PyMuPDF cross-check/fallback; parser run/quality; sections/references/markers; retry/quarantine UI/API.  
**Exit:** stratified fixture PDFs produce structured artifacts; malformed/oversized/encrypted inputs fail safely; parser lineage is reproducible; failures visible.

## Phase 4 — chunking and representation

**Objective:** create reproducible searchable representations.  
**Work:** tokenizer/model registry; section-aware chunks; paper title+abstract representation; deterministic and CPU/GPU embedding adapters; batch/OOM behavior; vector persistence; HNSW build/activation; PostgreSQL FTS document.  
**Exit:** G1 papers reach `READY`; exact-scan vs HNSW validation report; model/preprocessing/index manifest; resource profile.

## Phase 5 — search and reranking

**Objective:** implement non-generative, explainable search.  
**Work:** query/filter contracts; dense/sparse adapters; RRF; paper aggregation/dedup; reranker; fast/balanced/deep modes; deadlines/degradation; result explanations; search-run persistence; minimal search UI.  
**Exit:** end-to-end search contract tests; stage timing; sparse/dense/hybrid smoke metrics; fast-mode baseline measured, even if target not yet achieved.

## Phase 6 — citation resolution and graph retrieval

**Objective:** create trustworthy explicit relationships and test bounded graph value early.  
**Work:** exact/heuristic resolver; confidence calibration scaffolding; citation contexts; canonical edges; PostgreSQL traversal; semantic-edge offline build; Neo4j projection/reconciliation; graph API/UI inspection; graph expansion/blend/ablation.  
**Exit:** known citation fixtures resolve correctly; ambiguous references remain unresolved; graph budgets tested; early graph-on/off evaluation determines whether to continue/tune or emphasize citation context as the contribution.

## Phase 7 — attributed synthesis through Pi/ACP

**Objective:** produce structured, source-grounded synthesis without putting agent capability in the search path.  
**Work:** evidence package; provider port/fake; Node gateway; ACP lifecycle/golden tests; local Pi login runbook; permission denial; prompt/schema; response parsing; claim/citation validation; local verifier; async jobs; synthesis UI.  
**Exit:** fake provider passes CI; live local provider passes private smoke; injection fixture causes no tool access; unknown citations rejected; verified/partial/failed states demonstrable.

## Phase 8 — evaluation framework and corpus gate

**Objective:** execute the proposal's empirical study reproducibly.  
**Work:** BEIR adapters; TF-IDF/BM25/generic/scientific dense baselines; in-domain citation-context dataset and leakage audit; metric/statistical engine; citation gold workflow; synthesis audit; experiment matrix; report exporter; seal highest viable corpus snapshot.  
**Exit:** primary retrieval matrix complete; graph/rerank ablations complete; citation and synthesis evaluations reported with uncertainty; achieved corpus and exclusions documented.

## Phase 9 — performance, operations, and hardening

**Objective:** verify the one-second search interpretation and operational safety.  
**Work:** load generator; warm/cold profiles; stage optimization; contention/resource tests; dashboards/alerts; backup/restore; projection rebuild; stuck-job/source/model/agent runbooks; security tests; dependency/container scans; accessibility.  
**Exit:** search SLO report; 100-VU stress saturation report; restore/rebuild exercise; no unwaived release-blocking security/license issue.

## Phase 10 — release and capstone evidence

**Objective:** produce a defensible final artifact and demonstration.  
**Work:** requirement closure; final manifests/checksums; negative-result reporting; feature-gap analysis; demo fixture/fallback; operator guide; final report tables/figures; source/content shareability audit; tagged release.  
**Exit:** all mandatory release gates pass or have an explicit accepted deviation; every research hypothesis marked supported/not supported/inconclusive; final archive is reproducible and contains no restricted corpus/credentials.

## Critical path

Canonical schema/job/outbox → arXiv metadata identity → PDF parse/structure → chunk/model registry/vector → search → resolved citation edges → graph ablation → evidence package/provider/verification → final snapshot/evaluation → performance/recovery/release.

## Parallelizable work

- UI can follow stable API mocks after Phase 1.
- Security tests and runbooks begin with each component, not at the end.
- Evaluation metric code and BEIR adapters can start during search implementation.
- Node ACP gateway can be developed against golden/fake transport before live synthesis.
- OpenSearch/Neo4j projections can follow canonical fallback implementations.

## Pivot points

- If 5,000 papers are not feasible, seal the largest quality-controlled snapshot and report source/compute bottlenecks.
- If graph gain is marginal, preserve graph as an evaluated negative result and prioritize citation-context retrieval/attribution quality.
- If Pi/ACP is unstable, retain fake-provider tests, present search/graph as core, and document live-provider limitation; do not weaken citation verification.
- If sub-second search is missed, publish stage evidence and optimize within quality constraints rather than excluding slow queries.

<!-- END 14-delivery-plan-and-backlog/IMPLEMENTATION-PLAN.md -->

---

<!-- BEGIN 14-delivery-plan-and-backlog/PHASE-GATES.md -->

# Phase gates and evidence checklist

| Gate | Required evidence | Blocks |
|---|---|---|
| GATE-0 Foundation | clean CI, locks, fake adapters, spec/backlog/ADR authority | all implementation |
| GATE-1 Canonical slice | migration, health, synthetic paper/search, restart/idempotency | source ingestion |
| GATE-2 Source integrity | throttle proof, checkpoint/restart, reproducible metadata manifest | large acquisition |
| GATE-3 Parse integrity | parser lineage, quality report, safe failure fixtures | embeddings/graph finalization |
| GATE-4 Representation | model registry, chunks/vectors, HNSW validation, G1 ready count | full search |
| GATE-5 Search | contract/explanation/degradation tests, baseline latency/quality | graph/synthesis evidence |
| GATE-6 Graph | edge precision sample, bounded traversal, early ablation | graph-weight tuning/final study |
| GATE-7 Synthesis | fake/live smoke, permission denial, schema/citation/claim verification | synthesis audit |
| GATE-8 Evaluation | frozen datasets/snapshot/configs, primary matrix and statistics | final claims |
| GATE-9 Hardening | load/SLO, restore/rebuild, security/license/a11y | release |
| GATE-10 Release | traceability closure, reproducibility package, shareability audit | capstone delivery |

A gate has `PASS`, `PASS_WITH_ACCEPTED_DEVIATION`, or `FAIL`. Accepted deviations state impact, mitigation, report wording, owner, and revisit condition.

<!-- END 14-delivery-plan-and-backlog/PHASE-GATES.md -->

---

<!-- BEGIN 15-risks-and-adrs/RISK-REGISTER.md -->

# Risk register

| ID | Risk | Probability | Impact | Mitigation | Contingency | Trigger |
|---|---|---|---|---|---|---|
| R-001 | Citation extraction/resolution below useful precision | High | High | Build stratified gold set; separate parser/resolver layers; exact-first; confidence tiers; high-confidence traversal only | Restrict graph to verified/high edges; emphasize citation context and report coverage | Citation edge precision <0.90 in high tier or final F1 <0.80 |
| R-002 | Achievable corpus smaller than proposal target | High | Medium | Progressive gates; metadata-first; estimate storage/time; prioritize quality-controlled topic snapshot | Seal largest viable snapshot; use synthetic metadata/vector scale test and report limitation | Projected G2 completion exceeds resource/source constraints |
| R-003 | arXiv rate limits or outage slow ingestion | High | Medium | Global one-connection >=3s limiter; OAI checkpoints; cache; backoff; no deadline promise | Use pre-collected compliant metadata/PDF set; pause source and continue downstream | Repeated 429/5xx or source breaker open >24h |
| R-004 | PDF heterogeneity causes parser failures | High | High | GROBID + PyMuPDF validation/fallback; quality flags; stratified fixtures; quarantine | Allow partial abstract/title readiness; exclude from graph/full-text evaluation and report | Parse failure/partial >15% at G1 |
| R-005 | HNSW index exceeds RAM/build budget | Medium | High | Profile G1/G2/G3; separate paper/chunk indexes; tune dimensions/m/ef; build after bulk load | Reduce chunk scope/dimension/corpus; use paper-only index; report bottleneck | Peak build memory >80% host or swap/failed build |
| R-006 | Sub-second search not achieved | Medium | High | Stage budgets; parallel retrieval; bounded rerank/graph; warm model; candidate tuning with quality gates | Publish measured latency and degraded fast mode; retain balanced quality mode | Fast p95 >1s after profiling and obvious fixes |
| R-007 | Graph traversal yields marginal or negative gain | Medium | Medium | Early ablation; conservative blend; textual threshold; degree normalization | Treat as valid negative result; focus contribution on citation contexts/attribution | No positive delta or consistent displacement on dev set |
| R-008 | Pi/ACP adapter breaks or is incompatible | High | High | Isolated gateway; lock compatibility; golden tests; fake provider; live smoke before demo | Disable live synthesis; use alternate provider or show verified fake flow and document limitation | Initialize/session/prompt contract fails |
| R-009 | ChatGPT/Codex subscription quota/auth unavailable | Medium | High | Interactive preflight; queue/concurrency=1; provider health; no dependency for search | Reauthenticate/wait; use fake or separately configured API/local provider | Provider auth/usage health false near evaluation/demo |
| R-010 | Provider produces unsupported claims > threshold | Medium | High | Strict schema; evidence package; referential and claim verification; partial/fail closed | Shorter answer/evidence policy as new config; publish search-only results | Unsupported material claims >10% on audit |
| R-011 | Prompt injection triggers tool behavior | Medium | Critical | No tools/MCP/delegation; empty cwd; deny permissions; secret isolation; tests | Terminate provider sessions; disable live gateway pending investigation | Any tool approval/execution or secret disclosure |
| R-012 | Personal credentials leak | Low | Critical | Local auth only; separate process/user/volume; redaction/scans; no archive mounts | Revoke/logout/rotate; incident review and scrub artifacts | Scanner finding or sensitive log/file exposure |
| R-013 | arXiv PDF redistribution violation | Medium | High | Private processing bucket; no PDF API; license fields; source links; shareability audit | Delete/restrict PDFs and exports; metadata-only public package | Any route/export serves nonpermitted PDF |
| R-014 | Projection divergence misleads search | Medium | High | Canonical PostgreSQL; revisions/watermarks; outbox/inbox; reconciliation; immutable rebuild | Disable stale projection and fall back to canonical | Mismatch count/hash or lag above threshold |
| R-015 | Evaluation leakage inflates retrieval results | Medium | High | Mask title/author/ID; split by citing paper; audit sample; freeze final set | Discard/rebuild affected dataset and rerun | Leakage audit failure or suspicious near-exact queries |
| R-016 | Citation-derived relevance is noisy/incomplete | High | Medium | Treat as implicit signal; use SciFact; manual audit; report limitations; multiple metrics | Weight benchmark/manual evidence more heavily | Low audit relevance or unstable conclusions |
| R-017 | Human raters unavailable or agreement low | Medium | Medium | Minimize to two raters with overlap; clear guidelines; automatic checks; institutional guidance | Report single/expert audit limitations; avoid strong subjective claims | Cannot staff two raters or kappa target missed |
| R-018 | Background ingestion/model work degrades search | High | Medium | Separate queues/workers; resource limits; contention experiment; priority search path | Pause/throttle background work during interactive/evaluation runs | Search p95 doubles under normal background load |
| R-019 | Disk exhaustion from PDFs/derived artifacts | Medium | High | Estimates, quotas, 20% headroom, alerts, retention, pause-on-pressure | Pause ingestion; remove rebuildable/expired artifacts after dry-run | Disk >80/90% thresholds |
| R-020 | Dependency/model supply-chain issue | Medium | High | Locks/digests/SBOM/scans; safe serialization; no trust-remote-code by default | Pin/rollback/replace; isolate waived dependency | Critical exploitable issue or integrity mismatch |
| R-021 | Single developer scope overload | High | High | Phase gates; core profile/fallbacks; mandatory vs conditional; early pivots | Defer OpenSearch/Neo4j/live synthesis polish while preserving evaluation evidence | Critical path backlog stalls across multiple gates |
| R-022 | Proposal factual/metric targets prove unrealistic | High | Medium | Classify hypotheses; predeclare definitions; confidence intervals; negative result acceptance | Report honestly and revise future work, not data | Observed results materially below targets |

Risks are reviewed at every phase gate and before final evaluation. Probability/impact changes and triggered contingencies are preserved in history.

<!-- END 15-risks-and-adrs/RISK-REGISTER.md -->

---

<!-- BEGIN 16-traceability/PROPOSAL-ANALYSIS.md -->

# Proposal analysis and implementation interpretation

## Page-range summary

| Pages | Proposal content | Implementation treatment |
|---|---|---|
| 4–5 | abstract, architecture, objectives, ambitious outcomes | translated to product hypothesis, separate search/synthesis SLO, measurable gates |
| 6–10 | background, research question/objectives, scope/limitations | domain/scope requirements; explicit English/CS boundary; no advanced graph reasoning |
| 12–27 | literature review table | used as rationale, not as implementation authority; current official docs supplement technology details |
| 28–30 | semantic search, citation graph, synthesis/multi-hop findings | retrieval/graph/synthesis designs and ablations |
| 31–37 | relevancy discussion and diagrams | captured as modular RAG, reranking, graph paths, HNSW; no direct reuse of embedded figures |
| 38–43 | methodology, comparison matrix, embeddings/index/rerank/PDF/graph/source | detailed pipeline and contracts |
| 43–46 | retrieval/citation/usability evaluation and expected deliverables | evaluation framework, metrics, gold/audit/load design, release gates |
| 47–48 | original timeline/work plan diagrams | deliberately not used as schedule; converted to phase gates per user instruction |
| 49–51 | risk register | expanded and operationalized with triggers/contingencies/runbooks |
| 52–54 | references | retained in source PDF; current official sources added separately |

## Material corrections/clarifications

- The proposal alternates between three and four objectives. The implementation uses four workstreams and maps all stated deliverables.
- “LLMs” are not used for embedding generation by definition; local domain-specific embedding models are represented separately from the generative provider.
- HNSW can support fast retrieval, but sub-millisecond or sub-second behavior cannot be assumed from literature alone; it must be measured on the actual filters/index/hardware.
- Citation-context-to-abstract cosine similarity is a diagnostic, not a direct quality ground truth.
- A citation-derived positive does not imply all non-cited papers are irrelevant; qrels and interpretation remain cautious.
- Human expert annotation is system evaluation and should follow institutional guidance; the archive avoids assuming that “not a participant study” automatically removes all governance obligations.
- The proposal's platform comparison claims are treated as hypotheses/background; current competitor capabilities would need a separately dated verification study.

## Coverage conclusion

Every implementable method, expected deliverable, limitation, evaluation item, and risk in the proposal has a mapped specification. The original timeline is the only substantial section intentionally not carried forward as a schedule, by user instruction; its work packages are preserved in phase-gate form.

<!-- END 16-traceability/PROPOSAL-ANALYSIS.md -->
