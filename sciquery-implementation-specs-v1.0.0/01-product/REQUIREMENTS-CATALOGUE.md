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
