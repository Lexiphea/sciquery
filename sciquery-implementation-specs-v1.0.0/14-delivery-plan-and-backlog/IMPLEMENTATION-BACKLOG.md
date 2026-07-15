# Implementation backlog

| ID | Epic | Priority | Title | Dependencies | Test/evidence |
|---|---|---|---|---|---|
| EP00-01 | Foundation | P0 | Initialize monorepo and module boundaries | — | AT-00-001 |
| EP00-02 | Foundation | P0 | Configure Python 3.12 project and lock workflow | EP00-01 | AT-00-002 |
| EP00-03 | Foundation | P0 | Configure Node 22 agent-gateway project and lock workflow | EP00-02 | AT-00-003 |
| EP00-04 | Foundation | P0 | Add formatting lint typing and architecture checks | EP00-03 | AT-00-004 |
| EP00-05 | Foundation | P0 | Add deterministic clock UUID and fake adapters | EP00-04 | AT-00-005 |
| EP00-06 | Foundation | P0 | Create configuration model and startup validation | EP00-05 | AT-00-006 |
| EP00-07 | Foundation | P0 | Create CI pull-request workflow | EP00-06 | AT-00-007 |
| EP00-08 | Foundation | P0 | Add secret and large-file scanning | EP00-07 | AT-00-008 |
| EP00-09 | Foundation | P0 | Create ADR and change-control templates | EP00-08 | AT-00-009 |
| EP00-10 | Foundation | P0 | Create release manifest and checksum scripts | EP00-09 | AT-00-010 |
| EP01-01 | Canonical platform | P0 | Provision core Compose PostgreSQL pgvector Redis object store GROBID | EP00-10 | AT-01-001 |
| EP01-02 | Canonical platform | P0 | Implement base migration and extension preflight | EP01-01 | AT-01-002 |
| EP01-03 | Canonical platform | P0 | Implement database unit-of-work and repositories | EP01-02 | AT-01-003 |
| EP01-04 | Canonical platform | P0 | Implement job aggregate attempt lease and retry | EP01-03 | AT-01-004 |
| EP01-05 | Canonical platform | P0 | Implement transactional outbox and inbox deduplication | EP01-04 | AT-01-005 |
| EP01-06 | Canonical platform | P0 | Implement artifact store port and integrity metadata | EP01-05 | AT-01-006 |
| EP01-07 | Canonical platform | P0 | Implement liveness readiness and capabilities endpoints | EP01-06 | AT-01-007 |
| EP01-08 | Canonical platform | P0 | Implement correlation IDs structured errors and redaction | EP01-07 | AT-01-008 |
| EP01-09 | Canonical platform | P0 | Implement audit event service | EP01-08 | AT-01-009 |
| EP01-10 | Canonical platform | P0 | Implement backup and restore smoke automation | EP01-09 | AT-01-010 |
| EP02-01 | arXiv metadata and corpus | P0 | Implement modern and legacy arXiv ID parser | EP01-10 | AT-02-001 |
| EP02-02 | arXiv metadata and corpus | P0 | Implement source DTOs and canonical mapping | EP02-01 | AT-02-002 |
| EP02-03 | arXiv metadata and corpus | P0 | Implement process-wide arXiv throttle | EP02-02 | AT-02-003 |
| EP02-04 | arXiv metadata and corpus | P0 | Implement OAI-PMH harvester with checkpoints | EP02-03 | AT-02-004 |
| EP02-05 | arXiv metadata and corpus | P0 | Implement Atom API targeted discovery | EP02-04 | AT-02-005 |
| EP02-06 | arXiv metadata and corpus | P0 | Persist raw source responses and hashes | EP02-05 | AT-02-006 |
| EP02-07 | arXiv metadata and corpus | P0 | Upsert paper versions authors categories identifiers | EP02-06 | AT-02-007 |
| EP02-08 | arXiv metadata and corpus | P0 | Implement corpus selection policy validation and hashing | EP02-07 | AT-02-008 |
| EP02-09 | arXiv metadata and corpus | P0 | Implement dry-run estimates and ingestion job tree | EP02-08 | AT-02-009 |
| EP02-10 | arXiv metadata and corpus | P0 | Implement draft snapshot materialization and membership counts | EP02-09 | AT-02-010 |
| EP02-11 | arXiv metadata and corpus | P0 | Implement withdrawal replacement and metadata-only handling | EP02-10 | AT-02-011 |
| EP02-12 | arXiv metadata and corpus | P0 | Test stop resume duplicate and cursor correctness | EP02-11 | AT-02-012 |
| EP03-01 | PDF and parsing | P0 | Implement private PDF acquisition policy and host validation | EP02-12 | AT-03-001 |
| EP03-02 | PDF and parsing | P0 | Implement streaming PDF hash size MIME signature checks | EP03-01 | AT-03-002 |
| EP03-03 | PDF and parsing | P0 | Implement object storage promotion and reconciliation | EP03-02 | AT-03-003 |
| EP03-04 | PDF and parsing | P0 | Integrate GROBID full-text endpoint | EP03-03 | AT-03-004 |
| EP03-05 | PDF and parsing | P0 | Validate TEI and normalize scholarly structure | EP03-04 | AT-03-005 |
| EP03-06 | PDF and parsing | P0 | Integrate PyMuPDF page validation and fallback | EP03-05 | AT-03-006 |
| EP03-07 | PDF and parsing | P0 | Persist parser runs artifacts warnings and quality report | EP03-06 | AT-03-007 |
| EP03-08 | PDF and parsing | P0 | Extract sections paragraphs and offsets | EP03-07 | AT-03-008 |
| EP03-09 | PDF and parsing | P0 | Extract bibliography entries and identifiers | EP03-08 | AT-03-009 |
| EP03-10 | PDF and parsing | P0 | Extract in-text markers and reference linkage | EP03-09 | AT-03-010 |
| EP03-11 | PDF and parsing | P0 | Implement parser retry fallback and quarantine | EP03-10 | AT-03-011 |
| EP03-12 | PDF and parsing | P0 | Build parser fixture and failure corpus | EP03-11 | AT-03-012 |
| EP04-01 | Chunks and models | P0 | Implement tokenizer and model registry | EP03-12 | AT-04-001 |
| EP04-02 | Chunks and models | P0 | Implement paper title abstract representation | EP04-01 | AT-04-002 |
| EP04-03 | Chunks and models | P0 | Implement section-aware evidence chunker | EP04-02 | AT-04-003 |
| EP04-04 | Chunks and models | P0 | Implement citation-context chunker | EP04-03 | AT-04-004 |
| EP04-05 | Chunks and models | P0 | Implement deterministic hash embedding adapter | EP04-04 | AT-04-005 |
| EP04-06 | Chunks and models | P0 | Implement local sentence-transformer embedding adapter | EP04-05 | AT-04-006 |
| EP04-07 | Chunks and models | P0 | Implement length-aware batching and OOM reduction | EP04-06 | AT-04-007 |
| EP04-08 | Chunks and models | P0 | Persist and validate vectors | EP04-07 | AT-04-008 |
| EP04-09 | Chunks and models | P0 | Build and activate HNSW index | EP04-08 | AT-04-009 |
| EP04-10 | Chunks and models | P0 | Build PostgreSQL weighted full-text document | EP04-09 | AT-04-010 |
| EP04-11 | Chunks and models | P0 | Implement representation reconciliation | EP04-10 | AT-04-011 |
| EP04-12 | Chunks and models | P0 | Profile G1 storage embedding and index resources | EP04-11 | AT-04-012 |
| EP05-01 | Search | P0 | Implement search request validation filters and snapshot resolution | EP04-12 | AT-05-001 |
| EP05-02 | Search | P0 | Implement dense pgvector candidate adapter | EP05-01 | AT-05-002 |
| EP05-03 | Search | P0 | Implement PostgreSQL FTS candidate adapter | EP05-02 | AT-05-003 |
| EP05-04 | Search | P0 | Implement optional OpenSearch BM25 projection and adapter | EP05-03 | AT-05-004 |
| EP05-05 | Search | P0 | Implement paper aggregation and chunk-count bias control | EP05-04 | AT-05-005 |
| EP05-06 | Search | P0 | Implement reciprocal rank fusion | EP05-05 | AT-05-006 |
| EP05-07 | Search | P0 | Implement deterministic deduplication and tie breaking | EP05-06 | AT-05-007 |
| EP05-08 | Search | P0 | Implement local cross-encoder reranker adapter | EP05-07 | AT-05-008 |
| EP05-09 | Search | P0 | Implement fast balanced deep mode policies | EP05-08 | AT-05-009 |
| EP05-10 | Search | P0 | Implement deadline cancellation and degradation | EP05-09 | AT-05-010 |
| EP05-11 | Search | P0 | Implement bounded graph hook interface | EP05-10 | AT-05-011 |
| EP05-12 | Search | P0 | Persist search runs results timings and diagnostics | EP05-11 | AT-05-012 |
| EP05-13 | Search | P0 | Implement result score and path explanations | EP05-12 | AT-05-013 |
| EP05-14 | Search | P0 | Implement paper detail and search-run endpoints | EP05-13 | AT-05-014 |
| EP05-15 | Search | P0 | Implement minimal search and result UI | EP05-14 | AT-05-015 |
| EP05-16 | Search | P0 | Create retrieval smoke and contract suite | EP05-15 | AT-05-016 |
| EP06-01 | Citation graph | P1 | Implement reference exact arXiv and DOI extraction | EP05-16 | AT-06-001 |
| EP06-02 | Citation graph | P1 | Implement normalized title author year candidate features | EP06-01 | AT-06-002 |
| EP06-03 | Citation graph | P1 | Implement conservative resolver decisions and confidence tiers | EP06-02 | AT-06-003 |
| EP06-04 | Citation graph | P1 | Persist resolution history and active citation edges | EP06-03 | AT-06-004 |
| EP06-05 | Citation graph | P1 | Persist sentence and paragraph citation contexts | EP06-04 | AT-06-005 |
| EP06-06 | Citation graph | P1 | Implement canonical one-hop PostgreSQL graph queries | EP06-05 | AT-06-006 |
| EP06-07 | Citation graph | P1 | Implement bounded recursive two-hop fallback | EP06-06 | AT-06-007 |
| EP06-08 | Citation graph | P1 | Implement semantic-edge offline build and activation | EP06-07 | AT-06-008 |
| EP06-09 | Citation graph | P1 | Implement Neo4j projection consumer | EP06-08 | AT-06-009 |
| EP06-10 | Citation graph | P1 | Implement graph projection reconciliation | EP06-09 | AT-06-010 |
| EP06-11 | Citation graph | P1 | Implement graph neighborhood API and minimal inspection UI | EP06-10 | AT-06-011 |
| EP06-12 | Citation graph | P1 | Implement citation-aware graph candidate features | EP06-11 | AT-06-012 |
| EP06-13 | Citation graph | P1 | Implement graph blend with capped boost | EP06-12 | AT-06-013 |
| EP06-14 | Citation graph | P1 | Create citation fixtures and early graph ablation | EP06-13 | AT-06-014 |
| EP07-01 | Synthesis | P1 | Implement evidence package domain model and immutable storage | EP06-14 | AT-07-001 |
| EP07-02 | Synthesis | P1 | Implement source and span budget selection | EP07-01 | AT-07-002 |
| EP07-03 | Synthesis | P1 | Define provider port and deterministic fake provider | EP07-02 | AT-07-003 |
| EP07-04 | Synthesis | P1 | Implement agent-gateway HTTP authentication and limits | EP07-03 | AT-07-004 |
| EP07-05 | Synthesis | P1 | Implement ACP stdio transport initialize and session lifecycle | EP07-04 | AT-07-005 |
| EP07-06 | Synthesis | P1 | Implement ACP update parsing cancellation and child cleanup | EP07-05 | AT-07-006 |
| EP07-07 | Synthesis | P1 | Implement permission denial and empty sandbox policy | EP07-06 | AT-07-007 |
| EP07-08 | Synthesis | P1 | Create Pi interactive setup and compatibility script | EP07-07 | AT-07-008 |
| EP07-09 | Synthesis | P1 | Implement Python Pi ACP provider adapter | EP07-08 | AT-07-009 |
| EP07-10 | Synthesis | P1 | Implement versioned synthesis prompt renderer | EP07-09 | AT-07-010 |
| EP07-11 | Synthesis | P1 | Implement synthesis output JSON schema validation | EP07-10 | AT-07-011 |
| EP07-12 | Synthesis | P1 | Implement source and span referential validation | EP07-11 | AT-07-012 |
| EP07-13 | Synthesis | P1 | Implement claim normalization and citation mapping | EP07-12 | AT-07-013 |
| EP07-14 | Synthesis | P1 | Implement local support verifier and policy | EP07-13 | AT-07-014 |
| EP07-15 | Synthesis | P1 | Implement asynchronous synthesis jobs and cancellation | EP07-14 | AT-07-015 |
| EP07-16 | Synthesis | P1 | Implement synthesis status and result API | EP07-15 | AT-07-016 |
| EP07-17 | Synthesis | P1 | Implement minimal synthesis UI | EP07-16 | AT-07-017 |
| EP07-18 | Synthesis | P1 | Create prompt injection and provider failure tests | EP07-17 | AT-07-018 |
| EP08-01 | Evaluation | P1 | Implement evaluation dataset registry and run manifests | EP07-18 | AT-08-001 |
| EP08-02 | Evaluation | P1 | Implement metric library for P Recall nDCG MRR MAP | EP08-01 | AT-08-002 |
| EP08-03 | Evaluation | P1 | Implement paired bootstrap and randomization statistics | EP08-02 | AT-08-003 |
| EP08-04 | Evaluation | P1 | Implement TF-IDF baseline | EP08-03 | AT-08-004 |
| EP08-05 | Evaluation | P1 | Integrate SciFact dataset adapter | EP08-04 | AT-08-005 |
| EP08-06 | Evaluation | P1 | Integrate TREC-COVID diagnostic adapter | EP08-05 | AT-08-006 |
| EP08-07 | Evaluation | P1 | Build arXiv citation-context dataset generator | EP08-06 | AT-08-007 |
| EP08-08 | Evaluation | P1 | Implement leakage masking filters and audit report | EP08-07 | AT-08-008 |
| EP08-09 | Evaluation | P1 | Build hard-negative generation and split logic | EP08-08 | AT-08-009 |
| EP08-10 | Evaluation | P1 | Implement retrieval experiment matrix runner | EP08-09 | AT-08-010 |
| EP08-11 | Evaluation | P1 | Implement graph rerank and representation ablations | EP08-10 | AT-08-011 |
| EP08-12 | Evaluation | P1 | Implement citation gold annotation import and scoring | EP08-11 | AT-08-012 |
| EP08-13 | Evaluation | P1 | Implement synthesis audit export and scoring | EP08-12 | AT-08-013 |
| EP08-14 | Evaluation | P1 | Implement HTML Markdown JSON CSV report exporter | EP08-13 | AT-08-014 |
| EP08-15 | Evaluation | P1 | Implement final-run immutability checks | EP08-14 | AT-08-015 |
| EP08-16 | Evaluation | P1 | Seal highest viable corpus snapshot and run final matrix | EP08-15 | AT-08-016 |
| EP09-01 | Operations and hardening | P2 | Instrument OpenTelemetry traces and structured metrics | EP08-16 | AT-09-001 |
| EP09-02 | Operations and hardening | P2 | Create search ingestion graph synthesis dashboards | EP09-01 | AT-09-002 |
| EP09-03 | Operations and hardening | P2 | Configure alerts and breaker metrics | EP09-02 | AT-09-003 |
| EP09-04 | Operations and hardening | P2 | Implement queue dead-letter replay and reconciliation commands | EP09-03 | AT-09-004 |
| EP09-05 | Operations and hardening | P2 | Implement source outage and stuck-job runbooks | EP09-04 | AT-09-005 |
| EP09-06 | Operations and hardening | P2 | Implement projection rebuild command and runbook | EP09-05 | AT-09-006 |
| EP09-07 | Operations and hardening | P2 | Implement database backup restore exercise | EP09-06 | AT-09-007 |
| EP09-08 | Operations and hardening | P2 | Implement model OOM and latency diagnostics | EP09-07 | AT-09-008 |
| EP09-09 | Operations and hardening | P2 | Implement load generator and warm cold profiles | EP09-08 | AT-09-009 |
| EP09-10 | Operations and hardening | P2 | Run sustained burst and 100-VU stress tests | EP09-09 | AT-09-010 |
| EP09-11 | Operations and hardening | P2 | Tune search latency under quality constraints | EP09-10 | AT-09-011 |
| EP09-12 | Operations and hardening | P2 | Implement security tests and dependency scans | EP09-11 | AT-09-012 |
| EP09-13 | Operations and hardening | P2 | Implement UI accessibility audit | EP09-12 | AT-09-013 |
| EP09-14 | Operations and hardening | P2 | Run arXiv licensing and export shareability audit | EP09-13 | AT-09-014 |
| EP09-15 | Operations and hardening | P2 | Create release deployment rollback scripts | EP09-14 | AT-09-015 |
| EP09-16 | Operations and hardening | P2 | Complete traceability and capstone evidence package | EP09-15 | AT-09-016 |

Total work items: **136**. Full acceptance criteria and deliverables are in the CSV.
