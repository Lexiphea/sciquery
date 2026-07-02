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
