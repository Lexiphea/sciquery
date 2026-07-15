# SciQuery implementation specifications

**Specification version:** 1.0.0  
**Generated:** 2026-07-14  
**Primary source:** `source/Capstone Project.pdf`  
**Primary source SHA-256:** `c471acb4307e6d670a6af7443b183563b0432a42ebb639876f8d51ccb5e2366c`

This archive turns the capstone proposal **SciQuery: AI-Powered Synthesis Engine for Academic Research** into an implementation-ready package. It contains product requirements, domain definitions, architecture, schemas, algorithms, API contracts, security controls, evaluation protocols, operations material, a prioritized backlog, traceability, architectural decision records, and a runnable reference skeleton.

The implementation baseline is a **capstone-feasible modular monolith** with separate API and worker processes. PostgreSQL is the system of record. pgvector/HNSW handles dense retrieval; PostgreSQL full-text search is the core-profile sparse retriever, with OpenSearch available in the full evaluation profile; citation and semantic edges are canonical in PostgreSQL and projected to Neo4j when graph traversal is enabled. Redis/Dramatiq runs background work, S3-compatible object storage holds private processing artifacts, GROBID performs primary scholarly PDF parsing, and PyMuPDF supplies validation and fallback extraction.

The generative layer uses a provider-neutral `SynthesisProvider` port. The selected capstone adapter is a local, single-user Pi integration: SciQuery's Node gateway speaks ACP to `pi-acp`, which bridges to Pi RPC. Pi is authenticated interactively using the user's ChatGPT/Codex entitlement. This path is explicitly classified as a **trusted local demonstration profile**, not a public multi-user production service.

## Start here

1. Read [`00-readme/IMPLEMENTATION-GUIDE.md`](00-readme/IMPLEMENTATION-GUIDE.md).
2. Review [`ASSUMPTIONS-AND-DECISIONS.md`](ASSUMPTIONS-AND-DECISIONS.md) and [`15-risks-and-adrs/DECISION-LOG.md`](15-risks-and-adrs/DECISION-LOG.md).
3. Use [`MASTER-SPEC.md`](MASTER-SPEC.md) as the consolidated design authority.
4. Inspect [`14-delivery-plan-and-backlog/IMPLEMENTATION-BACKLOG.csv`](14-delivery-plan-and-backlog/IMPLEMENTATION-BACKLOG.csv) for executable work.
5. Run the scaffold under [`17-reference-implementation/`](17-reference-implementation/README.md).

## Archive map

| Folder | Purpose |
|---|---|
| `00-readme` | navigation, implementation guide, glossary, source register |
| `01-product` | vision, users, requirements, use cases, acceptance model |
| `02-domain` | bounded contexts, domain model, lifecycle/state machines |
| `03-architecture` | C4-style views, runtime flows, deployment profiles, diagrams |
| `04-data-and-storage` | canonical data model, SQL, object storage, retention, graph projection |
| `05-document-ingestion` | arXiv discovery, PDF acquisition, parsing, normalization, idempotency |
| `06-semantic-retrieval` | embeddings, lexical retrieval, HNSW, fusion, reranking, SLOs |
| `07-citation-knowledge-graph` | reference resolution, citation contexts, graph model, traversal |
| `08-rag-and-synthesis` | context assembly, Pi/ACP adapter, prompts, claims, citation verification |
| `09-api-and-contracts` | REST API, OpenAPI, JSON schemas, errors, versioning |
| `10-security-privacy-and-licensing` | threat model, secrets, arXiv rights, agent isolation, data policy |
| `11-observability-and-operations` | metrics, logs, traces, alerts, runbooks, backup/restore |
| `12-testing-and-evaluation` | test pyramid, retrieval/citation/synthesis evaluation, load methodology |
| `13-infrastructure-and-devops` | environment profiles, Compose, CI/CD, release and rollback |
| `14-delivery-plan-and-backlog` | phase gates, backlog, definition of ready/done, release checklist |
| `15-risks-and-adrs` | risk register and architectural decision records |
| `16-traceability` | proposal-to-requirement-to-design-to-test mapping |
| `17-reference-implementation` | runnable skeleton and sample contracts |
| `source` | original proposal, extracted text, current official-source register |

## Normative language

`MUST`, `MUST NOT`, `SHOULD`, `SHOULD NOT`, and `MAY` are used as requirement levels. A statement is release-blocking only when it is marked `MUST` and mapped to an acceptance test or release gate. Targets inherited from the proposal that lack evidence are classified as **research hypotheses** rather than guaranteed outcomes.

## Scope headline

The first implementation supports English-language arXiv papers in computer science, machine learning, and artificial intelligence. It supports metadata discovery, private research acquisition and parsing, semantic and lexical retrieval, citation graph traversal, attributed synthesis, benchmark execution, and a minimal researcher interface. It excludes advanced graph completion, multilingual retrieval, public PDF redistribution, production multi-tenancy, and real-time graph visualization.
