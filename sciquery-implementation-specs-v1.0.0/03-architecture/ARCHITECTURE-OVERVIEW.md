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
