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
