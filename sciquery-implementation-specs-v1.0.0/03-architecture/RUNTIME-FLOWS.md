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
