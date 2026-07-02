# Degradation and failure modes

| Failure | User behavior | Internal behavior | Recovery |
|---|---|---|---|
| Dense model unavailable | sparse-only results with warning | skip dense/rerank, increment degradation metric | restart/load model; no data repair |
| Sparse projection unavailable | dense-only or PostgreSQL FTS | circuit breaker; stop querying OpenSearch | rebuild projection |
| Neo4j unavailable | graph disabled or PostgreSQL one-hop | circuit breaker and watermark warning | rebuild/restart projection |
| Pi/ACP unauthenticated | synthesis creation rejected with `PROVIDER_UNAVAILABLE`; search works | health false, no credential logging | operator runs interactive `/login` |
| Provider quota/rate limit | synthesis remains retryable/failed with retry time | exponential backoff within bounded attempts | wait or configure alternate provider |
| GROBID timeout | paper stage retries, then PyMuPDF partial path | capture parser diagnostics | restart GROBID/reprocess generation |
| arXiv 429/5xx | harvest pauses; no concurrent retry storm | global breaker and backoff | resume cursor later |
| PostgreSQL unavailable | API readiness false; no writes/reads | workers stop acking jobs | database recovery/restore |
| Redis unavailable | new async jobs unavailable; canonical reads may work | no job acknowledgement loss assumed; reconcile on return | restart and re-enqueue from DB |
| Object store unavailable | source/evidence-dependent work pauses | retry; do not mark source missing | restore storage |
| HNSW index corrupt/stale | active pointer remains previous valid build | new build rejected | rebuild and switch after validation |
| Disk pressure | ingestion pauses before exhaustion | alert, reject new large artifacts | expand/clean per retention policy |
| Malformed provider JSON | synthesis `FAILED`/`PARTIAL`, no unverified publication | bounded syntax repair then schema reject | prompt/provider fix |

## Circuit-breaker rules

A breaker tracks rolling failures and latency per adapter. `OPEN` rejects quickly; `HALF_OPEN` permits a single probe; `CLOSED` resumes. Breaker state is operational, not canonical. Retry storms are prevented by jitter, queue rate limits, and a per-dependency concurrency semaphore.

## Fail-open/fail-closed decisions

- Search may fail open to fewer retrieval stages while clearly declaring degradation.
- Source licensing, citation source-ID validation, authentication, and verified synthesis publication fail closed.
- Optional telemetry export fails open; local structured logs remain.
