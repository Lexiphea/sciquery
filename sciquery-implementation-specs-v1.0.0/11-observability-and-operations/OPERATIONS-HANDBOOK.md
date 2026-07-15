# Operations handbook

## Daily/active-session checks

- health/readiness and enabled capabilities;
- disk space and object bucket growth;
- PostgreSQL backup freshness;
- queue depth/oldest age and dead letters;
- arXiv source breaker/throttle metrics;
- projection watermarks;
- model/GPU health;
- Pi/ACP health only when synthesis is planned.

## Starting the system

1. Verify secret files and private network.
2. Start canonical stores and run health checks.
3. Run database migration status; do not auto-apply unknown destructive migrations.
4. Start object storage/GROBID/Redis.
5. Start optional projections and validate aliases/databases.
6. Start model worker and run fixture inference.
7. Start API/default workers and validate readiness.
8. Start/reauthenticate agent gateway only when needed.
9. Run search and fake-synthesis smoke tests before live use.

## Stopping

Pause new ingestion/evaluation, wait for short tasks, request cancellation for long batches, stop workers before Redis, stop API, then stores. Agent gateway/Pi can be stopped independently. Emergency shutdown may leave retries, but canonical state and leases allow reconciliation.

## Change management

Every release has code commit, dependency lock, container digests, schema version, model/parser revisions, prompt/schema versions, configuration fingerprint, migration plan, rollback plan, and smoke-test evidence. Final benchmark runs are not reused after any of these change without a new run ID.

## Capacity management

At every corpus gate, update storage/index/model memory and ingestion-duration estimates. Preserve 20% disk headroom. Pause before critical pressure. Do not begin a large PDF batch without estimated source/derived storage and expected completion under arXiv throttling.
