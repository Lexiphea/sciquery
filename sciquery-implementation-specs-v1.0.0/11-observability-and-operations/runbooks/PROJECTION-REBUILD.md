# Runbook: OpenSearch or Neo4j projection rebuild

1. Leave current valid projection active if possible.
2. Create a new build/namespace tied to canonical snapshot/watermark.
3. Stream deterministic batches; checkpoint by canonical ID/revision.
4. Retry individual failures; do not skip silently.
5. Validate counts, sampled content/edges, fixed query suite, and latency.
6. Confirm no stale/missing active canonical entities.
7. Atomically switch alias/config pointer.
8. Monitor for rollback window.
9. Roll back pointer if validation/production smoke fails.
10. Retire/delete old projection only after audited confirmation.
