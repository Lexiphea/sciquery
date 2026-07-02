# Runbook: PostgreSQL restore

1. Stop API/workers and prevent writes.
2. Preserve failed instance/storage for forensic analysis.
3. Provision compatible PostgreSQL/pgvector version and roles on private network.
4. Restore latest verified backup; apply WAL/PITR if configured.
5. Run schema/version checks and referential-integrity queries.
6. Compare snapshot counts, active indexes, artifact references, and outbox state with backup manifest.
7. Start Redis empty; reconstruct runnable jobs from nonterminal canonical rows.
8. Validate object hashes for a sample and run fixture paper/search.
9. Rebuild OpenSearch/Neo4j projections from canonical data.
10. Activate API after readiness; observe error/latency metrics.
11. Record actual RPO/RTO and gaps.
