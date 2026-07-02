# Backup, retention, and recovery

## Recovery objectives for capstone profile

- RPO target: 24 hours for canonical database and manifests; zero loss is not promised.
- RTO target: 4 hours for core search after host/storage failure.
- Derived projections may take longer and are excluded from core RTO.

## Backup set

1. PostgreSQL logical dump plus role/schema metadata; WAL/PITR optional where available.
2. Object-store manifest and derived artifacts required to avoid expensive reprocessing.
3. Configuration templates and redacted configuration fingerprint.
4. Model lock/revision manifest; model weights may be reacquired from their licensed source.
5. Corpus snapshot manifests and evaluation exports.
6. Pi/OpenAI credentials are explicitly excluded and must be reauthenticated.

## Restore order

1. Recreate private network and secrets.
2. Restore PostgreSQL; run schema compatibility check without automatic destructive migration.
3. Restore or mount object storage; run hash/reference reconciliation.
4. Start Redis empty; reconstruct runnable jobs from canonical nonterminal state.
5. Start GROBID/model workers and verify known fixture.
6. Rebuild PostgreSQL FTS/HNSW only if needed.
7. Rebuild OpenSearch and Neo4j projections from canonical rows.
8. Activate indexes only after count/hash/smoke validation.
9. Reauthenticate Pi interactively and run a fake-provider test before live synthesis.

## Destructive retention

A dry-run report lists objects/rows eligible for deletion. Deletion requires confirmation and an audit event. A paper removed from a snapshot remains globally stored unless the source retention policy also expires. Restricted PDFs are deleted before or with the corresponding source-artifact record, while metadata/source links may remain.
