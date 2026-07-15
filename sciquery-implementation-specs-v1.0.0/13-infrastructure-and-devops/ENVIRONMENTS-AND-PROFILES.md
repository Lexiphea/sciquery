# Environments and profiles

## `test`

Deterministic adapters, temporary database where required, no internet, no Pi auth, no source PDFs, fixed clock/seeds. CI default.

## `dev-core`

PostgreSQL/pgvector, Redis, object store, GROBID, API/workers. PostgreSQL FTS and canonical citation tables. Optional small/local models. Data is disposable/private.

## `dev-full`

Adds OpenSearch and Neo4j. Used for integration, projection, and evaluation development.

## `capstone`

Pinned full profile, declared model/parser/image revisions, backups, GPU limits, agent gateway on trusted host, final snapshots/experiments. Configuration is frozen per evaluation run.

## `production-evolution`

Reference only. Personal subscription provider is forbidden. Requires managed identity, secret store, TLS, tenant authorization, hardened containers, network policies, managed backups, and formal source-content governance.

## Promotion

Code/config/model/prompt changes promote from test → dev-core → dev-full → capstone after gates. Corpus data is not blindly promoted; snapshots are materialized and hashed in the target environment.
