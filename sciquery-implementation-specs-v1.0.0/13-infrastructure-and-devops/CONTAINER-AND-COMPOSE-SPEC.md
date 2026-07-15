# Container and Docker Compose specification

## Images

- Python application image: multi-stage, non-root, minimal runtime, locked dependencies, healthcheck.
- Agent gateway image: Node 22+ minimal, non-root. Live Pi auth integration may run on host to avoid unsafe credential mounts.
- No custom database images unless extension installation requires it; pin image digests for final runs.
- GROBID image/revision is pinned and reported.

## Compose files

- `compose.core.yaml`: API, default/CPU/model workers, PostgreSQL/pgvector, Redis, object storage, GROBID.
- `compose.full.yaml`: extends core with OpenSearch and Neo4j, full-profile environment.
- Agent gateway is opt-in via profile or host instructions.
- Only API/UI port is published by default; infrastructure ports bind to loopback only when debugging.

## Volumes

Separate named volumes for PostgreSQL, object storage, Redis (optional durability), OpenSearch, Neo4j. Pi auth is not a general Compose volume. Backups write to a separate host path with access controls.

## Health and dependencies

Compose healthchecks indicate process/dependency readiness, but application startup still handles unavailable optional services. Avoid `depends_on` as a substitute for retry/readiness logic.

## Resource limits

Provide safe starting CPU/memory limits and document that Docker Compose enforcement varies by mode/platform. Model/GROBID/OpenSearch/Neo4j concurrency and internal limits are also configured; container memory alone is insufficient.
