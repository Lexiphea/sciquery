# Test strategy

## Test pyramid

### Unit tests

Pure functions and domain invariants: arXiv ID parsing, normalization, title/author matching features, state transitions, idempotency keys, chunk boundaries, RRF, graph budgets, evidence selection, schema/reference validation, metric calculations, bootstrap/randomization, redaction, and configuration checks.

### Component tests

Adapters against local/fake dependencies: PostgreSQL repositories, pgvector queries, arXiv response fixtures and limiter, GROBID TEI fixtures, PyMuPDF PDF fixtures, OpenSearch/Neo4j projection idempotency, object-store integrity, Dramatiq handler replay, model adapters with deterministic substitutes, ACP transport golden messages.

### Contract tests

OpenAPI request/response validation, JSON schemas, error catalogue, idempotency behavior, gateway HTTP contract, ACP version negotiation/update parsing, and outbox event schemas.

### Integration tests

Docker Compose core/full profiles: ingest a small permitted fixture; parse/chunk/embed; search sparse/dense; resolve a known citation; project and traverse graph; create fake synthesis; backup/restore/rebuild projection.

### End-to-end tests

Minimal UI search→inspect→synthesize flow, ingestion job status, evaluation report view, degraded search when optional components are stopped, and source link behavior.

### Non-functional tests

Security, latency/load, memory/index build, fault injection, recovery, data quality, accessibility, and license controls.

## Test data policy

Committed tests use tiny synthetic or clearly permitted fixtures, plus metadata/text snippets within appropriate limits. Full acquired corpus PDFs are not committed. Network tests are opt-in and never run in normal CI. Final evaluation datasets are materialized by scripts with license/source manifests.

## Quality gates

- formatting/type/lint/static architecture tests;
- unit/contract tests;
- migration and schema validation;
- core-profile integration smoke;
- security/secret/dependency scan;
- final evaluation and release evidence outside routine CI.

## Coverage

Line coverage is diagnostic, not a goal by itself. Mandatory domain/application modules target ≥85% branch coverage; adapters may be lower but require contract/integration coverage. Critical policies—licensing, idempotency, evidence validation, permission denial—require explicit tests regardless of aggregate coverage.
