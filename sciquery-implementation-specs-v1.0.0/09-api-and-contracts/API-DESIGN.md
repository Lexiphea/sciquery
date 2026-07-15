# REST API design

## Conventions

- Base path: `/v1`.
- JSON UTF-8 request/response except static UI and metrics.
- RFC 3339 UTC timestamps.
- UUIDs are opaque.
- `X-Correlation-ID` accepted/generated and echoed.
- Creation endpoints accept `Idempotency-Key` where declared.
- Errors use `application/problem+json`-compatible structure with stable SciQuery code.
- Request body, list limits, timeouts, and pagination are bounded.
- The first release uses a single service/user bearer token when authentication is enabled. The contract is authorization-ready but not multi-tenant.

## Resource model

- Search is synchronous and returns a `search_run_id`.
- Synthesis, ingestion, projection rebuilds, and evaluation are asynchronous jobs.
- Paper resources are read-only through the public API.
- Administrative actions use explicit endpoints and audit events.

## Endpoints

| Method/path | Purpose |
|---|---|
| `GET /health/live` | process liveness |
| `GET /health/ready` | dependency/readiness summary |
| `GET /v1/system/capabilities` | enabled profiles, models, indexes, limits, no secrets |
| `POST /v1/search` | ranked search; no LLM |
| `GET /v1/search-runs/{id}` | retrieve recorded search/result details |
| `GET /v1/papers/{id}` | canonical paper/version details |
| `GET /v1/papers/{id}/graph` | bounded neighborhood |
| `POST /v1/syntheses` | create synthesis job from search/query selection |
| `GET /v1/syntheses/{id}` | status and verified/partial result |
| `POST /v1/syntheses/{id}/cancel` | cooperative cancellation |
| `POST /v1/ingestions/arxiv` | create source-selection ingestion job |
| `GET /v1/jobs/{id}` | job tree/status/attempt summary |
| `POST /v1/jobs/{id}/retry` | reviewed retry for eligible terminal job |
| `POST /v1/corpus-snapshots` | create/materialize snapshot |
| `POST /v1/corpus-snapshots/{id}/seal` | validate and seal snapshot |
| `POST /v1/evaluations` | create evaluation matrix run |
| `GET /v1/evaluations/{id}` | status/summary/report links |
| `GET /v1/evaluations/{id}/metrics` | metric observations |
| `GET /metrics` | Prometheus format; private operations endpoint |

## Search request limits

- query: 3–2,000 characters;
- result limit: 1–50, default 10;
- graph depth: 0–2, default by mode;
- selected category filters: max 50;
- timeout: server-controlled; client may request a lower deadline;
- deep mode may return `202` in a future version, but v1 keeps synchronous behavior with a longer bound.

## Error codes

`VALIDATION_ERROR`, `AUTH_REQUIRED`, `FORBIDDEN`, `NOT_FOUND`, `CONFLICT`, `IDEMPOTENCY_CONFLICT`, `SNAPSHOT_NOT_READY`, `INDEX_NOT_READY`, `SEARCH_DEGRADED`, `SEARCH_TIMEOUT`, `SOURCE_RATE_LIMITED`, `PROVIDER_UNAVAILABLE`, `PROVIDER_AUTH_REQUIRED`, `SYNTHESIS_SCHEMA_INVALID`, `SYNTHESIS_VERIFICATION_FAILED`, `JOB_NOT_RETRYABLE`, `LICENSE_POLICY_BLOCK`, `DEPENDENCY_UNAVAILABLE`, `INTERNAL_ERROR`.

## Compatibility

Fields may be added compatibly. Existing enum values are not repurposed. Breaking changes use a new major API path or negotiated media/schema version. Synthesis prompt/schema versions are independent from REST version.
