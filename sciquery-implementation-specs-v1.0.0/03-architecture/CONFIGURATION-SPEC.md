# Configuration specification

## Principles

Configuration is typed, environment-specific, and validated at startup. Secrets are supplied through environment variables or local secret files with restrictive permissions. Every final evaluation persists a redacted canonical configuration and SHA-256 fingerprint.

## Key configuration groups

| Group | Representative fields |
|---|---|
| app | environment, log level, service name, public base URL, request body limit |
| database | DSN, pool size, statement timeout, migration policy |
| queue | Redis URL, queues, concurrency, retries, lease durations |
| object store | endpoint, bucket names, TLS, server-side encryption setting |
| arXiv | user agent/contact, throttle interval >=3 s, connection limit=1, page size, max records/job |
| parsing | GROBID URL, timeouts, concurrency, PyMuPDF fallback, quality thresholds |
| models | embedding/reranker/verifier IDs and revisions, device, precision, batch/token limits |
| retrieval | candidate K values, RRF constant, rerank K, graph budgets, search deadlines |
| graph | enabled, Neo4j URI, confidence threshold, fan-out/depth, semantic threshold |
| synthesis | provider, gateway URL/token, prompt/schema versions, evidence/token limits, timeout |
| evaluation | output path, seeds, warm-up, repetitions, bootstrap samples, concurrency profiles |
| security | auth enabled, service token hashes, allowed origins, query retention mode |

## Startup validation

Startup must reject:

- arXiv throttle below three seconds or source connection count above one;
- HNSW configuration without a matching vector dimension;
- enabled Pi provider without a loopback/private gateway URL and service token;
- production environment with personal-subscription provider profile;
- unrestricted CORS with authentication;
- object bucket overlap between source artifacts and public UI assets;
- graph depth above two in first release;
- unbounded evidence or prompt size;
- missing model revision in final evaluation mode.
