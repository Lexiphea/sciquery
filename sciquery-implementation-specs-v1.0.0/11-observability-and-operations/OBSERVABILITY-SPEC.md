# Observability specification

## Correlation model

Every external request receives a correlation ID. Distributed traces propagate W3C trace context through API, queue messages, workers, GROBID, model calls, projection adapters, and agent gateway where supported. Jobs additionally carry stable job/attempt IDs; search and synthesis carry their resource IDs.

## Structured logs

JSON fields include `timestamp`, `severity`, `service`, `environment`, `version`, `event`, `correlation_id`, `trace_id`, `span_id`, safe entity IDs, stage, attempt, duration, status, error code, retryability, and configuration/model/index IDs. Free-form messages are secondary.

## Metrics

### API/search

- request count, error count, active requests;
- latency histogram by endpoint/mode/status;
- search stage latency: normalize, embed, dense, sparse, fusion, rerank, graph, assembly;
- candidate/result counts and degraded component count;
- cache hit/miss and timeout/skip counts.

### Ingestion/jobs

- discovered/processed/ready/partial/quarantined counts;
- queue depth/oldest age by queue;
- job success/retry/failure ratios by stage/code;
- arXiv request count/status/delay and throttle violation counter;
- PDF bytes/pages and acquisition duration;
- GROBID latency/status/quality distributions;
- chunk/vector/reference/edge counts;
- model batch tokens/items, latency, OOM and batch-reduction events.

### Graph/projections

- outbox pending/age, projection lag/watermark;
- OpenSearch/Neo4j upsert failures;
- active graph nodes/edges and reconciliation mismatch;
- graph query nodes expanded, paths, budget exhaustion.

### Synthesis

- jobs by status/provider;
- gateway health, child starts/crashes, ACP protocol errors;
- time to first update, total provider time, output bytes/tokens estimate;
- schema failures, unknown citations, support labels, unsupported-claim rate;
- permission/tool-request attempts;
- evidence sources/spans/tokens and truncation.

### Resources

CPU, RSS, disk, DB connections/locks/query time, Redis memory, object-store errors, OpenSearch heap, Neo4j heap/page cache, GPU utilization/memory/temperature where available.

## Tracing sampling

All error/slow requests are retained. Normal requests use configurable sampling; final performance runs may sample all traces if overhead is measured. Evidence/query content is not placed in span attributes.

## Dashboards

1. System readiness and dependencies.
2. Ingestion funnel and failure taxonomy.
3. Search SLO and stage latency.
4. Model/GPU performance.
5. Projection/graph health.
6. Synthesis verification and agent gateway.
7. Evaluation-run progress and resource utilization.
