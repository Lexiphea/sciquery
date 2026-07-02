# Definition of ready and done

## Work item ready

- linked requirement/use case and owning bounded context;
- explicit scope/out-of-scope and dependencies;
- acceptance tests/evidence identified;
- data/API/event/schema change understood;
- threat/licensing/privacy impact considered;
- telemetry and failure behavior specified;
- fixture/test data available or creation task linked;
- rollback/reprocessing implications known.

## Work item done

- implementation follows dependency rule and contracts;
- migrations/backfill/rebuild are safe and documented;
- unit/component/contract/integration tests pass at appropriate layer;
- negative/error/idempotency/degradation cases covered;
- logs/metrics/traces and alerts/runbook updated;
- security/license/privacy checks complete;
- documentation/ADR/traceability/backlog updated;
- no secrets/restricted PDFs/generated caches committed;
- acceptance evidence attached with code/config revision;
- reviewer can reproduce the behavior.

## Evaluation task done

Additionally: dataset/snapshot/config/code/model/hardware manifest frozen, raw per-query/samples retained, confidence interval/statistical method applied, exploratory/final label correct, and unsupported/negative results included.
