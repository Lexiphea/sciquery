# Runbook: stuck or failing jobs

1. Identify queue, oldest job, state, lease owner/expiry, heartbeat, attempt history, and common failure code.
2. Confirm worker/process health and dependency breaker state.
3. For expired lease with dead worker, allow the reconciler to release/requeue; avoid manual duplicate submission.
4. For repeated deterministic failures, pause the job type and quarantine affected inputs rather than exhaust resources.
5. For transient dependency failures, verify backoff and attempt caps.
6. Use dry-run retry eligibility. Retrying after a parser/model/config change must create a new processing generation/revision.
7. Inspect idempotency/output rows before retry.
8. Audit any manual retry/cancel/quarantine.
9. Run reconciliation and validate no duplicate artifacts/edges/vectors.
