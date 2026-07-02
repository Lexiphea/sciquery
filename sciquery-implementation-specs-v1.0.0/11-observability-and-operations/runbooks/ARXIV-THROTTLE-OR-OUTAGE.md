# Runbook: arXiv throttle, rate limit, or outage

1. Confirm the global source worker count and request interval metrics.
2. If any concurrent request or interval below policy occurred, stop source workers immediately and preserve evidence.
3. Inspect status codes and `Retry-After`; do not test aggressively.
4. Open/maintain the source circuit breaker and leave jobs in `RETRY_WAIT` with cursor unchanged.
5. Verify raw response/page was not partially advanced.
6. Correct limiter configuration or wait for service recovery.
7. Resume with one probe request after the breaker delay.
8. Reconcile duplicate/missing source page records and job checkpoints.
9. Record incident and update ingestion throughput forecast.

Never add machines, proxies, or connections to bypass the source limit.
