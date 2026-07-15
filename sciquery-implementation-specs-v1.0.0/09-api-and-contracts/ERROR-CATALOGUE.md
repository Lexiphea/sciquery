# Error catalogue

| HTTP | Code | Retryable | Meaning |
|---:|---|---:|---|
| 400 | `VALIDATION_ERROR` | no | request failed semantic or field validation |
| 401 | `AUTH_REQUIRED` | no | missing/invalid service token |
| 403 | `FORBIDDEN` | no | operation not allowed by role/profile/policy |
| 404 | `NOT_FOUND` | no | resource absent or not visible |
| 409 | `CONFLICT` | conditional | state transition conflict |
| 409 | `IDEMPOTENCY_CONFLICT` | no | same idempotency key with different request fingerprint |
| 409 | `SNAPSHOT_NOT_READY` | later | snapshot not sealed/usable |
| 409 | `INDEX_NOT_READY` | later | required active index absent/stale |
| 422 | `LICENSE_POLICY_BLOCK` | no | source content operation forbidden by policy |
| 429 | `SOURCE_RATE_LIMITED` | yes | source/gateway rate limit with retry guidance |
| 503 | `DEPENDENCY_UNAVAILABLE` | yes | required dependency unavailable |
| 503 | `PROVIDER_UNAVAILABLE` | conditional | synthesis provider disabled/unhealthy |
| 503 | `PROVIDER_AUTH_REQUIRED` | operator | Pi requires interactive authentication |
| 504 | `SEARCH_TIMEOUT` | yes | search deadline exceeded without acceptable degraded response |
| 422 | `SYNTHESIS_SCHEMA_INVALID` | no | provider output failed schema |
| 422 | `SYNTHESIS_VERIFICATION_FAILED` | no | answer cannot be published under evidence policy |
| 409 | `JOB_NOT_RETRYABLE` | no | retry requested for ineligible state/failure |
| 500 | `INTERNAL_ERROR` | conditional | unexpected error; details redacted |

Responses never include stack traces, SQL, credentials, full prompts, or private source content.
