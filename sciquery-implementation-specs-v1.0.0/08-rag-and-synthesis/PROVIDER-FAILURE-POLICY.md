# Provider failure and retry policy

| Condition | Retry? | Action |
|---|---:|---|
| gateway unreachable/startup failure | yes, bounded | retry after health check; preserve evidence package |
| Pi not authenticated | no automatic | mark `PROVIDER_UNAVAILABLE`; operator reauth required |
| provider quota/rate limit | yes if retry time known | `RETRY_WAIT`; do not spin |
| ACP protocol incompatibility | no | open breaker; require compatibility update |
| permission/tool request | normally no | deny; if generation continues safely, record; repeated attempts terminate |
| total timeout | one retry optional | cancel/kill child; consider smaller evidence/output only as a new configuration |
| malformed JSON | no provider retry by default | deterministic cleanup then fail schema |
| unknown citations | no | fail referential integrity; no “best guess” remapping |
| unsupported claims | no provider retry by default | remove/downgrade/fail under verifier policy |
| child process crash | one retry | capture redacted exit metadata; breaker on recurrence |

Retries reuse the immutable evidence package and prompt version. Any evidence reduction or prompt change creates a distinct attempt/configuration and is reported.
