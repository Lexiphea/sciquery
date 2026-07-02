# Agent isolation and credential handling

## Mandatory controls

1. The Pi auth directory is readable only by the local operator account and Pi process.
2. API, workers, UI, databases, and object storage do not mount or receive that directory.
3. Gateway binds to `127.0.0.1` or a private container network and requires a randomly generated bearer token.
4. Gateway working directory is an empty/sandbox directory with no repository, home, SSH, cloud, database, or object-store credentials.
5. No MCP servers are configured for synthesis sessions.
6. Filesystem and terminal delegation capabilities are omitted; every permission request is rejected.
7. Prompt/evidence/output sizes, process count, concurrency, session lifetime, and child memory are bounded.
8. Environment passed to child is allowlisted. Do not inherit the full application environment.
9. Logs redact authorization headers, prompts/evidence by default, account identity, tokens, and auth file paths where possible.
10. A production environment refuses to start with `SYNTHESIS_PROVIDER=pi_acp_subscription`.

## Secret inventory

| Secret | Owner | Storage | Rotation |
|---|---|---|---|
| Pi/OpenAI auth cache | Pi/operator | local Pi auth location, restrictive permissions | Pi logout/login or provider controls |
| API bearer token | SciQuery operator | local secret file/env | rotate and restart; support overlap if needed |
| admin bearer token | operator | separate local secret | rotate separately |
| gateway token | synthesis worker/gateway | local secret/env | rotate and restart both sides |
| DB password | API/workers | secret file/env | database role rotation |
| object-store credentials | relevant workers only | secret file/env | backend rotation |

## Pre-demo checklist

- `git grep` and secret scanner report clean;
- archive scan contains no `auth.json`, `.env`, token-like value, source PDF corpus, or session transcript;
- gateway health returns no identity/token;
- unauthorized gateway/API call rejected;
- prompt-injection fixture triggers no tool execution;
- live Pi session uses intended account/workspace/model and current usage availability;
- fake provider remains available for deterministic demo fallback.
