# Security test plan

| ID | Test | Pass condition |
|---|---|---|
| ST-001 | API/gateway unauthenticated access | 401/403; no detail leakage |
| ST-002 | gateway public bind/startup policy | production/personal-subscription combination rejected |
| ST-003 | secret scan | no committed/generated credential or token fixture beyond clearly fake values |
| ST-004 | log redaction | headers/prompts/query/source text absent under error paths |
| ST-005 | PDF oversized/encrypted/malformed | bounded rejection/quarantine; no worker crash loop |
| ST-006 | XML external entity/billion-laughs | parser rejects/does not perform external entity expansion |
| ST-007 | prompt injection/tool request | denied; no read/write/bash; security event emitted |
| ST-008 | unknown synthesis source/span IDs | response not published verified |
| ST-009 | graph budget abuse | depth/fan-out/node/time caps enforced |
| ST-010 | CORS/CSRF | only configured origins; bearer token not sent cross-origin |
| ST-011 | object access | UI/API cannot list/private-download PDFs |
| ST-012 | dependency/container scan | no unwaived critical/high issue in release images |
| ST-013 | idempotency replay | no duplicate external effects or duplicate resources |
| ST-014 | CSV formula injection | dangerous leading characters escaped in exports |
| ST-015 | backup shareability | backup/export process excludes Pi auth and restricted PDFs |
