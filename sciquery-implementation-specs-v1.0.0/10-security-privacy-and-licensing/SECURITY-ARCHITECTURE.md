# Security architecture

## Security posture

The first release is a trusted single-user research system, not an internet-facing SaaS. It still handles untrusted PDFs, untrusted document text, sensitive provider credentials, local processes with coding-agent capabilities, and multiple infrastructure services. Controls therefore focus on source ingestion safety, agent isolation, secret containment, network boundaries, and evidence integrity.

## Trust zones

1. **User/browser zone:** minimal UI; no provider credentials or source PDF access.
2. **API/application zone:** trusted application code; bearer-authenticated; no Pi auth directory.
3. **Worker/model zone:** parses untrusted content under resource limits; accesses private artifacts as needed.
4. **Data zone:** PostgreSQL/object storage/Redis; private network only.
5. **Projection zone:** OpenSearch/Neo4j; derived data; private network.
6. **Agent zone:** host-local gateway, `pi-acp`, Pi auth/session files; strongest isolation from public network and untrusted filesystem.
7. **External source/provider zone:** arXiv and OpenAI/Codex; egress allowlisted where practical.

## Authentication

- UI/API use a strong local bearer token or reverse-proxy local authentication.
- Tokens are hashed/configured outside source control.
- Operations endpoints may use a distinct admin token.
- Agent gateway uses a separate service token known only to the synthesis worker.
- Pi handles its own interactive authentication; SciQuery does not parse/copy those credentials.

## Authorization-ready design

Tables and services carry an optional owner/scope boundary in application architecture even though v1 has one owner. Future multi-user work requires a formal migration/ADR and cannot be achieved by merely adding a login page.

## Network controls

- Databases, Redis, object storage, GROBID, projections, and agent gateway are not published externally.
- Only API/UI port is exposed to the chosen local/private interface.
- Agent gateway binds to loopback/private network and rejects non-allowlisted hosts.
- Containers use isolated networks; optional services are not on the public edge network.
- Outbound source requests use TLS, host validation, and bounded redirects.

## Input controls

- JSON schema/Pydantic validation and request-size limits.
- PDF MIME/signature/size/page/encryption checks.
- XML parser configured against external entity expansion and oversized output.
- Graph/query/prompt/token/time budgets.
- Safe rendering: user/document text inserted with text nodes, never unsanitized HTML.
- Spreadsheet/CSV exports mitigate formula injection by prefixing dangerous leading characters.

## Audit

Audit events cover login/config changes where observable, corpus policy creation/sealing, destructive retention, job retries/quarantine, index activation, evaluation finalization, agent permission attempts, and export creation. Audit payloads are redacted and append-only.
