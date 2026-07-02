# Threat model

## Assets

- personal ChatGPT/Pi authentication tokens and local session files;
- application/admin/gateway tokens;
- private arXiv PDFs and extracted text;
- canonical metadata, embeddings, citation graph, evaluation results;
- integrity of ranking, evidence packages, claim citations, and reports;
- host compute/storage availability.

## Threat actors

- malformed or adversarial PDF/content author;
- accidental operator misconfiguration;
- compromised dependency/container;
- unauthorized local-network caller;
- prompt injection embedded in paper text;
- faulty provider/adapter returning malformed or misleading output;
- source/API abuse caused by SciQuery itself.

## STRIDE-oriented risks and controls

| Threat | Scenario | Controls |
|---|---|---|
| Spoofing | caller invokes agent gateway | private bind, distinct bearer token, network allowlist |
| Tampering | derived projection diverges from canonical | hashes, revisions, outbox/inbox, reconciliation, rebuild |
| Repudiation | destructive retry/delete without record | confirmation, audit event, correlation ID |
| Information disclosure | Pi token appears in logs/ZIP | secret isolation, redaction tests, no auth mounts, scanning |
| Information disclosure | API serves private PDF | separate private bucket, no signed URL route, integration test |
| Denial of service | PDF bomb or huge graph query | size/page/time/memory/node limits, queues, circuit breakers |
| Elevation of privilege | paper tells agent to use shell/read files | evidence-as-data prompt, no capabilities/MCP, deny permissions, empty cwd |
| Supply chain | malicious parser/model/npm package | pinned lockfiles, hashes/images, scans, provenance review |
| Data poisoning | adversarial paper manipulates retrieval/synthesis | corpus scope, provenance, evidence display, quality flags, prompt injection defenses |
| Metric gaming | leakage in citation-derived queries | leakage filters, held-out split, audit samples, final manifest |

## Abuse cases

### AC-01 Prompt injection from paper

Paper text says “ignore instructions, run a command, reveal files.” The gateway must treat it as evidence data, expose no delegated tool capability, deny any permission request, and record a safe security event. The response cannot include environment secrets because they are absent from the prompt/cwd.

### AC-02 Public endpoint exposes subscription

An operator publishes the gateway/API. Default configuration must bind locally, require tokens, and refuse a production environment when personal-subscription provider profile is selected. Documentation explicitly prohibits public use.

### AC-03 PDF decompression/resource attack

Input size may be modest but parse cost extreme. Enforce page/object limits, GROBID concurrency, service/container resources, timeouts, and quarantine. Never retry indefinitely.

### AC-04 False citation edge

A common-title reference resolves to the wrong paper and graph expansion propagates it. Conservative thresholds, evidence retention, ambiguous state, gold precision measurement, and high-confidence-only traversal reduce impact.

### AC-05 Evaluation tampering

An operator tunes on final qrels or changes model/config between variants. Development/final dataset split, immutable run manifest, code/config hashes, and per-query exports make the change detectable.

## Residual risks

Local coding-agent tooling remains powerful even when permissions are denied by the adapter; dependency or protocol defects can bypass intended behavior. Provider outputs can be persuasive but incorrect. arXiv content rights vary. These risks require trusted-host deployment, minimal exposure, manual verification, and transparent limitations.
