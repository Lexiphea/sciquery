# Privacy and logging policy

## Data minimization

Search queries may reveal research interests. Default persistence stores a SHA-256 query hash, normalized length/features, filters, results, and timing; full query text is omitted or encrypted only when the operator explicitly enables local research retention. Synthesis evidence and raw provider responses are restricted artifacts with shorter retention.

## Log policy

Allowed: service/component, timestamp, severity, correlation/trace ID, operation, safe resource IDs, stage, duration, counts, model/index IDs, error code, retry metadata, redacted dependency status.

Disallowed by default: authorization headers, tokens, database DSNs, Pi account/workspace, full prompts, evidence text, full query, source PDF text, raw provider response, stack traces in API responses.

## Research exports

Exports use pseudonymous query IDs and source IDs. Any manually annotated claim dataset is reviewed for query/evidence content and licensing before sharing. The original capstone proposal and implementation source are separate from acquired corpus content.

## Retention review

Before final project archive/share, run an inventory of database dumps, object buckets, logs, provider session files, benchmark caches, and generated reports. Produce a shareable export containing only permitted metadata, configurations, metrics, code, and selected bounded examples.
