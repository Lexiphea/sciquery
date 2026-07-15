# Query and synthesis lifecycles

## Search lifecycle

1. Validate request and resolve requested/default snapshot.
2. Normalize Unicode, whitespace, and filters; detect unsupported empty/identifier-only queries.
3. Create query embedding under the selected representation profile.
4. In parallel, retrieve dense and sparse paper/chunk candidates.
5. Convert candidates to paper-level units and preserve best passages.
6. Apply RRF, deterministic tie-breaking, and filter consistency checks.
7. Rerank a bounded set when the mode allows.
8. Expand citation neighbors from bounded seeds when enabled.
9. Score graph candidates with explicit components rather than replacing semantic relevance.
10. Deduplicate by paper, enforce diversity/coverage limits, and select final results.
11. Build explanations from stage outputs; never ask the LLM to invent ranking explanations.
12. Persist redacted run data and return response.

## Synthesis lifecycle

1. Receive a search run ID or standalone query plus optional selected paper IDs.
2. Revalidate source readiness and authorization.
3. Select evidence spans under per-paper and total token budgets.
4. Freeze the evidence package and hash each source/span.
5. Render a versioned system instruction and data envelope.
6. Invoke provider through `SynthesisProvider` with timeout and cancellation.
7. Parse JSON/schema response; repair only syntax using deterministic rules, not semantic invention.
8. Validate all source and span references.
9. Split output into atomic claims and evaluate support.
10. Remove or downgrade claims that fail policy.
11. Publish verified/partial response and persist raw/parsed/verifier artifacts.
12. Expose limitations: corpus boundary, evidence coverage, unresolved contradictions, and provider status.

## Status values

`QUEUED`, `ASSEMBLING_EVIDENCE`, `PROVIDER_RUNNING`, `VALIDATING_SCHEMA`, `VERIFYING_CLAIMS`, `VERIFIED`, `PARTIAL`, `FAILED`, `CANCELLED`, `EXPIRED`.
