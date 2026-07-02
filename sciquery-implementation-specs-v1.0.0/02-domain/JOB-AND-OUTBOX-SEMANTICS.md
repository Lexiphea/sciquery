# Job, idempotency, and outbox semantics

## Delivery model

Dramatiq/Redis delivery is treated as at least once. A message acknowledges only after its canonical database transaction commits. A process crash may cause the same message to execute again; all handlers therefore acquire a logical work lease and perform idempotent upserts.

## Idempotency key patterns

| Operation | Key |
|---|---|
| source page harvest | `arxiv:harvest:{policy_hash}:{cursor}` |
| PDF acquisition | `pdf:{paper_version_id}:{source_url_hash}` |
| parse | `parse:{paper_version_id}:{pdf_hash}:{parser_profile_hash}` |
| chunk | `chunk:{paper_version_id}:{text_hash}:{chunker_hash}` |
| embed batch | `embed:{model_revision}:{preprocess_hash}:{ordered_chunk_hashes}` |
| reference resolution | `resolve:{reference_id}:{resolver_revision}:{corpus_scope}` |
| projection | `project:{projection_name}:{entity_id}:{canonical_revision}` |
| synthesis | `synthesis:{evidence_package_hash}:{provider_profile}:{prompt_version}` |
| evaluation | `evaluation:{dataset}:{snapshot}:{matrix_hash}:{code_commit}` |

## Work lease

A lease row contains owner, acquired time, heartbeat, expiry, attempt, and cancellation request. Workers use database time. Lease steal is permitted only after expiry plus clock-skew allowance. Long tasks heartbeat at less than one-third of lease duration.

## Transactional outbox

The producing transaction inserts an outbox row with event ID, aggregate/version, payload schema version, ordering key, and destination class. A dispatcher publishes and marks delivery. Projection consumers store inbox deduplication records. Poison events move to dead letter without blocking unrelated ordering keys.

## Cancellation

Cancellation is cooperative. Batch jobs stop scheduling new children and signal running children. Stages that cannot safely abort complete their atomic unit and mark cancellation afterward. No stage leaves an active index pointer referring to a partial build.

## Reconciliation

Scheduled reconciliation detects:

- canonical ready papers missing required vectors;
- outbox rows not delivered after threshold;
- projections behind canonical revision;
- acquired PDFs with no parse job;
- active index pointers to non-completed builds;
- synthesis runs without terminal provider/verifier status;
- snapshot membership inconsistent with recorded counts.
