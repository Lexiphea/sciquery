# Idempotency, pagination, and concurrency

## Idempotency

Creation endpoints hash canonical request JSON plus caller scope. Reusing an idempotency key with the same fingerprint returns the original resource. Reusing it with different content returns `IDEMPOTENCY_CONFLICT`. Keys are retained at least as long as the resource and active retry window.

## Optimistic concurrency

Administrative state transitions may accept `If-Match` with an entity revision/ETag. Snapshot sealing, active-index switching, and retry/quarantine operations reject stale revisions.

## Pagination

Paper/job/evaluation lists use opaque cursor pagination ordered by a stable tuple such as `(created_at, id)`. Cursor encodes ordering values and filters in a signed token. Maximum page size is 100. Evaluation metrics can return bounded arrays; raw per-query results are exported as artifacts rather than oversized API responses.

## Rate limits

The local first release uses conservative per-token limits and maximum concurrent searches/syntheses. Source arXiv throttling is separate and global. A response may include standard rate-limit/retry headers, but no client can raise the arXiv request rate.
