# Paper-version processing state machine

## States

| State | Meaning | Required persisted evidence |
|---|---|---|
| `DISCOVERED` | normalized metadata exists | raw response hash, adapter revision |
| `POLICY_CHECKED` | category/date/license/source policy evaluated | policy version and decision |
| `PDF_QUEUED` | private acquisition task scheduled | source URL, throttle scope |
| `PDF_ACQUIRED` | PDF stored and hashed | object key, content hash, size, MIME validation |
| `PDF_BLOCKED` | acquisition/storage prohibited or unavailable | reason code, source link |
| `PARSE_QUEUED` | parser work scheduled | parser profile |
| `PARSED` | structured parse accepted | TEI/text artifacts, parser run and quality report |
| `PARSE_PARTIAL` | fallback text accepted with limitations | missing structures and quality flags |
| `PARSE_FAILED` | all parser attempts exhausted | attempt/error taxonomy |
| `REFERENCES_EXTRACTED` | bibliography and markers persisted | counts, linkage coverage |
| `CHUNKED` | chunk set built | chunker revision and boundaries |
| `EMBEDDED` | required embeddings persisted | model/build IDs and vector counts |
| `PROJECTION_PENDING` | derived index/graph synchronization outstanding | outbox events |
| `READY` | mandatory search assets and metadata available | readiness policy version |
| `QUARANTINED` | operator or policy excludes version from ready corpus | reason and review history |
| `SUPERSEDED` | newer version is current, but this version remains immutable | successor version ID |

## Transition rules

- Transitions require optimistic version checks.
- A worker may repeat a stage with the same input and processor revision; the resulting output hash must match or trigger a nondeterminism warning.
- Reprocessing after parser/model/chunker changes creates a new `processing_generation`. The active generation switches only after all mandatory outputs validate.
- `READY` does not require every reference to resolve, Neo4j projection, OpenSearch projection, or synthesis availability.
- `PARSE_PARTIAL` can become `READY` only under a readiness policy that explicitly permits abstract/title-only or degraded full text; evaluation must report this population separately.
- `QUARANTINED` is terminal for a generation but may be superseded by a reviewed new generation.

## Standard failure codes

`SOURCE_RATE_LIMIT`, `SOURCE_HTTP_TRANSIENT`, `SOURCE_NOT_FOUND`, `PDF_CONTENT_TYPE_INVALID`, `PDF_TOO_LARGE`, `PDF_ENCRYPTED`, `PDF_MALFORMED`, `OBJECT_STORE_UNAVAILABLE`, `GROBID_TIMEOUT`, `GROBID_INVALID_TEI`, `PYMUPDF_FAILURE`, `EMPTY_TEXT`, `REFERENCE_LINKAGE_LOW`, `CHUNK_LIMIT_EXCEEDED`, `MODEL_OOM`, `MODEL_REVISION_MISSING`, `VECTOR_DIMENSION_MISMATCH`, `PROJECTION_REJECTED`, `POLICY_LICENSE_BLOCK`, `OPERATOR_QUARANTINE`, `UNKNOWN`.

Each code declares retryability, maximum attempts, backoff, escalation, and whether fallback is permitted.
