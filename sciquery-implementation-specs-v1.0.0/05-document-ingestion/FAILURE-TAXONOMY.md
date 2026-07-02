# Ingestion failure taxonomy and retry matrix

| Failure class | Retry | Max attempts | Fallback | Quarantine trigger |
|---|---:|---:|---|---|
| arXiv rate limit/5xx/network | yes, exponential+jitter | 5 | none | prolonged outage pauses job, not individual quarantine |
| arXiv 404/withdrawn | no/conditional | 1 | metadata-only | source permanently unavailable |
| invalid redirect/MIME/signature | no | 1 | metadata-only | immediately |
| oversized/encrypted PDF | no | 1 | metadata-only | immediately |
| object-store transient | yes | 5 | none | after attempts |
| GROBID timeout/5xx | yes | 3 | PyMuPDF partial | after both paths fail |
| malformed/low-quality TEI | once | 2 | PyMuPDF partial | quality below readiness policy |
| empty/image-only text | no by default | 1 | OCR deferred | immediately |
| chunker invariant violation | after bug/config correction | 1 per revision | none | immediately |
| embedding OOM | yes with batch reduction | 4 | CPU or smaller profile if declared | after minimum batch fails |
| vector dimension/nonfinite | no | 1 | none | configuration defect |
| reference resolver ambiguity | not a job failure | n/a | remain unresolved | never promotes edge |
| OpenSearch/Neo4j projection | yes | 10 | canonical fallback | does not quarantine paper |

Every failure record includes a safe message, underlying exception class/code, dependency response metadata where permitted, attempt count, input IDs/hashes, processor revision, and correlation/trace IDs. Raw document text and credentials must not appear in error logs.
