# Evidence package specification

## Manifest

```json
{
  "evidence_package_id": "uuid",
  "schema_version": "1.0",
  "snapshot_id": "uuid",
  "search_run_id": "uuid|null",
  "question": "...",
  "intent": "overview",
  "retrieval_configuration_hash": "sha256",
  "sources": [...],
  "budget": {
    "max_sources": 10,
    "max_spans_per_source": 3,
    "max_evidence_tokens": 12000,
    "used_tokens": 9372
  },
  "selection_diagnostics": {...},
  "created_at": "RFC3339",
  "manifest_sha256": "sha256"
}
```

## Source record

A source record contains `source_id`, paper/version UUIDs, arXiv ID/version, title, ordered authors, submitted/updated year, categories, abstract/HTML/PDF links, search rank and stage scores, graph paths used, and selected spans.

## Span record

A span contains exact `span_id`, chunk ID, section heading/path, page range, character range, text, text hash, passage score, and selection reason. Text is escaped and length-limited. A span cannot be modified after package freeze.

## Selection algorithm

1. Start with top final search results or explicit user selection.
2. Retrieve best chunks per paper for the question.
3. Reserve one span for each selected paper before adding additional spans.
4. Prefer abstract/result/method/discussion passages based on query intent, but keep relevance primary.
5. Avoid duplicate/overlapping spans.
6. Include citation contexts only when they explain a graph path relevant to the question.
7. Enforce token budget deterministically; record every excluded source/span and reason.
8. Hash canonical JSON and store immutable artifact.

## Privacy and licensing

Evidence packages are private research artifacts. They are not exposed publicly or included in general exports. API responses return limited snippets needed for user inspection and arXiv source links.
