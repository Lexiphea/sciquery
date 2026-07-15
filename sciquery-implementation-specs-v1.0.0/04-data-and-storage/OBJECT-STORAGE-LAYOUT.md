# Object-storage layout

Buckets/prefixes are logically separated to avoid accidental publication.

```text
sciquery-private-source/
  arxiv/{base_id}/{version}/source.pdf
  arxiv/{base_id}/{version}/source-response.xml
sciquery-derived/
  parse/{paper_version_id}/{generation}/{parser_run_id}/document.tei.xml
  parse/{paper_version_id}/{generation}/{parser_run_id}/text.txt
  parse/{paper_version_id}/{generation}/{parser_run_id}/quality.json
  evidence/{evidence_package_id}/manifest.json
  evidence/{evidence_package_id}/spans.jsonl
  provider/{synthesis_run_id}/raw-response.txt
  evaluation/{evaluation_run_id}/...
sciquery-system/
  index-manifests/{index_build_id}.json
  exports/{export_id}/...
```

## Required object metadata

`sha256`, `content_type`, `byte_size`, `classification`, `source_uri`, `paper_version_id`, `created_by_stage`, `processor_revision`, `retention_class`, and optional `license_uri`.

## Access rules

- API runtime has read access only to required derived/evidence artifacts and no list-all permission.
- Ingestion workers can write private source and parse prefixes.
- UI/static server cannot access private buckets.
- Agent gateway never receives object-store credentials. Python sends only an already bounded evidence envelope.
- Signed URLs for source PDFs are not issued by the first release.

## Integrity

Every upload is streamed through SHA-256, written to a temporary key, verified, then atomically promoted where the backend supports it. Database rows are committed only with final object key/hash. A reconciliation job detects orphan database references and unreferenced objects after a safety window.
