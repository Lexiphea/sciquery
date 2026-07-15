# Evaluation run manifest

Every final run persists:

```json
{
  "run_id": "uuid",
  "run_kind": "retrieval|citation|synthesis|load",
  "final": true,
  "started_at": "RFC3339",
  "completed_at": "RFC3339",
  "code": {"repository": "...", "commit": "...", "dirty": false},
  "dataset": {"name": "...", "version": "...", "manifest_sha256": "..."},
  "corpus_snapshot": {"id": "...", "manifest_sha256": "...", "counts": {}},
  "configuration": {"sha256": "...", "redacted_file": "..."},
  "models": [{"purpose": "embedding", "name": "...", "revision": "...", "preprocessing_sha256": "..."}],
  "indexes": [{"logical_name": "...", "build_id": "...", "parameters": {}}],
  "prompt_and_schema": {"prompt_version": null, "schema_version": null},
  "hardware": {"cpu": "...", "ram_bytes": 0, "gpu": "...", "vram_bytes": 0, "storage": "..."},
  "software": {"os": "...", "python": "...", "containers": {}, "locks_sha256": "..."},
  "method": {"seed": 42, "warmup": {}, "repetitions": 3, "bootstrap_samples": 10000},
  "outputs": {"raw_samples": "...", "metrics": "...", "report": "..."}
}
```

Finalization rejects a dirty working tree unless an explicit source archive hash is recorded. The report cites the manifest and never relies on an unrecorded “current configuration.”
