# HNSW index specification

## Index units

Maintain separate logical indexes for paper representations and evidence chunks. Paper retrieval is mandatory. Chunk retrieval is optional but recommended for synthesis evidence.

## Initial parameters

| Parameter | Initial value | Tuning range |
|---|---:|---:|
| distance | cosine | fixed unless model requires dot product |
| `m` | 16 | 8, 16, 24, 32 |
| `ef_construction` | 128 | 64, 128, 256 |
| query `ef_search` | 80 fast / 160 balanced | calibrated by recall-latency curve |
| paper candidate K | 100 | 50–300 |
| chunk candidate K | 150 | 50–500 |

These are starting values, not universal optima.

## Build procedure

1. Select immutable model/preprocessing and corpus scope.
2. Validate vector count, dimension, finite values, duplicate entities, and expected membership.
3. Load vectors before index creation when bulk-building a new profile.
4. Set maintenance memory and worker settings within host limits.
5. Build HNSW concurrently where supported and monitor memory/disk/time.
6. Validate exact-scan recall on a stratified query sample.
7. Benchmark p50/p95 under cold/warm and concurrent load.
8. Record index parameters/artifact manifest.
9. Activate through `active_index` pointer only after validation.

## Filter behavior

Approximate search with restrictive filters can lose candidates if filtering occurs after ANN candidate exploration. The retrieval adapter must oversample under filters, use iterative scans/features supported by the selected pgvector version, or fall back to a two-step/exact strategy for small filtered subsets. Filtered recall receives dedicated tests.

## Memory profiling

At each achieved corpus gate, record table bytes, vector bytes, HNSW index bytes, build peak RSS, build time, query resident memory, and cache state. Estimate rather than assume 100K scale. Synthetic-vector tests may validate architecture but must be labeled as synthetic.

## Index drift

A growing live index is acceptable for interactive use, but final evaluation uses an immutable build over a sealed snapshot. Incremental insertions after sealing require a new build/run designation.
