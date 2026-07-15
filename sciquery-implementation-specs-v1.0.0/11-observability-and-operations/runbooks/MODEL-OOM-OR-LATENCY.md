# Runbook: model OOM or search latency regression

1. Determine whether query embedding, bulk embedding, reranker, or verifier is affected.
2. Capture model/revision, precision, batch/token sizes, GPU memory before/peak, concurrent jobs, and input length distribution.
3. Stop new model batches if repeated OOM.
4. Retry once with reduced batch/token budget under the same model profile; map per-item status.
5. For search, disable/skip reranker only under declared degradation policy; do not hide it.
6. Check accidental multiple model loads, memory leaks, GPU fragmentation, thermal throttling, and competing processes.
7. Compare stage-level latency with prior manifest and cold/warm distinction.
8. Tune batch/candidate count/ef_search on development queries, then rerun quality gates.
9. Change model/precision only through a new model profile and evaluation run.
