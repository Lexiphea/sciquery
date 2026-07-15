# Search SLO and performance benchmark

## SLO statement

On the declared single-GPU capstone profile, with services healthy, models and indexes warm, and a sealed snapshot no larger than the highest completed corpus gate, `POST /v1/search` in `fast` mode targets:

- p50 ≤ 500 ms;
- p95 < 1,000 ms;
- p99 ≤ 1,500 ms;
- error rate < 1% excluding client validation;
- no deadline violation silently converted to an apparently complete response.

The SLO excludes synthesis, source ingestion, first-time model loading, index builds, and external arXiv network time.

## Load profiles

- single-user interactive: 1 virtual user, think time 2–10 s;
- release load: 5 requests/s sustained 10 minutes;
- burst: 20 requests/s for 30 seconds;
- stress: 100 virtual users ramped gradually, used to locate saturation rather than as a release promise.

## Method

1. Pin snapshot, models, index builds, configuration, and code commit.
2. Record hardware/OS/container resources and thermal/power settings where relevant.
3. Warm each query/model/index with a separate warm-up set.
4. Use a fixed stratified query set not used for tuning.
5. Run at least three repetitions in randomized order.
6. Capture end-to-end and stage-level histograms, queue time, CPU/GPU memory, utilization, disk/cache, and errors.
7. Compare cold-start separately.
8. Save raw samples; do not report only averages.

## Optimization order

Correctness → eliminate accidental serial work → cache query/model initialization → batch reranker → tune candidate K/ef_search → tune indexes → add hardware. Do not lower evidence quality or hide skipped stages merely to claim the SLO.
