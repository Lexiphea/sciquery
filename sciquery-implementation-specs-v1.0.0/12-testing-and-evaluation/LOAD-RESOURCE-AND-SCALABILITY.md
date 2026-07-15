# Load, resource, and scalability evaluation

## Corpus gates

Measure G0 fixture, G1 500–1,000, G2 up to 5,000, G3 up to 15,000 if achieved. G4 uses metadata/synthetic vectors to test 100,000-scale schema/index behavior and must be labeled synthetic or partial.

## Measurements by gate

- paper/version/ready/partial/quarantine counts;
- source and derived storage bytes;
- chunks/references/markers/citation/semantic edges;
- metadata harvest and PDF acquisition wall time constrained by source policy;
- GROBID papers/hour and failure distribution;
- embedding items/tokens per second and peak memory;
- HNSW build time/peak memory/index bytes;
- sparse/graph projection time/size;
- search quality and p50/p95/p99 by mode;
- load saturation, throughput, errors, queue time;
- backup/restore and projection rebuild duration.

## Concurrency profiles

- 1, 5, 10, 20 requests/s for search until saturation;
- 100 virtual-user stress ramp as the proposal requests, with no claim that 100 concurrent full LLM syntheses are supported;
- synthesis gateway concurrency 1 default and queue behavior under 5–20 queued jobs;
- ingestion/model workloads separately and co-located with search to quantify interference.

## Resource isolation experiment

Compare search latency with no background work, parsing, embedding, projection, and evaluation loads. Use worker concurrency/resource limits to preserve interactive search. Report contention and selected operational limits.

## Scalability claims

Extrapolation must show assumptions and confidence bounds. A successful 100K synthetic-vector query test demonstrates index/schema feasibility, not successful parsing/citation extraction of 100K papers. The final report uses exact language.
