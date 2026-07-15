# Model selection and local hosting

## Selection philosophy

The proposal requires domain-specific scientific embeddings and a cross-encoder. The specification does not hard-code one model before measuring quality, latency, memory, licensing, and reproducibility. A model becomes primary only after a G1 selection benchmark.

## Candidate profiles

### Deterministic test profile

A seeded hash embedding and token-overlap reranker. It is not a quality model; it guarantees deterministic tests without model downloads.

### CPU development profile

A compact sentence-transformer embedding and compact MS MARCO-style cross-encoder. It prioritizes developer feedback and verifies the serving interface. Results are not final scientific evidence unless explicitly labeled.

### GPU capstone profile

Candidate scientific retrievers include SPECTER2-compatible title/abstract representations and other currently maintained scientific-text embedding models with clear revision/license metadata. Candidate rerankers include locally hosted cross-encoders evaluated on the project's query/document format. No candidate is selected solely from a public leaderboard.

## Selection experiment

For each candidate, measure:

- SciFact and in-domain arXiv-set nDCG@10, Recall@10/100, MRR;
- query and batch-document throughput;
- p50/p95 latency at batch sizes 1, 8, 32 as supported;
- GPU/CPU memory and index bytes per paper/chunk;
- maximum input length/truncation behavior;
- reproducibility and model revision availability;
- license/deployment compatibility;
- performance by query type and paper age/category.

Select a Pareto-efficient profile and record the decision in an ADR. Keep at least one generic dense model as a baseline.

## Model registry requirements

Every loaded model records provider/repository, exact model name, immutable commit/revision, file hashes where practical, tokenizer revision, adapter name, dimension, max tokens, preprocessing instructions, precision, device class, license, and date retrieved.

## Serving model

For capstone feasibility, the Python model worker loads embedding, reranker, and optional NLI models in one process if memory permits. Concurrency is bounded. Query embedding can use a small dedicated process or in-process cache when that is necessary for the fast SLO. A production evolution may use dedicated inference servers.

## Determinism

Final evaluation fixes seeds, inference/eval mode, tokenizer/revision, preprocessing, precision, and library versions. GPU kernels may remain nondeterministic; the report states the limitation and verifies that ranking variation is negligible over repeated runs.
