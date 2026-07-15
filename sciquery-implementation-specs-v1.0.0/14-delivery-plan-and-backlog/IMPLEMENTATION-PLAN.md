# High-spec implementation plan

The plan is phase/gate based because the user requested that the proposal timeline be ignored. A phase can overlap another only when its entry criteria are satisfied. Every phase ends with demonstrable evidence; code completion alone is insufficient.

## Phase 0 — decision and repository baseline

**Objective:** establish authority, reproducibility, and a safe development loop.  
**Entry:** specifications accepted.  
**Work:** repository layout; Python/Node toolchains; locked dependencies; configuration model; coding/architecture rules; CI; deterministic adapters; fixture policy; issue/backlog import; ADR process; source/license inventory.  
**Exit evidence:** clean CI; API/worker/gateway skeletons compile; secret scan clean; architecture import test; release manifest template; all mandatory requirements assigned.

## Phase 1 — canonical platform vertical slice

**Objective:** persist one synthetic paper and return it through the API.  
**Work:** PostgreSQL/pgvector schema and migrations; repository/UoW; job/outbox primitives; object-store port; health/readiness; correlation/error model; deterministic paper fixture; minimal UI shell.  
**Exit:** one command starts core profile; migration up/down/restore tested; synthetic paper/search endpoint works; restart/idempotency tests pass.

## Phase 2 — arXiv metadata and corpus controls

**Objective:** materialize a small reproducible arXiv metadata set without violating source constraints.  
**Work:** arXiv ID parser; OAI/API adapter; global limiter; raw response storage; canonical mapping; selection policy; checkpoint/retry; paper/version/author/category upserts; dry-run estimate; snapshot draft/membership.  
**Exit:** G0/G1 metadata job can stop/restart without duplicates or skipped cursor; throttle test proves one connection and ≥3-second spacing; manifest reproduces counts.

## Phase 3 — private PDF and scholarly parsing

**Objective:** turn selected versions into auditable structured documents.  
**Work:** license decision fields; safe download; object storage; PDF validation; GROBID integration; TEI validation/normalization; PyMuPDF cross-check/fallback; parser run/quality; sections/references/markers; retry/quarantine UI/API.  
**Exit:** stratified fixture PDFs produce structured artifacts; malformed/oversized/encrypted inputs fail safely; parser lineage is reproducible; failures visible.

## Phase 4 — chunking and representation

**Objective:** create reproducible searchable representations.  
**Work:** tokenizer/model registry; section-aware chunks; paper title+abstract representation; deterministic and CPU/GPU embedding adapters; batch/OOM behavior; vector persistence; HNSW build/activation; PostgreSQL FTS document.  
**Exit:** G1 papers reach `READY`; exact-scan vs HNSW validation report; model/preprocessing/index manifest; resource profile.

## Phase 5 — search and reranking

**Objective:** implement non-generative, explainable search.  
**Work:** query/filter contracts; dense/sparse adapters; RRF; paper aggregation/dedup; reranker; fast/balanced/deep modes; deadlines/degradation; result explanations; search-run persistence; minimal search UI.  
**Exit:** end-to-end search contract tests; stage timing; sparse/dense/hybrid smoke metrics; fast-mode baseline measured, even if target not yet achieved.

## Phase 6 — citation resolution and graph retrieval

**Objective:** create trustworthy explicit relationships and test bounded graph value early.  
**Work:** exact/heuristic resolver; confidence calibration scaffolding; citation contexts; canonical edges; PostgreSQL traversal; semantic-edge offline build; Neo4j projection/reconciliation; graph API/UI inspection; graph expansion/blend/ablation.  
**Exit:** known citation fixtures resolve correctly; ambiguous references remain unresolved; graph budgets tested; early graph-on/off evaluation determines whether to continue/tune or emphasize citation context as the contribution.

## Phase 7 — attributed synthesis through Pi/ACP

**Objective:** produce structured, source-grounded synthesis without putting agent capability in the search path.  
**Work:** evidence package; provider port/fake; Node gateway; ACP lifecycle/golden tests; local Pi login runbook; permission denial; prompt/schema; response parsing; claim/citation validation; local verifier; async jobs; synthesis UI.  
**Exit:** fake provider passes CI; live local provider passes private smoke; injection fixture causes no tool access; unknown citations rejected; verified/partial/failed states demonstrable.

## Phase 8 — evaluation framework and corpus gate

**Objective:** execute the proposal's empirical study reproducibly.  
**Work:** BEIR adapters; TF-IDF/BM25/generic/scientific dense baselines; in-domain citation-context dataset and leakage audit; metric/statistical engine; citation gold workflow; synthesis audit; experiment matrix; report exporter; seal highest viable corpus snapshot.  
**Exit:** primary retrieval matrix complete; graph/rerank ablations complete; citation and synthesis evaluations reported with uncertainty; achieved corpus and exclusions documented.

## Phase 9 — performance, operations, and hardening

**Objective:** verify the one-second search interpretation and operational safety.  
**Work:** load generator; warm/cold profiles; stage optimization; contention/resource tests; dashboards/alerts; backup/restore; projection rebuild; stuck-job/source/model/agent runbooks; security tests; dependency/container scans; accessibility.  
**Exit:** search SLO report; 100-VU stress saturation report; restore/rebuild exercise; no unwaived release-blocking security/license issue.

## Phase 10 — release and capstone evidence

**Objective:** produce a defensible final artifact and demonstration.  
**Work:** requirement closure; final manifests/checksums; negative-result reporting; feature-gap analysis; demo fixture/fallback; operator guide; final report tables/figures; source/content shareability audit; tagged release.  
**Exit:** all mandatory release gates pass or have an explicit accepted deviation; every research hypothesis marked supported/not supported/inconclusive; final archive is reproducible and contains no restricted corpus/credentials.

## Critical path

Canonical schema/job/outbox → arXiv metadata identity → PDF parse/structure → chunk/model registry/vector → search → resolved citation edges → graph ablation → evidence package/provider/verification → final snapshot/evaluation → performance/recovery/release.

## Parallelizable work

- UI can follow stable API mocks after Phase 1.
- Security tests and runbooks begin with each component, not at the end.
- Evaluation metric code and BEIR adapters can start during search implementation.
- Node ACP gateway can be developed against golden/fake transport before live synthesis.
- OpenSearch/Neo4j projections can follow canonical fallback implementations.

## Pivot points

- If 5,000 papers are not feasible, seal the largest quality-controlled snapshot and report source/compute bottlenecks.
- If graph gain is marginal, preserve graph as an evaluated negative result and prioritize citation-context retrieval/attribution quality.
- If Pi/ACP is unstable, retain fake-provider tests, present search/graph as core, and document live-provider limitation; do not weaken citation verification.
- If sub-second search is missed, publish stage evidence and optimize within quality constraints rather than excluding slow queries.
