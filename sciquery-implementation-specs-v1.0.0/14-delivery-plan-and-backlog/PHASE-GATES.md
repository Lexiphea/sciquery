# Phase gates and evidence checklist

| Gate | Required evidence | Blocks |
|---|---|---|
| GATE-0 Foundation | clean CI, locks, fake adapters, spec/backlog/ADR authority | all implementation |
| GATE-1 Canonical slice | migration, health, synthetic paper/search, restart/idempotency | source ingestion |
| GATE-2 Source integrity | throttle proof, checkpoint/restart, reproducible metadata manifest | large acquisition |
| GATE-3 Parse integrity | parser lineage, quality report, safe failure fixtures | embeddings/graph finalization |
| GATE-4 Representation | model registry, chunks/vectors, HNSW validation, G1 ready count | full search |
| GATE-5 Search | contract/explanation/degradation tests, baseline latency/quality | graph/synthesis evidence |
| GATE-6 Graph | edge precision sample, bounded traversal, early ablation | graph-weight tuning/final study |
| GATE-7 Synthesis | fake/live smoke, permission denial, schema/citation/claim verification | synthesis audit |
| GATE-8 Evaluation | frozen datasets/snapshot/configs, primary matrix and statistics | final claims |
| GATE-9 Hardening | load/SLO, restore/rebuild, security/license/a11y | release |
| GATE-10 Release | traceability closure, reproducibility package, shareability audit | capstone delivery |

A gate has `PASS`, `PASS_WITH_ACCEPTED_DEVIATION`, or `FAIL`. Accepted deviations state impact, mitigation, report wording, owner, and revisit condition.
