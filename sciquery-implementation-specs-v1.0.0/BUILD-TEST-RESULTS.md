# Build and scaffold test results

**Artifact:** SciQuery implementation specifications v1.0.0  
**Validation date:** 2026-07-14

The tests below were run against the exact source tree packaged in this archive. Generated caches, installed dependencies, and compiled output were removed before the final manifest and ZIP were created.

| Validation | Environment | Result |
|---|---|---|
| Fresh virtual environment and editable Python install (`pip install -e .[dev]`) | Python 3.13.5; project minimum is Python 3.12 | PASS |
| FastAPI reference scaffold tests | Pytest 9.0.2 | PASS - 7 tests |
| arXiv throttle configuration contract | Python configuration model | PASS |
| Python syntax compilation | `compileall` | PASS |
| Agent gateway dependency installation | Node.js 22.16.0; npm 10.9.2 | PASS |
| Agent gateway TypeScript strict type check | TypeScript compiler | PASS |
| Agent gateway unit tests | Node test runner | PASS - 5 tests |
| Agent gateway production build | TypeScript compiler | PASS |
| Agent gateway fake-mode HTTP smoke test | loopback health and authenticated `/v1/generate` | PASS |
| OpenAPI 3.1 validation | `openapi-spec-validator`; 18 paths | PASS |
| JSON Schema meta-validation | Draft 2020-12; 2 schemas | PASS |
| JSON/YAML parsing and CSV shape checks | generator validation | PASS |
| Graphviz diagram rendering | 6 DOT sources to SVG | PASS |
| ZIP integrity | `unzip -t` | PASS after final packaging |
| Docker Compose semantic merge | Docker unavailable in build environment | NOT RUN; YAML syntax passed |
| Live Pi/ACP provider call | Requires the user's interactive Pi login and pinned local versions | NOT RUN by design |
| PostgreSQL, pgvector, GROBID, Redis, MinIO, Neo4j, and OpenSearch integration | Requires external containers and model/corpus materialization | NOT RUN; specified in phase gates/backlog |

## Interpretation

These results show that the contracts and runnable **in-memory/fake-provider scaffold** are internally consistent and executable. They do not claim that the complete SciQuery implementation, live subscription-backed synthesis, corpus ingestion, retrieval-quality targets, citation extraction targets, or one-second search SLO have already been achieved. Those remain governed by the implementation backlog and evidence gates.
