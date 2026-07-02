# Proposal traceability matrix

| ID | Proposal statement | PDF pages | Requirements/decisions | Specs | Tests/evidence |
|---|---|---|---|---|---|
| P-001 | Problem: literature overload and keyword search misses semantic relations | 4,6,28 | BR-001; FR-001; FR-003; FR-048 | 01-product; 06-semantic-retrieval | EV-RET-001 |
| P-002 | Purpose-built RAG combining dense search, citation graph, and constrained synthesis | 4,6-8,28-30 | BR-001; FR-003-010; FR-024-040 | 03-architecture; 06; 07; 08 | EV-RET-MATRIX-001; EV-GRAPH-001; EV-SYN-001 |
| P-003 | English CS/ML/AI scope | 4,8-10 | FR-011; NFR-012; EVAL-001 | 01-product; 05-document-ingestion | AT-ARXIV-POLICY-001 |
| P-004 | Semantic embeddings over title abstract body with chunking/hierarchical treatment | 29,41 | FR-020-021 | 05-document-ingestion/CHUNKING-SPEC.md; 06/MODEL-SELECTION-AND-HOSTING.md | AT-CHUNK-001; AT-EMBED-001 |
| P-005 | HNSW vector index and modular index technology | 25,29,35-36,41 | FR-003; NFR-001-003 | 06/HNSW-INDEX-SPEC.md | EV-LAT-001; EV-HNSW-001 |
| P-006 | Retrieve K=10 then cross-encoder rerank | 31-32,41-42 | FR-005; FR-007 | 06/RETRIEVAL-PIPELINE.md; 06/RERANKING-SPEC.md | AT-SEARCH-RERANK-001 |
| P-007 | PDF processing and bibliographic field extraction using existing tools | 30,42 | FR-015-019 | 05/PDF-PARSING-AND-QUALITY.md | EV-CITE-001 |
| P-008 | Citation graph with citation and semantic edges | 29-30,42 | FR-024-030 | 07/GRAPH-MODEL.md | AT-CITE-EDGE-001; AT-SEM-EDGE-001 |
| P-009 | Citation context sentence/paragraph and relevance | 30,42-43 | FR-028; FR-051 | 07/CITATION-EXTRACTION-AND-RESOLUTION.md | EV-CITE-001 |
| P-010 | Multi-hop retrieval using cited and citing papers | 29-30,33-34 | FR-009-010; EVAL-007 | 07/MULTI-HOP-RETRIEVAL.md | EV-GRAPH-001 |
| P-011 | Attributed multi-document synthesis with hallucination controls | 4,30,32-33,50 | FR-031-040; EVAL-005 | 08/* | EV-SYN-001; EV-HALL-001 |
| P-012 | Autonomous/semi-automated ingestion, metadata consistency, versioning, monitoring | 4,8,42-43,45-46,51 | FR-011-023; FR-054-057 | 05/*; 11/* | AT-JOB-IDEMP-001; OE-QUEUE-001 |
| P-013 | API-level evaluation and REST endpoint | 10,45 | FR-041-046 | 09/* | AT-OPENAPI-001; AT-UI-SMOKE-001 |
| P-014 | BEIR SciFact and TREC-COVID | 4,43-44 | EVAL-001-002 | 12/RETRIEVAL-EVALUATION.md | EV-DATASET-001; EV-DATASET-002 |
| P-015 | About 200 citation-derived query-document pairs | 4,43-44 | EVAL-003-004 | 12/RETRIEVAL-EVALUATION.md | EV-ARXIVSET-001 |
| P-016 | TF-IDF BM25 generic dense baselines and ablation | 44 | FR-048; EVAL-007 | 12/RETRIEVAL-EVALUATION.md | EV-RET-MATRIX-001; EV-GRAPH-001 |
| P-017 | Retrieval metrics P/R/NDCG/MRR and significance | 43-44 | FR-049-050 | 12/METRIC-DEFINITIONS.md | AT-METRIC-001; AT-STATS-001 |
| P-018 | 100-paper citation gold set and F1/error analysis | 44 | FR-051; EVAL-006 | 12/CITATION-EVALUATION.md | EV-CITE-001 |
| P-019 | Claim attribution review, three raters, kappa >.75, hallucination <5% | 44 | FR-052; EVAL-005 | 12/SYNTHESIS-EVALUATION.md | EV-SYN-001; EV-HALL-001 |
| P-020 | Synthetic usability queries and 100 concurrent load test | 45 | FR-049; NFR-001; OPS-001 | 12/LOAD-RESOURCE-AND-SCALABILITY.md | EV-LAT-001; EV-STRESS-001 |
| P-021 | Targets >80% P@10 >85% R@10 and 85% citation F1 | 45 | EVAL-006; BR-003 | 01/ACCEPTANCE-AND-SUCCESS-MODEL.md; 12/* | EV-RET-001; EV-CITE-F1-001 |
| P-022 | No advanced graph completion/link prediction | 10 | Deferred scope | 01/PRODUCT-VISION-AND-SCOPE.md; 07/GRAPH-MODEL.md | Trace review |
| P-023 | No advanced production UI/real-time visualization | 9-10 | FR-045-046; ADR-016 | 01/PRODUCT-VISION-AND-SCOPE.md; 15/ADR-016 | AT-UI-SMOKE-001 |
| P-024 | Citation extraction limited by underlying tools and PDF formats | 10,49 | R-001; R-004 | 15/RISK-REGISTER.md; 12/CITATION-EVALUATION.md | EV-CITE-001 |
| P-025 | Initial 5K and memory profiles 5K/10K/15K, scale aspiration 100K+ | 13,25,47,50 | ADR-004; NFR-011 | ASSUMPTIONS-AND-DECISIONS.md; 12/LOAD-RESOURCE-AND-SCALABILITY.md | EV-SCALE-001 |
| P-026 | Sub-one-second cited synthesis in abstract/expected outcome | 4-5,36 | ADR-005; NFR-001; NFR-004 | 06/SEARCH-SLO-AND-BENCHMARK.md; 08/SYNTHESIS-ARCHITECTURE.md | EV-LAT-001; EV-SYN-LAT-001 |
| P-027 | Risk: graph recall gain may be low and pivot to citation context | 50 | R-007 | 15/RISK-REGISTER.md; 14/IMPLEMENTATION-PLAN.md | EV-GRAPH-001 |
| P-028 | Risk: LLM hallucination >10%, enforce citations and shorten output/increase K | 50 | R-010; FR-035-036 | 08/CLAIM-VERIFICATION.md | EV-HALL-001 |
| P-029 | Risk: source rate limiting with exponential backoff and caching | 51 | R-003; FR-012 | 05/ARXIV-SOURCE-SPEC.md; 11/runbooks/ARXIV-THROTTLE-OR-OUTAGE.md | AT-ARXIV-RATE-001 |
