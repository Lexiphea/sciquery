# Architectural decision log

| ADR | Decision | Status |
|---|---|---|
| ADR-001 | Modular monolith with process-separated workers | Accepted |
| ADR-002 | PostgreSQL/pgvector is canonical; OpenSearch/Neo4j are projections | Accepted |
| ADR-003 | arXiv-only initial source with global compliant throttle | Accepted |
| ADR-004 | Progressive corpus gates instead of fixed corpus promise | Accepted |
| ADR-005 | Under-one-second applies to search only | Accepted |
| ADR-006 | Search and synthesis are separate resources/failure domains | Accepted |
| ADR-007 | Local scientific embeddings and cross-encoder selected by benchmark | Accepted |
| ADR-008 | RRF default fusion and bounded graph boost | Accepted |
| ADR-009 | Conservative exact-first citation resolution | Accepted |
| ADR-010 | Pi/ACP subscription adapter is trusted-local only | Accepted |
| ADR-011 | GROBID primary parser with PyMuPDF validation/fallback | Accepted |
| ADR-012 | Immutable corpus snapshots/index builds/evidence/evaluation runs | Accepted |
| ADR-013 | SciFact and in-domain arXiv set primary; TREC-COVID diagnostic | Accepted |
| ADR-014 | Synthesis verification fails closed | Accepted |
| ADR-015 | Core/full infrastructure profiles with canonical fallbacks | Accepted |
| ADR-016 | Minimal UI served by API; no advanced real-time graph visualization | Accepted |
