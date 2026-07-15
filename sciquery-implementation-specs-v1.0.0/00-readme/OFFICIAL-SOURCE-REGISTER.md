# Current official-source register

Access date: 2026-07-14. URLs are included for reproducibility; implementation must re-check version-specific documentation before locking dependencies.

| Area | Source | Design use |
|---|---|---|
| Pi | https://github.com/earendil-works/pi/blob/main/packages/coding-agent/README.md | installation, `/login`, subscription providers, RPC/SDK modes |
| Pi provider setup | https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/providers.md | OpenAI ChatGPT/Codex authentication behavior |
| Pi ACP adapter | https://github.com/svkozak/pi-acp | ACP-to-Pi RPC bridge, prerequisites, limitations |
| ACP | https://agentclientprotocol.com/ and https://github.com/agentclientprotocol/agent-client-protocol | protocol lifecycle and schemas |
| OpenAI Codex authentication | https://developers.openai.com/codex/auth | subscription versus API authentication and safe programmatic use |
| arXiv API terms | https://info.arxiv.org/help/api/tou.html | rate limits, metadata rights, PDF redistribution boundary |
| arXiv API user manual | https://info.arxiv.org/help/api/user-manual.html | query and pagination behavior |
| arXiv OAI-PMH | https://info.arxiv.org/help/oa/index.html | incremental metadata harvesting |
| FastAPI | https://fastapi.tiangolo.com/ | API framework behavior |
| PostgreSQL | https://www.postgresql.org/docs/ | canonical database and full-text search |
| pgvector | https://github.com/pgvector/pgvector | vector types, HNSW indexes, distance operators |
| OpenSearch | https://docs.opensearch.org/ | optional BM25/hybrid projection |
| Neo4j | https://neo4j.com/docs/ | optional graph projection and traversal |
| GROBID | https://grobid.readthedocs.io/ | TEI extraction service and operational modes |
| PyMuPDF | https://pymupdf.readthedocs.io/ | PDF validation and fallback extraction |
| Sentence Transformers | https://www.sbert.net/ | embedding and cross-encoder interfaces |
| BEIR | https://github.com/beir-cellar/beir | benchmark dataset and metric conventions |
| OpenTelemetry | https://opentelemetry.io/docs/ | traces, metrics, logs correlation |

## Source-control policy

Dependency versions are locked only after the core scaffold passes its compatibility suite. The specification uses compatible version ranges in source manifests and requires a committed lockfile in the implementation repository. Third-party adapters such as `pi-acp` are treated as volatile integrations and isolated behind contract tests.
