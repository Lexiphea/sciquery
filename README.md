# SciQuery

Retrieval-augmented generation for academic literature. SciQuery ingests
papers from external sources, parses their structure and references, embeds and
indexes their content, builds a citation and semantic-similarity knowledge
graph, and answers natural-language questions by combining semantic retrieval,
keyword retrieval, and citation-graph expansion. Answers are synthesized by an
LLM and grounded with claim-level source attribution: every sentence is checked
for a valid `[S#]` citation and for overlap with the cited source text before
the answer is returned.

## Architecture

Each layer exposes a stable interface (`base.py`) that concrete implementations
plug into. Requests enter through the API and fan out to the retrieval,
synthesis, and evaluation services, which read from the vector index, the
knowledge graph, and the metadata database. Ingestion populates those stores.

```
                          FastAPI application (api/)
                                    |
        +---------------+----------------------+------------------+
        |               |                      |                  |
   retrieval/       synthesis/            evaluation/         ingest routes
   (semantic +      (LLM-grounded         (benchmarks,        (upload / source
    BM25 + graph     cited answer,         ablations,          jobs)
    fusion,          claim-level           metrics)
    reranking)       enforcement)
        |               |                      |                  |
        +-------+-------+----------+-----------+                  |
                |                  |                              |
        vector index (index/)   knowledge graph (graph/)   metadata DB (db/models)
        HNSW (hnswlib) +        networkx MultiDiGraph,      SQLAlchemy over SQLite:
        BM25 (rank-bm25),       CITES + SEMANTICALLY_       papers, chunks,
        namespaced by           SIMILAR_TO edges,           citations, graph_edges,
        papers / chunks /       node-link JSON on disk      ingestion_jobs,
        citation_contexts                                   evaluation_runs
                \                  |                        /
                 \                 |                       /
                  +------- ingestion (ingestion/) + parsing (parsing/)
                           source adapters -> PaperMetadata + PDFs
                           PDF -> sections, references, citation contexts
                           embedding (embedding/) -> dense vectors
```

Shared foundation: `config.py` (settings), `db.py` (SQLAlchemy engine and
sessions), `models.py` (ORM tables), `schemas.py` (Pydantic request/response
contracts), `logging.py` (structured JSON logs).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv python pin 3.11
uv sync                       # install dependencies
cp .env.example .env          # optional: customize configuration

# run the API
uv run uvicorn sciquery.api.app:app --reload
```

- Demo UI (research console): <http://localhost:8000/>
- Health check: <http://localhost:8000/health>
- OpenAPI docs: <http://localhost:8000/docs>

The single-page demo UI is served from `/` and its static assets from
`/static` (`src/sciquery/api/static/index.html`).

### Docker

```bash
docker compose up --build     # serves the API on :8000, mounts ./data
```

The image runs `uvicorn sciquery.api.app:app` on `0.0.0.0:8000`. See
[docs/deployment.md](docs/deployment.md).

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Demo research console (HTML) |
| GET | `/health` | Component health: database, vector index namespaces, graph node/edge counts |
| GET | `/metrics` | Per-route request, error, and latency counters |
| GET | `/papers` | List and filter papers (`query`, `source`, `year_min`, `year_max`, `limit`, `offset`) |
| GET | `/papers/{paper_id}` | Paper metadata |
| GET | `/papers/{paper_id}/chunks` | Parsed text chunks for a paper |
| GET | `/papers/{paper_id}/citations` | Outgoing references (paper cites) |
| GET | `/papers/{paper_id}/cited-by` | Incoming citations (paper is cited by) |
| GET | `/papers/{paper_id}/neighbors` | Graph neighbors (`depth`, `edge_types`) |
| POST | `/search` | Ranked retrieval results with mode selection and filters |
| POST | `/retrieve` | Ranked `RetrievedItem` list for a query |
| POST | `/synthesize` | Grounded, cited answer with claims and sources |
| POST | `/graph/rebuild` | Rebuild the citation graph from the database; returns node/edge counts |
| POST | `/ingest/upload` | Upload a PDF, parse it, store chunks/citations, and index |
| POST | `/ingest/source` | Start a background ingestion job against a source adapter |
| GET | `/jobs/{job_id}` | Ingestion job status |
| POST | `/evaluate/retrieval` | Run a retrieval benchmark (`beir` or `citation_pairs`) and persist the run |
| POST | `/evaluate/citations` | Citation-extraction quality metrics for predicted vs gold records |
| POST | `/evaluate/synthesis` | Synthesis-fidelity metrics for a set of `SynthesisResult` objects |

Retrieval modes accepted by `/search`, `/retrieve`, `/synthesize`, and
`/evaluate/retrieval` (see `retrieval/base.py`): `semantic_only`,
`citation_only`, `graph_expanded`, `hybrid` (default), `baseline_bm25`,
`ablation_no_graph`, `ablation_no_reranker`.

Source adapters for `/ingest/source`: `arxiv`, `semantic_scholar`, `crossref`,
`openalex`, and `local` / `local_pdf`. A `beir` adapter is used by the
evaluation harness.

## Configuration

Configuration is environment-driven via `SCIQUERY_`-prefixed variables, read
from the process environment or a `.env` file. Defaults come from
`config.py` (`Settings`); `.env.example` lists every field.

| Variable | Default | Purpose |
|---|---|---|
| `SCIQUERY_DB_URL` | `sqlite:///data/sciquery.db` | SQLAlchemy database URL |
| `SCIQUERY_DATA_DIR` | `data` | Base directory for PDFs, uploads, and artifacts |
| `SCIQUERY_INDEX_DIR` | `data/index` | Directory for vector index, BM25, and `graph.json` |
| `SCIQUERY_PAPER_EMBEDDING_MODEL` | `sentence-transformers/allenai-specter` | Embedding model for papers/chunks |
| `SCIQUERY_GENERAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | General-purpose embedding model |
| `SCIQUERY_CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for reranking |
| `SCIQUERY_LLM_PROVIDER` | `anthropic` | Synthesis provider: `anthropic` or `mock` |
| `SCIQUERY_ANTHROPIC_MODEL` | `claude-sonnet-5` | Anthropic model for synthesis |
| `SCIQUERY_ANTHROPIC_API_KEY` | (unset) | Anthropic API key; required when provider is `anthropic` |
| `SCIQUERY_HNSW_M` | `16` | HNSW graph degree |
| `SCIQUERY_HNSW_EF_CONSTRUCTION` | `200` | HNSW build-time search width |
| `SCIQUERY_HNSW_EF_SEARCH` | `100` | HNSW query-time search width |
| `SCIQUERY_CHUNK_SIZE_TOKENS` | `450` | Target chunk size in tokens |
| `SCIQUERY_CHUNK_OVERLAP_TOKENS` | `50` | Overlap between adjacent chunks |
| `SCIQUERY_SEMANTIC_EDGE_THRESHOLD` | `0.8` | Minimum similarity to add a semantic graph edge |
| `SCIQUERY_CITATION_CONFIDENCE_THRESHOLD` | `0.7` | Minimum confidence to add a citation graph edge |

## Development

```bash
uv run ruff check             # lint
uv run ruff format --check    # formatting
uv run pytest                 # tests
```

CI runs the same three steps on push and pull request
(`.github/workflows/ci.yml`).

## Layout

```
src/sciquery/
  config.py schemas.py db.py models.py logging.py
  ingestion/  parsing/  embedding/  index/  graph/
  retrieval/  synthesis/ evaluation/ api/       # each has base.py + impls
tests/        foundation + per-subpackage tests
data/         SQLite DB, vector index, benchmarks (git-ignored contents)
docs/         evaluation and deployment runbooks
reports/      evaluation outputs (e.g. feature_gap_matrix.csv)
```

## System behavior notes

- **LLM provider.** With `SCIQUERY_LLM_PROVIDER=anthropic` (the default),
  synthesis calls the Anthropic API and requires `SCIQUERY_ANTHROPIC_API_KEY`;
  if the key is missing, synthesis endpoints return HTTP 503. Set
  `SCIQUERY_LLM_PROVIDER=mock` to use a scripted provider that needs no API key
  and no network (used by tests and local development).
- **Embedding models download on first real use.** The
  SentenceTransformer/cross-encoder backends are lazy: the model is loaded from
  HuggingFace the first time text is actually embedded or reranked. The test
  suite runs offline against temporary databases and does not exercise real
  model downloads.
- **Graceful degradation.** Retrieval adapts to what is available. If the BM25
  index is absent, keyword retrieval contributes nothing and semantic/graph
  signals still run. If the graph is empty or absent, `graph_expanded` falls
  back to semantic results and `citation_only` returns nothing rather than
  failing. If no reranker is configured, ranking uses fused scores directly.
- **Persistence locations.** The metadata database is the SQLite file at
  `SCIQUERY_DB_URL` (default `data/sciquery.db`). The vector index and its id
  maps live under `SCIQUERY_INDEX_DIR` (default `data/index`), namespaced by
  `papers`, `chunks`, and `citation_contexts`, alongside the BM25 index
  (`bm25/`) and the knowledge graph (`graph.json`, node-link JSON). Uploaded and
  fetched PDFs are stored under `SCIQUERY_DATA_DIR` (`uploads/`, `pdfs/`).
