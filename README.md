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
# Production
docker compose up --build

# Development: bind-mount src and reload on changes
docker compose -f docker-compose.yml -f compose.dev.yml up --build

# NVIDIA GPU: requires the NVIDIA Container Toolkit
docker compose -f docker-compose.yml -f compose.cuda.yml up --build
```

All commands serve the API on `:8000` and mount `./data`. The image runs
`uvicorn sciquery.api.app:app` on `0.0.0.0:8000`. See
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
| GET | `/graph/co-citing` | Papers with directed `CITES` edges to every id in `papers=id1,id2` |
| POST | `/search` | Ranked retrieval results with mode selection and filters |
| POST | `/retrieve` | Ranked `RetrievedItem` list for a query |
| POST | `/synthesize` | Grounded, cited answer with claims, sources, and persisted retrieval/evidence provenance IDs |
| POST | `/graph/rebuild` | Rebuild citation and semantic-similarity graph edges from indexed papers |
| POST | `/ingest/upload` | Upload a PDF, parse it, store chunks/citations, and index paper/chunk/context vectors |
| POST | `/ingest/source` | Start a background ingestion job; downloaded PDFs are parsed and metadata-only papers are indexed |
| POST | `/ingest/expand` | Discover cited arXiv papers and run a bounded connected corpus expansion |
| GET | `/jobs/{job_id}` | Ingestion job status |
| POST | `/evaluate/retrieval` | Run a retrieval benchmark (`beir` or `citation_pairs`) and persist the run |
| POST | `/evaluate/citations` | Citation-extraction quality metrics for predicted vs gold records |
| POST | `/evaluate/synthesis` | Synthesis-fidelity metrics for a set of `SynthesisResult` objects |
| POST | `/evaluate/context-relevance` | Citation-context relevance against cited abstracts |
| POST | `/evaluate/self-consistency` | Query-from-abstract retrieval self-consistency metrics |

Retrieval modes accepted by `/search`, `/retrieve`, `/synthesize`, and
`/evaluate/retrieval` (see `retrieval/base.py`): `semantic_only`,
`citation_only`, `graph_expanded`, `hybrid` (default), `baseline_bm25`,
`baseline_tfidf`, `baseline_dense_general`, `ablation_no_graph`,
`ablation_no_reranker`.

`/search` defaults to the bounded `balanced` operating mode. `/retrieve` and
`/synthesize` preserve the legacy ranking unless `mode=fast`, `mode=balanced`, or
`mode=deep` is requested explicitly.

`/search`, `/retrieve`, and `/synthesize` default `expand_citations` to `true`.
Set `expand_citations=false` to run the default `hybrid` mode without citation
graph expansion (`ablation_no_graph`). Explicit non-default retrieval modes such
as `semantic_only`, `graph_expanded`, and `citation_only` are honored as
requested.

Source adapters for `/ingest/source`: `arxiv`, `semantic_scholar`, `crossref`,
`openalex`, and `local` / `local_pdf`. A `beir` adapter is used by the
evaluation harness.

### Connected corpus expansion

Use the synchronous operator command when no API/background worker is running:

```bash
# Inspect ranked unresolved arXiv/DOI candidates without writing
uv run python scripts/expand_corpus.py --dry-run --max-papers 25

# Ingest the 25 highest-reach arXiv candidates, re-resolve old references,
# rebuild all indexes and the graph, and save an audit report
uv run python scripts/expand_corpus.py \
  --max-papers 25 \
  --report reports/corpus-expansion.json
```

The JSON report includes selected arXiv IDs, job/download/processing counts,
before/after corpus size, resolved-reference rate, and persisted `CITES` and
semantic edge counts. Expansion is depth-one and bounded: it follows references
from the current corpus but does not recursively ingest references discovered
in the newly downloaded papers. DOI-only candidates are reported and deferred.

## Configuration

Configuration is environment-driven via `SCIQUERY_`-prefixed variables, read
from the process environment or a `.env` file. Defaults come from
`config.py` (`Settings`); `.env.example` lists every field.

| Variable | Default | Purpose |
|---|---|---|
| `SCIQUERY_DB_URL` | `sqlite:///data/sciquery.db` | SQLAlchemy database URL |
| `SCIQUERY_DATA_DIR` | `data` | Base directory for PDF blobs and artifacts |
| `SCIQUERY_INDEX_DIR` | `data/index` | Directory for vector index, BM25, and `graph.json` |
| `SCIQUERY_PAPER_EMBEDDING_MODEL` | `sentence-transformers/allenai-specter` | Embedding model for papers/chunks |
| `SCIQUERY_GENERAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | General-purpose embedding model |
| `SCIQUERY_ENABLE_GENERAL_BASELINE_INDEX` | `false` | Build the optional `general_papers` dense baseline namespace |
| `SCIQUERY_CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for reranking |
| `SCIQUERY_MODEL_DEVICE` | `auto` | ML accelerator: `auto` selects CUDA, then Apple MPS, then CPU |
| `SCIQUERY_CROSS_ENCODER_DEVICE` | (unset) | Optional reranker-only device override |
| `SCIQUERY_EMBEDDING_TARGET_DIM` | (unset) | Optional Matryoshka truncation dimension for embeddings; truncated vectors are re-normalized |
| `SCIQUERY_LLM_PROVIDER` | `anthropic` | Synthesis provider: `anthropic`, `openai`, `openai_compatible`, or `mock` |
| `SCIQUERY_ANTHROPIC_MODEL` | `claude-sonnet-5` | Anthropic model for synthesis |
| `SCIQUERY_ANTHROPIC_API_KEY` | (unset) | Anthropic API key; required when provider is `anthropic` |
| `SCIQUERY_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI or OpenAI-compatible chat completion model |
| `SCIQUERY_OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL for OpenAI-compatible `/chat/completions` API |
| `SCIQUERY_OPENAI_API_KEY` | (unset) | OpenAI API key; required when provider is `openai`, optional for `openai_compatible` |
| `SCIQUERY_OPENAI_TIMEOUT_SECONDS` | `60.0` | HTTP timeout for OpenAI-compatible synthesis calls |
| `SCIQUERY_PI_PATH` | `pi` | Path to the isolated Pi CLI synthesis backend |
| `SCIQUERY_PI_PROVIDER` | `openai-codex` | Pi provider name |
| `SCIQUERY_PI_MODEL` | `gpt-5.6-luna` | Pi synthesis model |
| `SCIQUERY_PI_THINKING_LEVEL` | `high` | Pi reasoning level passed via `--thinking` |
| `SCIQUERY_PI_TIMEOUT_SECONDS` | `120.0` | Pi subprocess timeout |
| `SCIQUERY_PI_RPC_MAX_WORKERS` | `2` | Maximum concurrent persistent Pi chat processes |
| `SCIQUERY_PI_RPC_INITIAL_WORKERS` | `2` | Pi chat processes started concurrently during warm-up |
| `SCIQUERY_PI_RPC_IDLE_SECONDS` | `900` | Shut down an unused Pi chat process after this many seconds |
| `SCIQUERY_STARTUP_WARMUP_ENABLED` | `false` | Load retrieval models and Pi chat workers before readiness; Docker enables this |
| `SCIQUERY_SEMANTIC_SCHOLAR_API_KEY` | (unset) | Optional Semantic Scholar Graph API key |
| `SCIQUERY_HNSW_M` | `16` | HNSW graph degree |
| `SCIQUERY_HNSW_EF_CONSTRUCTION` | `200` | HNSW build-time search width |
| `SCIQUERY_HNSW_EF_SEARCH` | `100` | HNSW query-time search width |
| `SCIQUERY_CHUNK_SIZE_TOKENS` | `450` | Target chunk size in tokens |
| `SCIQUERY_CHUNK_OVERLAP_TOKENS` | `50` | Overlap between adjacent chunks |
| `SCIQUERY_SEMANTIC_EDGE_THRESHOLD` | `0.85` | Minimum paper-vector similarity to add a semantic graph edge |
| `SCIQUERY_SEMANTIC_EDGE_TOP_K` | `5` | Number of HNSW paper neighbors considered per paper when rebuilding semantic edges |
| `SCIQUERY_CITATION_CONFIDENCE_THRESHOLD` | `0.7` | Minimum confidence to add a citation graph edge |
| `SCIQUERY_ENABLE_REFERENCE_RESOLUTION` | `true` | Resolve parsed references through Crossref/OpenAlex during ingestion, degrading to unresolved references on failure |
| `SCIQUERY_RESOLVE_REFERENCES_ON_UPLOAD` | `false` | Also resolve references during synchronous PDF uploads; requires `SCIQUERY_ENABLE_REFERENCE_RESOLUTION=true` |
| `SCIQUERY_INGESTION_SCHEDULER_ENABLED` | `false` | Enable the in-process scheduled ingestion loop |
| `SCIQUERY_INGESTION_SCHEDULER_INTERVAL_SECONDS` | `60` | Scheduler polling interval |
| `SCIQUERY_TASK_QUEUE` | `background` | Ingestion execution mode: `background` or `rq` |
| `SCIQUERY_REDIS_URL` | `redis://localhost:6379/0` | Redis URL for RQ ingestion workers |
| `SCIQUERY_ALERT_WEBHOOK_URL` | (unset) | Optional webhook for ingestion failure alerts |
| `SCIQUERY_ALERT_FAILURE_RATE_THRESHOLD` | `0.5` | Completed-job failure-rate threshold for alerts |
| `SCIQUERY_INGESTION_REQUESTS_PER_SECOND` | `3.0` | Per-runner source request rate limit |
| `SCIQUERY_INGESTION_MAX_ATTEMPTS` | `4` | HTTP retry attempts for source discovery/download |
| `SCIQUERY_EXPANSION_MAX_PAPERS` | `50` | Maximum cited arXiv papers in one bounded expansion |
| `SCIQUERY_EXPANSION_MIN_CITATION_COUNT` | `1` | Minimum distinct citing papers for an expansion candidate |

## Development

```bash
uv run ruff check             # lint
uv run ruff format --check    # formatting
uv run basedpyright           # Python type checking
uv run pytest                 # Python tests
bun install --frozen-lockfile
bun run typecheck:frontend    # strict TypeScript check
bun run test:frontend         # browser behavior tests
bun run build:frontend        # bundle TypeScript and frontend packages into static/js
```

`src/sciquery/api/static/js` is generated, tracked build output. Do not edit it by
hand. Rebuild it after frontend changes; CI rejects stale or non-deterministic output.

CI runs the same checks on push and pull request
(`.github/workflows/ci.yml`).

## Layout

```
src/sciquery/
  config.py schemas.py db.py models.py logging.py
  ingestion/  parsing/  embedding/  index/  graph/
  retrieval/  synthesis/ evaluation/ api/       # each has base.py + impls
tests/        foundation + per-subpackage tests
data/         SQLite DB, vector index, benchmarks (git-ignored contents)
docs/         deployment and synthesis runbooks, Part 2 implementation plan
reports/      evaluation outputs (e.g. feature_gap_matrix.csv)
```

## System behavior notes

- **LLM provider.** With `SCIQUERY_LLM_PROVIDER=anthropic` (the default),
  synthesis calls the Anthropic API and requires `SCIQUERY_ANTHROPIC_API_KEY`.
  With `SCIQUERY_LLM_PROVIDER=openai`, synthesis calls the OpenAI-compatible
  `/chat/completions` API and requires `SCIQUERY_OPENAI_API_KEY`. With
  `SCIQUERY_LLM_PROVIDER=openai_compatible`, the same API shape is used against
  `SCIQUERY_OPENAI_BASE_URL`, but the API key is optional so local compatible
  servers can run without authentication. If a required key is missing,
  synthesis endpoints return HTTP 503. Set `SCIQUERY_LLM_PROVIDER=mock` to use
  a scripted provider that needs no API key and no network (used by tests and
  local development).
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
- **Ingestion indexing.** Upload and source ingestion populate paper, chunk, and
  citation-context HNSW namespaces. Paper embeddings use duplicated title text
  plus abstract/key section content; citation contexts feed graph ranking when
  graph expansion is enabled.
- **Graph rebuilds.** Rebuilds persist citation edges and semantic-similarity
  edges. Semantic edges are generated with top-k HNSW paper-neighbor searches,
  not all-pairs comparison.
- **Schema additions.** Citation venue and paper keywords are nullable/additive
  fields. `init_db` applies these additive SQLite migrations automatically for
  existing databases.
- **Persistence locations.** The metadata database is the SQLite file at
  `SCIQUERY_DB_URL` (default `data/sciquery.db`). The vector index and its id
  maps live under `SCIQUERY_INDEX_DIR` (default `data/index`), namespaced by
  `papers`, `chunks`, `citation_contexts`, and optional `general_papers`,
  alongside the BM25/TF-IDF indexes (`bm25/`, `tfidf/`) and the knowledge graph
  (`graph.json`, node-link JSON). Uploaded and fetched PDFs share the
  content-addressed `SCIQUERY_DATA_DIR/blobs/` store.
