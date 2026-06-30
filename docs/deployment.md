# Deployment guide

SciQuery ships as a single FastAPI service packaged with Docker. This guide
covers the container, configuration, persistence and backups, health and
metrics endpoints, and logging.

## Docker

The `Dockerfile` builds on `python:3.11-slim`, installs dependencies with `uv`
from the locked `uv.lock`, copies `src/`, and starts the app:

```
uvicorn sciquery.api.app:app --host 0.0.0.0 --port 8000
```

`docker-compose.yml` defines one service:

| Service | Description |
|---|---|
| `api` | Builds the image, publishes `8000:8000`, mounts `./data`, and loads `.env` if present |

```bash
docker compose up --build
```

The compose file sets storage paths in the container environment:

```yaml
environment:
  SCIQUERY_DB_URL: sqlite:///data/sciquery.db
  SCIQUERY_DATA_DIR: data
  SCIQUERY_INDEX_DIR: data/index
```

An optional `.env` file is loaded when present (`required: false`). Provide the
LLM configuration there, for example `SCIQUERY_ANTHROPIC_API_KEY`, or set
`SCIQUERY_LLM_PROVIDER=mock` to run without an external API. See the
configuration table in the README for all `SCIQUERY_`-prefixed variables.

## Volumes and persistence

The compose file mounts the host directory `./data` to `/app/data` in the
container. All durable state lives under that directory:

| Path (default) | Contents |
|---|---|
| `data/sciquery.db` | SQLite metadata database (papers, chunks, citations, graph edges, ingestion jobs, evaluation runs) |
| `data/index/papers/`, `data/index/chunks/`, `data/index/citation_contexts/` | HNSW vector index and id maps per namespace |
| `data/index/bm25/` | BM25 keyword index |
| `data/index/graph.json` | Knowledge graph (networkx node-link JSON) |
| `data/uploads/` | Uploaded PDFs |
| `data/pdfs/` | PDFs fetched by source ingestion jobs |

Because `./data` is a bind mount, this state survives container restarts and
rebuilds.

## Backups

To back up a deployment, capture the metadata database and the derived
index/graph artifacts together:

- **SQLite database.** Back up the file at `SCIQUERY_DB_URL` (default
  `data/sciquery.db`). Copy it while the service is quiesced, or use
  `sqlite3 data/sciquery.db ".backup '<dest>'"` for a consistent snapshot under
  load.
- **Vector index.** Back up the whole `SCIQUERY_INDEX_DIR` tree (default
  `data/index`), including the per-namespace directories and `bm25/`.
- **Knowledge graph.** Back up `data/index/graph.json`.

The index and graph are derived from the database. If they are lost, re-embed
and re-index the corpus and call `POST /graph/rebuild` to regenerate the
citation graph from stored citations. Keeping the database and index backups in
sync avoids a costly rebuild.

## Health and metrics

- `GET /health` reports overall status plus component detail: a database
  connectivity probe (`select 1`), vector index namespaces with their document
  counts and loaded flags, and graph node/edge counts. Status is `ok` when the
  database is reachable and `degraded` otherwise. Use it as a container health
  check.
- `GET /metrics` returns per-route counters maintained in process: request
  count, error count (HTTP 5xx), summed latency, and average latency in
  milliseconds.

Requests for components that are not configured (for example synthesis without
an Anthropic API key) return HTTP 503 with a `detail` message.

## Logging

Logging is structured JSON on stdout, configured by `logging.py`
(`configure_logging` installs a `JsonFormatter` on the root logger). Each record
includes `timestamp`, `level`, `logger`, `message`, and any extra fields;
exceptions are serialized under `exception`.

The request-logging middleware (`api/middleware.py`) emits one `http_request`
record per request with `method`, `path`, `route`, `status`, and `duration_ms`.
Query text is never logged in plaintext: the middleware extracts a `query` field
from JSON request bodies and records only its SHA-256 hash as `query_sha256`,
so query contents stay out of logs while identical queries remain correlatable.

Collect container stdout with your log aggregator; each line is a complete JSON
object.
