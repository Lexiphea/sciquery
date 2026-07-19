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

`docker-compose.yml` defines one default service:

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
LLM configuration there, for example `SCIQUERY_ANTHROPIC_API_KEY` for Anthropic
or `SCIQUERY_OPENAI_API_KEY` for OpenAI. Set
`SCIQUERY_LLM_PROVIDER=openai_compatible` and `SCIQUERY_OPENAI_BASE_URL` for a
local or third-party compatible `/chat/completions` server, or set
`SCIQUERY_LLM_PROVIDER=mock` to run without an external API. See the
configuration table in the README for all `SCIQUERY_`-prefixed variables.

## Distributed ingestion workers

By default `POST /ingest/source` runs jobs through FastAPI background tasks in
the `api` process (`SCIQUERY_TASK_QUEUE=background`). For distributed ingestion,
enable the compose `queue` profile and set the API to enqueue jobs to RQ:

```bash
SCIQUERY_TASK_QUEUE=rq SCIQUERY_REDIS_URL=redis://redis:6379/0 docker compose --profile queue up --build
```

The profile adds:

| Service | Description |
|---|---|
| `redis` | Redis broker for RQ |
| `worker` | Runs `sciquery-worker`, listens on the `ingestion` queue, and shares `./data` with the API |

Relevant settings:

| Variable | Purpose |
|---|---|
| `SCIQUERY_TASK_QUEUE` | `background` uses FastAPI background tasks; `rq` enqueues source ingestion jobs |
| `SCIQUERY_REDIS_URL` | Redis URL used by both the API queue client and workers |

Scale ingestion capacity by running more workers, for example:

```bash
docker compose --profile queue up --scale worker=3
```

Multiple workers should share the same database and `SCIQUERY_DATA_DIR` volume so
downloaded PDFs, metadata, and indexes stay visible across processes.

## Scheduled ingestion and alerts

Scheduled queries are stored in the database and managed through:

- `POST /ingest/schedules`
- `GET /ingest/schedules`
- `DELETE /ingest/schedules/{id}`

Set `SCIQUERY_INGESTION_SCHEDULER_ENABLED=true` to start the in-process
scheduler in the API lifespan. It polls every
`SCIQUERY_INGESTION_SCHEDULER_INTERVAL_SECONDS` seconds and runs due schedules
through the same ingestion runner path as manual source jobs.

Ingestion alerts are logged as structured warnings when a job fails or when a
completed job's failure rate exceeds `SCIQUERY_ALERT_FAILURE_RATE_THRESHOLD`.
Set `SCIQUERY_ALERT_WEBHOOK_URL` to also send the alert summary as JSON to an
HTTP webhook. Webhook delivery failures are logged and do not fail ingestion.

## Volumes and persistence

The compose file mounts the host directory `./data` to `/app/data` in the
container. All durable state lives under that directory:

| Path (default) | Contents |
|---|---|
| `data/sciquery.db` | SQLite metadata database (papers, chunks, citations, graph edges, ingestion jobs, evaluation runs) |
| `data/index/papers/`, `data/index/chunks/`, `data/index/citation_contexts/`, `data/index/general_papers/` | HNSW vector index and id maps per namespace |
| `data/index/bm25/`, `data/index/tfidf/` | Keyword indexes |
| `data/index/graph.json` | Knowledge graph (networkx node-link JSON) |
| `data/blobs/` | Content-addressed uploaded and fetched PDFs |

Because `./data` is a bind mount, this state survives container restarts and
rebuilds.

## Upgrades

Back up `data/` before upgrading. On startup, `init_db` creates missing tables,
applies additive SQLite column migrations, and relocates legacy PDFs into the
content-addressed `data/blobs/` store. The PDF migration drops
`papers.pdf_path` only after every legacy file is safely represented by a blob;
unresolved files are retained and retried on the next startup.

## Backups

To back up a deployment, capture the metadata database and the derived
index/graph artifacts together:

- **SQLite database.** Back up the file at `SCIQUERY_DB_URL` (default
  `data/sciquery.db`). Copy it while the service is quiesced, or use
  `sqlite3 data/sciquery.db ".backup '<dest>'"` for a consistent snapshot under
  load.
- **Vector index.** Back up the whole `SCIQUERY_INDEX_DIR` tree (default
  `data/index`), including the per-namespace directories and keyword indexes.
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
a required LLM API key) return HTTP 503 with a `detail` message.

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
