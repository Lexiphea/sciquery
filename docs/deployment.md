# Deployment guide

SciQuery ships as a single FastAPI service packaged with Docker. This guide
covers the container, configuration, persistence and backups, health and
metrics endpoints, and logging.

## Docker

The multi-stage `Dockerfile` builds the frontend and Python environment separately,
then copies only runtime artifacts into `python:3.11-slim`. Compilers, `uv`, Bun build
dependencies, and source frontend files are excluded from the final image. The default
image uses CPU-only PyTorch because Compose does not expose a GPU; GPU deployments
should use a separate CUDA image target. The app starts with:

```
uvicorn sciquery.api.app:app --host 0.0.0.0 --port 8000
```

`docker-compose.yml` defines one default service:

| Service | Description |
|---|---|
| `api` | Builds the image, publishes `8000:8000`, mounts `./data`, persists the shared model cache, and loads `.env` if present |

```bash
docker compose up --build
```

For local development with a source bind mount and automatic reload, explicitly
add the development overlay:

```bash
docker compose -f docker-compose.yml -f compose.dev.yml up --build
```

### ML acceleration

SciQuery selects the fastest backend available to its installed PyTorch build:
NVIDIA CUDA, then Apple MPS, then CPU. `SCIQUERY_MODEL_DEVICE` can force `cuda`,
`mps`, or `cpu` when needed.

The default container stays CPU-only. On an NVIDIA host with the NVIDIA Container
Toolkit and an R580-or-newer driver installed, use the CUDA 13.0 build target and
GPU overlay (the host CUDA Toolkit itself is not required):

```bash
docker compose -f docker-compose.yml -f compose.cuda.yml up --build
```

Native macOS installs use PyTorch's MPS backend automatically when it is available;
MLX is not required. The CUDA image is intentionally separate because its runtime
libraries add several gigabytes to the image. To verify GPU access:

```bash
docker compose -f docker-compose.yml -f compose.cuda.yml run --rm api \
  /app/.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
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

Redis is only exposed to services on the Compose network; it is not published
on a host port. Its health check must pass before the worker starts. The API,
worker, and Redis services do not restart automatically, and the API exposes a
container health check backed by `GET /health`.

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
HTTP webhook. The JSON includes the durable job status, stage, failure code,
retry/quarantine state, counters, and the first five errors. Timeouts,
connection errors, and non-2xx responses are logged as delivery failures and do
not change the ingestion result.

## Live queue and alert smoke test

The focused tests mock Redis and HTTP delivery. For a real service check, the
`smoke` Compose profile supplies a local webhook receiver while `queue` runs an
actual Redis broker and RQ worker:

```bash
rm -f data/smoke/alerts.jsonl
SCIQUERY_TASK_QUEUE=rq \
SCIQUERY_ALERT_WEBHOOK_URL=http://alert-receiver:8081 \
docker compose --profile queue --profile smoke up --build -d
uv run python scripts/smoke_ingestion_ops.py verify
```

Set `SCIQUERY_DATA_MOUNT` and `SCIQUERY_SMOKE_MOUNT` to absolute temporary
directories when the check must not touch the normal `./data` bind mount.

The default smoke query is deliberately guaranteed to return no papers. A
successful run therefore proves that the API enqueued a real RQ job, the worker
persisted its terminal failure, and the configured webhook received the
matching alert. The command prints the job ID and terminal record. Inspect the
services if it fails:

```bash
docker compose --profile queue --profile smoke ps
docker compose --profile queue --profile smoke logs api worker redis alert-receiver
```

To additionally download and process one real arXiv paper through the queue,
leave the stack running and execute:

```bash
uv run python scripts/smoke_ingestion_ops.py verify \
  --query 'id:1706.03762' \
  --expect-status completed \
  --alert-file ''
```

This second check requires internet access and may download embedding models on
the first run. It is operational verification, not a retrieval benchmark.
Stop and remove the smoke stack with:

```bash
docker compose --profile queue --profile smoke down
```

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

- Docker probes `GET /health/live`, a lightweight process-only liveness check.
- `GET /health` and `GET /health/ready` report overall status plus component detail: a database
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

Paper chat also emits `paper_chat_prefetch_finished`, `pi_chat_started`,
`pi_tool_started`, `pi_tool_finished`, and `pi_chat_finished` records. These expose
retrieval time, Pi queue wait, tool duration, and total lock-held chat duration
without logging question text. Pi records from one chat share an `operation_id`.

Collect container stdout with your log aggregator; each line is a complete JSON
object.
