# SciQuery

An AI-powered synthesis engine for academic research: retrieval-augmented
generation over a corpus of academic papers, enriched with a citation and
semantic-similarity **knowledge graph** so answers can traverse how ideas cite
and build on one another.

Given a natural-language question, SciQuery ingests papers from external
sources, parses their structure and references, embeds and indexes their
content, builds a citation graph, retrieves the most relevant passages
(semantic + keyword + graph expansion), and synthesizes a grounded, cited
answer with claim-level source attribution.

## Architecture

Layered services, each with a stable interface (`base.py`) that concrete
implementations plug into:

```
ingestion   source adapters -> normalized PaperMetadata + PDFs
parsing     PDF -> sections, references, citation contexts (ParsedPaper)
embedding   text -> dense vectors (SPECTER / MiniLM)
index       HNSW vector index + BM25 keyword index
graph       citation + semantic knowledge graph (networkx, node-link JSON)
retrieval   semantic / citation / graph-expanded / hybrid + ablations
synthesis   LLM-grounded answer with claims + sources (Anthropic / mock)
evaluation  benchmark harness -> retrieval & answer metrics
api         FastAPI app exposing the above
```

Shared foundation: `config.py` (settings), `db.py` (SQLAlchemy engine/session),
`models.py` (ORM), `schemas.py` (Pydantic contracts), `logging.py` (JSON logs).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv python pin 3.11
uv sync                       # install dependencies
cp .env.example .env          # optional: customize configuration

# run the API
uv run uvicorn sciquery.api.app:app --reload
# -> http://localhost:8000/health

# tests and linting
uv run ruff check
uv run ruff format --check
uv run pytest
```

### Docker

```bash
docker compose up --build     # serves the API on :8000, mounts ./data
```

## Layout

```
src/sciquery/
  config.py schemas.py db.py models.py logging.py
  ingestion/  parsing/  embedding/  index/  graph/
  retrieval/  synthesis/ evaluation/ api/       # each has base.py + impls
tests/        foundation + per-subpackage tests
data/         SQLite DB, vector index, benchmarks (git-ignored contents)
reports/      evaluation outputs
```

Configuration is environment-driven via `SCIQUERY_`-prefixed variables; see
`.env.example` for the full set.
