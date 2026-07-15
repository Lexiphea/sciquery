# SciQuery reference implementation skeleton

This scaffold is intentionally small but runnable. It demonstrates module boundaries, typed contracts, deterministic search/synthesis behavior, health endpoints, static UI, configuration, migration layout, Compose profiles, and the Pi/ACP gateway boundary. It is not the complete business implementation described in the specifications.

## Quick start without infrastructure

```bash
cd 17-reference-implementation
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
uvicorn sciquery.main:app --reload
```

Open `http://localhost:8000/`. The default adapter is in-memory with deterministic demo papers and a fake synthesis provider.

Run tests:

```bash
pytest
python -m compileall -q src
```

## Core Compose

Copy `.env.example` to `.env`, replace fake secrets, then:

```bash
docker compose -f compose.core.yaml up --build
```

The skeleton containers start PostgreSQL/pgvector, Redis, MinIO-compatible storage, GROBID, API, and a worker placeholder. Full adapter wiring is left as backlog work.

## Agent gateway

The Node gateway defaults to fake mode. See `agent-gateway/README.md`. Live mode requires local Pi and `pi-acp` configuration and must remain private.

## Important boundaries

- No API route serves stored PDFs.
- Search does not call an LLM.
- Synthesis is a separate resource.
- The fake provider is safe for CI; live Pi credentials are never included.
- `04-data-and-storage/canonical-schema.sql` in the parent archive is the normative logical model; the sample Alembic migration is intentionally minimal.
