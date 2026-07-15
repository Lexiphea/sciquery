from __future__ import annotations

from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.db import init_db
from sciquery.ingestion.jobs import sweep_stale_jobs
from sciquery.ingestion.pipeline import run_existing_source_job


def run_ingestion_job(source: str, job_id: str) -> None:
    state = AppState()
    adapter = state.adapter_for(source)
    run_existing_source_job(state, adapter, job_id)


def main() -> None:
    state = AppState()
    # Ensure the schema (including additive columns such as heartbeat_at) exists
    # before the sweep selects them, so a worker started against an un-migrated
    # DB does not crash on the ORM select.
    init_db(state.settings)
    sweep_stale_jobs(state.session_factory, state.settings.ingestion_stale_job_seconds)
    try:
        from redis import Redis
        from rq import Queue, Worker
    except ImportError as exc:
        raise ComponentUnavailable(
            "RQ worker dependencies are not installed. Install sciquery[queue]."
        ) from exc

    connection = Redis.from_url(state.settings.redis_url)
    worker = Worker([Queue("ingestion", connection=connection)], connection=connection)
    worker.work()


if __name__ == "__main__":
    main()
