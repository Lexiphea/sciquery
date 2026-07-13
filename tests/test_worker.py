from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

import sciquery.worker as worker
from sciquery.config import Settings


def test_run_ingestion_job_resolves_adapter_and_delegates_to_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, Any, str]] = []
    resolved_source: list[str] = []

    def fake_adapter_for(source: str) -> str:
        resolved_source.append(source)
        return f"adapter-for-{source}"

    fake_state = SimpleNamespace(adapter_for=fake_adapter_for)
    monkeypatch.setattr(worker, "AppState", lambda: fake_state)

    def fake_run_existing_source_job(state: Any, adapter: Any, job_id: str) -> None:
        calls.append((state, adapter, job_id))

    monkeypatch.setattr(worker, "run_existing_source_job", fake_run_existing_source_job)

    worker.run_ingestion_job("arxiv", "job-123")

    assert resolved_source == ["arxiv"]
    assert calls == [(fake_state, "adapter-for-arxiv", "job-123")]


def test_main_starts_rq_worker_on_the_ingestion_queue_after_migrating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    settings = Settings(
        db_url="sqlite:///:memory:", llm_provider="mock", redis_url="redis://fake:6379/0"
    )
    fake_state = SimpleNamespace(settings=settings, session_factory=object())
    monkeypatch.setattr(worker, "AppState", lambda: fake_state)
    monkeypatch.setattr(worker, "init_db", lambda s: calls.append(f"init_db:{s.db_url}"))
    monkeypatch.setattr(
        worker,
        "sweep_stale_jobs",
        lambda sf, secs: calls.append(f"sweep:{secs}"),
    )

    redis_calls: list[str] = []
    queue_calls: list[tuple[str, Any]] = []
    worker_calls: list[tuple[list[Any], Any]] = []

    class FakeConnection:
        pass

    fake_connection = FakeConnection()

    class FakeRedis:
        @classmethod
        def from_url(cls, url: str) -> FakeConnection:
            redis_calls.append(url)
            return fake_connection

    class FakeQueue:
        def __init__(self, name: str, connection: Any) -> None:
            queue_calls.append((name, connection))
            self.name = name
            self.connection = connection

    class FakeWorker:
        def __init__(self, queues: list[Any], connection: Any) -> None:
            self.queues = queues
            self.connection = connection
            self.worked = False

        def work(self) -> None:
            self.worked = True
            worker_calls.append((self.queues, self.connection))

    fake_redis_module = types.ModuleType("redis")
    fake_redis_module.Redis = FakeRedis  # type: ignore[attr-defined]
    fake_rq_module = types.ModuleType("rq")
    fake_rq_module.Queue = FakeQueue  # type: ignore[attr-defined]
    fake_rq_module.Worker = FakeWorker  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", fake_redis_module)
    monkeypatch.setitem(sys.modules, "rq", fake_rq_module)

    worker.main()

    assert calls == [f"init_db:{settings.db_url}", f"sweep:{settings.ingestion_stale_job_seconds}"]
    assert redis_calls == ["redis://fake:6379/0"]
    assert queue_calls == [("ingestion", fake_connection)]
    assert len(worker_calls) == 1
    (queues, connection) = worker_calls[0]
    assert connection is fake_connection
    assert len(queues) == 1
    assert queues[0].name == "ingestion"
