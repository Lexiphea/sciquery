from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import sciquery.ingestion.scheduler as scheduler_module
from sciquery.api.container import AppState
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.jobs import IngestionJobRunner
from sciquery.ingestion.pipeline import process_paper_callback, rebuild_ingestion_indexes
from sciquery.ingestion.scheduler import run_due_schedules
from sciquery.models import Base, Chunk, ScheduledQuery
from sciquery.schemas import PaperMetadata


def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


class SchedulerAdapter(BaseSourceAdapter):
    source_name = "arxiv"

    def __init__(self) -> None:
        self.searches: list[tuple[str, int]] = []

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        self.searches.append((query, max_results))
        return [PaperMetadata(title=f"{query} paper", doi=f"10.1/{len(self.searches)}")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        return None


class SchedulerEmbedder(BaseEmbedder):
    model_name = "scheduler-fake-embedder"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray([len(text), text.lower().count("rag")], dtype=np.float32)


def test_run_due_schedules_uses_clock_and_updates_last_run(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = SchedulerAdapter()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    after_jobs = 0

    with factory() as session:
        session.add(ScheduledQuery(source="arxiv", query="rag", max_results=1, interval_hours=24))
        session.commit()

    def after_job() -> None:
        nonlocal after_jobs
        after_jobs += 1

    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    first = run_due_schedules(
        session_factory=factory,
        job_runner=runner,
        adapter_resolver=lambda source: adapter,
        data_dir=tmp_path,
        clock=lambda: now,
        after_job=after_job,
    )
    second = run_due_schedules(
        session_factory=factory,
        job_runner=runner,
        adapter_resolver=lambda source: adapter,
        data_dir=tmp_path,
        clock=lambda: now + timedelta(hours=1),
        after_job=after_job,
    )
    third = run_due_schedules(
        session_factory=factory,
        job_runner=runner,
        adapter_resolver=lambda source: adapter,
        data_dir=tmp_path,
        clock=lambda: now + timedelta(hours=25),
        after_job=after_job,
    )

    with factory() as session:
        schedule = session.scalar(select(ScheduledQuery))

    assert [job.status for job in first] == ["completed"]
    assert second == []
    assert [job.status for job in third] == ["completed"]
    assert adapter.searches == [("rag", 1), ("rag", 1)]
    assert schedule is not None
    assert schedule.last_run_at is not None
    assert schedule.last_run_at.replace(tzinfo=UTC) == now + timedelta(hours=25)
    assert after_jobs == 2


def test_due_schedules_share_one_index_rebuild(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = SchedulerAdapter()
    rebuilds = 0
    with factory() as session:
        session.add_all(
            [
                ScheduledQuery(
                    source="arxiv", query=f"query-{index}", max_results=1, interval_hours=24
                )
                for index in range(3)
            ]
        )
        session.commit()

    def after_job() -> None:
        nonlocal rebuilds
        rebuilds += 1

    jobs = run_due_schedules(
        session_factory=factory,
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        adapter_resolver=lambda _source: adapter,
        data_dir=tmp_path,
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        after_job=after_job,
    )

    assert [job.status for job in jobs] == ["completed"] * 3
    assert rebuilds == 1


def test_run_due_schedules_marks_run_even_when_after_job_raises(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = SchedulerAdapter()
    now = datetime(2026, 1, 1, tzinfo=UTC)

    with factory() as session:
        session.add(ScheduledQuery(source="arxiv", query="rag", max_results=1, interval_hours=24))
        session.commit()

    def failing_after_job() -> None:
        raise RuntimeError("index rebuild failed")

    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    first = run_due_schedules(
        session_factory=factory,
        job_runner=runner,
        adapter_resolver=lambda source: adapter,
        data_dir=tmp_path,
        clock=lambda: now,
        after_job=failing_after_job,
    )
    second = run_due_schedules(
        session_factory=factory,
        job_runner=runner,
        adapter_resolver=lambda source: adapter,
        data_dir=tmp_path,
        clock=lambda: now + timedelta(hours=1),
        after_job=failing_after_job,
    )

    with factory() as session:
        schedule = session.scalar(select(ScheduledQuery))

    assert [job.status for job in first] == ["completed"]
    assert schedule is not None
    assert schedule.last_run_at is not None
    assert schedule.last_run_at.replace(tzinfo=UTC) == now
    assert second == []
    assert adapter.searches == [("rag", 1)]


def test_run_due_schedules_processes_papers_and_rebuilds_vectors(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = SchedulerAdapter()
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
        ),
        session_factory=factory,
        embedder=SchedulerEmbedder(),
        general_embedder=SchedulerEmbedder(),
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        source_adapters={"arxiv": adapter},
    )
    with factory() as session:
        session.add(ScheduledQuery(source="arxiv", query="rag", max_results=1, interval_hours=24))
        session.commit()

    jobs = run_due_schedules(
        session_factory=factory,
        job_runner=state.job_runner,
        adapter_resolver=state.adapter_for,
        data_dir=tmp_path,
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        process_paper=process_paper_callback(state),
        after_job=lambda: rebuild_ingestion_indexes(state),
    )

    with factory() as session:
        chunks = session.scalars(select(Chunk)).all()

    assert [job.status for job in jobs] == ["completed"]
    assert len(chunks) == 1
    assert state.index_manager.namespaces["chunks"].index.count == 1
    assert state.index_manager.namespaces["papers"].index.count == 1


def test_run_due_schedules_skips_disabled_schedules(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = SchedulerAdapter()
    with factory() as session:
        session.add(
            ScheduledQuery(
                source="arxiv",
                query="rag",
                max_results=1,
                interval_hours=24,
                enabled=False,
            )
        )
        session.commit()

    jobs = run_due_schedules(
        session_factory=factory,
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        adapter_resolver=lambda source: adapter,
        data_dir=tmp_path,
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert jobs == []
    assert adapter.searches == []


async def test_scheduler_run_forever_keeps_event_loop_responsive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    finished = threading.Event()
    ticks = 0

    def slow_run_due_schedules(**kwargs: object) -> list[object]:
        del kwargs
        started.set()
        time.sleep(0.2)
        finished.set()
        return []

    async def ticker() -> None:
        nonlocal ticks
        while not finished.is_set():
            await asyncio.sleep(0.01)
            ticks += 1

    monkeypatch.setattr(scheduler_module, "run_due_schedules", slow_run_due_schedules)
    scheduler = scheduler_module.IngestionScheduler(
        session_factory=session_factory(),
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        adapter_resolver=lambda source: SchedulerAdapter(),
        data_dir=tmp_path,
        interval_seconds=60,
    )

    task = asyncio.create_task(scheduler.run_forever())
    ticker_task = asyncio.create_task(ticker())
    try:
        while not started.is_set():
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        assert ticks > 0
        assert not finished.is_set()
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        ticker_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ticker_task
        assert await asyncio.to_thread(finished.wait, 1.0)


async def test_scheduler_run_forever_cancels_promptly_between_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passes = 0
    sleep_started = asyncio.Event()

    def fast_run_due_schedules(**kwargs: object) -> list[object]:
        nonlocal passes
        del kwargs
        passes += 1
        return []

    async def sleep_until_cancelled(_seconds: float) -> None:
        sleep_started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(scheduler_module, "run_due_schedules", fast_run_due_schedules)
    scheduler = scheduler_module.IngestionScheduler(
        session_factory=session_factory(),
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        adapter_resolver=lambda source: SchedulerAdapter(),
        data_dir=tmp_path,
        interval_seconds=60,
        sleep=sleep_until_cancelled,
    )

    task = asyncio.create_task(scheduler.run_forever())
    await asyncio.wait_for(sleep_started.wait(), timeout=1)
    started_at = time.monotonic()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=0.2)

    assert time.monotonic() - started_at < 0.2
    assert passes == 1


async def test_scheduler_run_forever_survives_due_schedules_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    sleep_calls = 0
    sleep_event = asyncio.Event()

    def flaky_run_due_schedules(**kwargs: object) -> list[object]:
        nonlocal calls
        del kwargs
        calls += 1
        raise OperationalError("select", {}, Exception("database is locked"))

    async def counting_sleep(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        sleep_event.set()

    monkeypatch.setattr(scheduler_module, "run_due_schedules", flaky_run_due_schedules)
    scheduler = scheduler_module.IngestionScheduler(
        session_factory=session_factory(),
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        adapter_resolver=lambda source: SchedulerAdapter(),
        data_dir=tmp_path,
        interval_seconds=60,
        sleep=counting_sleep,
    )

    task = asyncio.create_task(scheduler.run_forever())
    await asyncio.wait_for(sleep_event.wait(), timeout=1)
    assert not task.done()
    assert calls >= 1
    assert sleep_calls >= 1

    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
