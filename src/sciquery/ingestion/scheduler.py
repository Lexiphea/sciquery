from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.jobs import IngestionJobRunner, PaperProcessor
from sciquery.models import IngestionJob, ScheduledQuery

SessionFactory = Callable[[], Session]
AdapterResolver = Callable[[str], BaseSourceAdapter]
DatetimeClock = Callable[[], datetime]
AsyncSleep = Callable[[float], Awaitable[None]]

logger = logging.getLogger(__name__)


def run_due_schedules(
    *,
    session_factory: SessionFactory,
    job_runner: IngestionJobRunner,
    adapter_resolver: AdapterResolver,
    data_dir: Path | str,
    clock: DatetimeClock | None = None,
    process_paper: PaperProcessor | None = None,
    after_job: Callable[[], None] | None = None,
) -> list[IngestionJob]:
    now = (clock or _now)()
    due = _due_schedules(session_factory, now)
    jobs: list[IngestionJob] = []
    ran_schedule_ids: list[str] = []
    for schedule in due:
        try:
            adapter = adapter_resolver(schedule.source)
            job = job_runner.run_job(
                adapter,
                schedule.query,
                schedule.max_results,
                session_factory,
                data_dir,
                process_paper=process_paper,
            )
            _mark_schedule_run(session_factory, schedule.id, now)
            jobs.append(job)
            ran_schedule_ids.append(schedule.id)
        except Exception:
            logger.exception("scheduled_ingestion_failed", extra={"schedule_id": schedule.id})
    if ran_schedule_ids and after_job is not None:
        try:
            after_job()
        except Exception:
            logger.exception(
                "scheduled_after_job_failed",
                extra={"schedule_ids": ran_schedule_ids},
            )
    return jobs


class IngestionScheduler:
    def __init__(
        self,
        *,
        session_factory: SessionFactory,
        job_runner: IngestionJobRunner,
        adapter_resolver: AdapterResolver,
        data_dir: Path | str,
        interval_seconds: int = 60,
        clock: DatetimeClock | None = None,
        sleep: AsyncSleep = asyncio.sleep,
        process_paper: PaperProcessor | None = None,
        after_job: Callable[[], None] | None = None,
        digest_runner: Callable[[], None] | None = None,
        digest_interval_seconds: int = 24 * 60 * 60,
    ) -> None:
        self.session_factory = session_factory
        self.job_runner = job_runner
        self.adapter_resolver = adapter_resolver
        self.data_dir = Path(data_dir)
        self.interval_seconds = interval_seconds
        self.clock = clock or _now
        self.sleep = sleep
        self.process_paper = process_paper
        self.after_job = after_job
        # The digest review queue (F15) rides the same loop on its own, much
        # longer, interval. It ingests nothing -- it only refills the queue.
        self.digest_runner = digest_runner
        self.digest_interval_seconds = digest_interval_seconds
        self._digest_last_run: datetime | None = None

    async def run_forever(self) -> None:
        while True:
            try:
                await asyncio.to_thread(
                    run_due_schedules,
                    session_factory=self.session_factory,
                    job_runner=self.job_runner,
                    adapter_resolver=self.adapter_resolver,
                    data_dir=self.data_dir,
                    clock=self.clock,
                    process_paper=self.process_paper,
                    after_job=self.after_job,
                )
            except Exception:
                logger.exception("scheduler_tick_failed")
            await self._maybe_run_digest()
            await self.sleep(self.interval_seconds)

    async def _maybe_run_digest(self) -> None:
        if self.digest_runner is None:
            return
        now = self.clock()
        due_after = timedelta(seconds=self.digest_interval_seconds)
        if self._digest_last_run is not None and _as_utc(self._digest_last_run) > now - due_after:
            return
        # Marked before the run so a failing fetch waits out the interval rather
        # than retrying on every tick.
        self._digest_last_run = now
        try:
            await asyncio.to_thread(self.digest_runner)
        except Exception:
            logger.exception("digest_tick_failed")


def _due_schedules(session_factory: SessionFactory, now: datetime) -> list[ScheduledQuery]:
    with session_factory() as session:
        schedules = session.scalars(
            select(ScheduledQuery)
            .where(ScheduledQuery.enabled.is_(True))
            .order_by(ScheduledQuery.created_at, ScheduledQuery.id)
        ).all()
        return [
            _copy_schedule(schedule)
            for schedule in schedules
            if schedule.last_run_at is None
            or _as_utc(schedule.last_run_at) <= now - timedelta(hours=schedule.interval_hours)
        ]


def _copy_schedule(schedule: ScheduledQuery) -> ScheduledQuery:
    return ScheduledQuery(
        id=schedule.id,
        source=schedule.source,
        query=schedule.query,
        max_results=schedule.max_results,
        interval_hours=schedule.interval_hours,
        last_run_at=schedule.last_run_at,
        enabled=schedule.enabled,
        created_at=schedule.created_at,
    )


def _mark_schedule_run(
    session_factory: SessionFactory,
    schedule_id: str,
    last_run_at: datetime,
) -> None:
    with session_factory() as session:
        schedule = session.get(ScheduledQuery, schedule_id)
        if schedule is None:
            return
        schedule.last_run_at = last_run_at
        session.commit()


def _now() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
