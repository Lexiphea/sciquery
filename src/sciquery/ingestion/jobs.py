"""Ingestion job runner."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import httpx
from sqlalchemy.orm import Session
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.dedup import find_duplicate
from sciquery.ingestion.store import upsert_paper
from sciquery.models import IngestionJob

T = TypeVar("T")


class IngestionJobRunner:
    def __init__(
        self,
        requests_per_second: float = 1.0,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        max_attempts: int = 3,
    ) -> None:
        self.requests_per_second = requests_per_second
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.max_attempts = max_attempts
        self._last_request_at: float | None = None

    def run_job(
        self,
        source_adapter: BaseSourceAdapter,
        query: str,
        max_results: int,
        session_factory: Callable[[], Session],
        pdf_dir: Path | str,
    ) -> IngestionJob:
        with session_factory() as session:
            job = IngestionJob(
                source=source_adapter.source_name,
                status="pending",
                params={"query": query, "max_results": max_results},
                error_log=[],
                papers_discovered=0,
                papers_downloaded=0,
                papers_processed=0,
                papers_failed=0,
            )
            session.add(job)
            session.commit()
            job_id = job.job_id
        return self._run_existing_job(source_adapter, job_id, session_factory, Path(pdf_dir))

    def reprocess_failed(
        self,
        job_id: str,
        source_adapter: BaseSourceAdapter,
        session_factory: Callable[[], Session],
        pdf_dir: Path | str,
    ) -> IngestionJob:
        return self._run_existing_job(source_adapter, job_id, session_factory, Path(pdf_dir))

    def _run_existing_job(
        self,
        source_adapter: BaseSourceAdapter,
        job_id: str,
        session_factory: Callable[[], Session],
        pdf_dir: Path,
    ) -> IngestionJob:
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            params = job.params or {}
            query = str(params.get("query", ""))
            max_results = int(params.get("max_results", 20))
            self._mark_running(session, job)
            try:
                papers = self._retry(lambda: source_adapter.search(query, max_results))
            except Exception as exc:
                job.status = "failed"
                job.completed_at = _now()
                self._append_error(job, f"discovery failed: {exc}")
                session.commit()
                return job

            job.papers_discovered = len(papers)
            session.commit()

            for meta in papers:
                try:
                    find_duplicate(session, meta)
                    paper = upsert_paper(session, meta)
                    job.papers_processed += 1
                    session.commit()
                    pdf_path = self._retry(
                        lambda meta=meta: source_adapter.fetch_pdf(meta, pdf_dir)
                    )
                    if pdf_path:
                        upsert_paper(session, meta, pdf_path=pdf_path)
                        job.papers_downloaded += 1
                    session.commit()
                    _ = paper.paper_id
                except Exception as exc:
                    job.papers_failed += 1
                    self._append_error(job, f"{meta.title}: {exc}")
                    session.commit()

            job.status = "completed" if job.papers_failed == 0 else "failed"
            job.completed_at = _now()
            session.commit()
            return job

    def _mark_running(self, session: Session, job: IngestionJob) -> None:
        job.status = "running"
        job.started_at = _now()
        job.completed_at = None
        job.error_log = []
        job.papers_discovered = 0
        job.papers_downloaded = 0
        job.papers_processed = 0
        job.papers_failed = 0
        session.commit()

    def _retry(self, fn: Callable[[], T]) -> T:
        retrying = Retrying(
            retry=retry_if_exception_type(httpx.HTTPError),
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(multiplier=0.1, min=0.1, max=2),
            sleep=self.sleep,
            reraise=True,
        )
        for attempt in retrying:
            with attempt:
                self._rate_limit()
                return fn()
        raise RuntimeError("retry loop exited unexpectedly")

    def _rate_limit(self) -> None:
        if self.requests_per_second <= 0:
            return
        interval = 1 / self.requests_per_second
        now = self.clock()
        if self._last_request_at is not None:
            wait_for = interval - (now - self._last_request_at)
            if wait_for > 0:
                self.sleep(wait_for)
                now = self.clock()
        self._last_request_at = now

    def _append_error(self, job: IngestionJob, message: str) -> None:
        job.error_log = [*(job.error_log or []), message]


def _now() -> datetime:
    return datetime.now(UTC)
