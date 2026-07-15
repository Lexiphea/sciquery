from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import TypeVar

import httpx
from sqlalchemy.orm import Session
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from sciquery.ingestion.alerts import PostFn, emit_ingestion_alert
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.dedup import find_duplicate
from sciquery.ingestion.store import _sha256, upsert_paper
from sciquery.models import IngestionJob, Paper
from sciquery.schemas import PaperMetadata

T = TypeVar("T")
PaperProcessor = Callable[[PaperMetadata, Path | None], None]


class IngestionJobRunner:
    def __init__(
        self,
        requests_per_second: float = 3.0,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        max_attempts: int = 4,
        retry_wait_multiplier: float = 1,
        retry_wait_min: float = 1,
        retry_wait_max: float = 4,
        alert_webhook_url: str | None = None,
        alert_failure_rate_threshold: float = 0.5,
        alert_post: PostFn | None = None,
    ) -> None:
        self.requests_per_second = requests_per_second
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.max_attempts = max_attempts
        self.retry_wait_multiplier = retry_wait_multiplier
        self.retry_wait_min = retry_wait_min
        self.retry_wait_max = retry_wait_max
        self.alert_webhook_url = alert_webhook_url
        self.alert_failure_rate_threshold = alert_failure_rate_threshold
        self.alert_post = alert_post or httpx.post
        self._last_request_at: float | None = None
        self._rate_limit_lock = Lock()

    def run_job(
        self,
        source_adapter: BaseSourceAdapter,
        query: str,
        max_results: int,
        session_factory: Callable[[], Session],
        pdf_dir: Path | str,
        process_paper: PaperProcessor | None = None,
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
        return self._run_existing_job(
            source_adapter,
            job_id,
            session_factory,
            Path(pdf_dir),
            process_paper=process_paper,
        )

    def reprocess_failed(
        self,
        job_id: str,
        source_adapter: BaseSourceAdapter,
        session_factory: Callable[[], Session],
        pdf_dir: Path | str,
        process_paper: PaperProcessor | None = None,
    ) -> IngestionJob:
        return self._run_existing_job(
            source_adapter,
            job_id,
            session_factory,
            Path(pdf_dir),
            process_paper=process_paper,
        )

    def _run_existing_job(
        self,
        source_adapter: BaseSourceAdapter,
        job_id: str,
        session_factory: Callable[[], Session],
        pdf_dir: Path,
        process_paper: PaperProcessor | None = None,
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
            with session_factory() as session:
                job = session.get(IngestionJob, job_id)
                if job is None:
                    raise ValueError(f"Unknown ingestion job: {job_id}") from exc
                job.status = "failed"
                job.completed_at = _now()
                self._append_error(job, f"discovery failed: {exc}")
                session.commit()
                self._alert(job)
                return job

        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            job.papers_discovered = len(papers)
            session.commit()

        for meta in papers:
            try:
                self._store_metadata(session_factory, meta)
            except Exception as exc:
                self._record_paper_failure(session_factory, job_id, meta.title, exc)
                continue

            # A missing/unfetchable PDF does not invalidate metadata that is
            # already stored, so PDF fetch errors are logged but do not count
            # as a paper failure or block processing.
            pdf_path: Path | None = None
            try:
                cached_pdf = self._cached_pdf_path(session_factory, meta)
                if cached_pdf is not None:
                    pdf_path = cached_pdf
                else:
                    pdf_path = self._retry(
                        lambda meta=meta: source_adapter.fetch_pdf(meta, pdf_dir)
                    )
                    if pdf_path:
                        self._store_pdf(session_factory, meta, pdf_path)
                        self._increment_job(session_factory, job_id, "papers_downloaded")
            except Exception as exc:
                pdf_path = None
                self._append_job_error(
                    session_factory, job_id, f"{meta.title}: pdf fetch failed: {exc}"
                )

            try:
                if process_paper is not None:
                    process_paper(meta, pdf_path)
                self._increment_job(session_factory, job_id, "papers_processed")
            except Exception as exc:
                self._record_paper_failure(session_factory, job_id, meta.title, exc)

        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            job.status = "failed" if job.papers_processed == 0 else "completed"
            job.completed_at = _now()
            session.commit()
            self._alert(job)
            return job

    def _store_metadata(
        self,
        session_factory: Callable[[], Session],
        meta: PaperMetadata,
    ) -> None:
        with session_factory() as session:
            upsert_paper(session, meta)  # type: ignore[arg-type]
            session.commit()

    def _store_pdf(
        self,
        session_factory: Callable[[], Session],
        meta: PaperMetadata,
        pdf_path: Path,
    ) -> None:
        with session_factory() as session:
            upsert_paper(session, meta, pdf_path=pdf_path)  # type: ignore[arg-type]
            session.commit()

    def _increment_job(
        self,
        session_factory: Callable[[], Session],
        job_id: str,
        field: str,
    ) -> None:
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            setattr(job, field, int(getattr(job, field)) + 1)
            session.commit()

    def _record_paper_failure(
        self,
        session_factory: Callable[[], Session],
        job_id: str,
        title: str,
        exc: Exception,
    ) -> None:
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            job.papers_failed += 1
            self._append_error(job, f"{title}: {exc}")
            session.commit()

    def _append_job_error(
        self,
        session_factory: Callable[[], Session],
        job_id: str,
        message: str,
    ) -> None:
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            self._append_error(job, message)
            session.commit()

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
            wait=wait_exponential(
                multiplier=self.retry_wait_multiplier,
                min=self.retry_wait_min,
                max=self.retry_wait_max,
            ),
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
        with self._rate_limit_lock:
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

    def _cached_pdf_path(
        self,
        session_factory: Callable[[], Session],
        meta: PaperMetadata,
    ) -> Path | None:
        with session_factory() as session:
            paper = find_duplicate(session, meta)
            if paper is None:
                return None
            return _valid_cached_pdf(paper)

    def _alert(self, job: IngestionJob) -> None:
        emit_ingestion_alert(
            job,
            webhook_url=self.alert_webhook_url,
            failure_rate_threshold=self.alert_failure_rate_threshold,
            post=self.alert_post,
        )


def _now() -> datetime:
    return datetime.now(UTC)


def _valid_cached_pdf(paper: Paper) -> Path | None:
    if not paper.pdf_path:
        return None
    path = Path(paper.pdf_path)
    if not path.exists():
        return None
    expected_hash = paper.pdf_hash or paper.content_hash
    if expected_hash and _sha256(path) != expected_hash:
        return None
    return path
