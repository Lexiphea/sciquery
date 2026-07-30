from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TypeVar

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from sciquery.ingestion.alerts import PostFn, emit_ingestion_alert
from sciquery.ingestion.base import (
    MAX_SOURCE_PDF_BYTES,
    BaseSourceAdapter,
    SourcePdfError,
    validate_pdf_file,
)
from sciquery.ingestion.dedup import find_duplicate
from sciquery.ingestion.store import upsert_paper
from sciquery.models import IngestionJob, Paper
from sciquery.schemas import PaperMetadata
from sciquery.storage import BlobStore, LocalBlobStore

T = TypeVar("T")
PaperProcessor = Callable[[PaperMetadata, Path | None, str | None], None]

# Failure codes (see 05-document-ingestion/FAILURE-TAXONOMY.md).
FAILURE_RATE_LIMIT = "arxiv_rate_limit_5xx"
FAILURE_NOT_FOUND = "arxiv_404_withdrawn"
FAILURE_NETWORK = "network_error"
FAILURE_DISCOVERY = "discovery_failed"
FAILURE_INTERRUPTED = "interrupted"
FAILURE_NO_PAPERS = "no_papers_processed"

# Codes whose jobs may be retried; everything else quarantines on failure.
# FAILURE_NO_PAPERS is retryable to match ``_finalize`` (which marks a
# no-papers-processed job ``retry_eligible``): the empty outcome is often
# transient (rate limits or processing hiccups during a run) and resuming from
# the persisted cursor is cheap.
_RETRYABLE_CODES = frozenset(
    {FAILURE_RATE_LIMIT, FAILURE_NETWORK, FAILURE_INTERRUPTED, FAILURE_NO_PAPERS}
)

# Default staleness window for the stale-job sweep. Must comfortably exceed a
# full download run so a healthy long-running job is never swept on restart;
# operators tune it via ``ingestion_stale_job_seconds`` (default 12 hours).
_DEFAULT_STALE_JOB_SECONDS = 12 * 60 * 60


@dataclass
class _PageProgress:
    """Counter/error deltas accumulated while processing one batch of papers.

    Applied to the job in a single commit (see :meth:`_apply_progress`) so a
    crash mid-page leaves nothing counted and the page re-runs cleanly.
    """

    downloaded: int = 0
    processed: int = 0
    failed: int = 0
    failure_code: str | None = None
    errors: list[str] = field(default_factory=list)


class SharedRateLimiter:
    """Process-wide token holder so concurrent runners share one request budget.

    Only the last-request timestamp and its lock live here; the interval, clock
    and sleep are supplied per call so a single shared limiter serves runners
    that inject test clocks. arXiv's legacy interfaces require a single global
    limiter, not a per-instance one.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._last_request_at: float | None = None

    def acquire(
        self,
        min_interval: float,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        if min_interval <= 0:
            return
        with self._lock:
            now = clock()
            if self._last_request_at is not None:
                wait_for = min_interval - (now - self._last_request_at)
                if wait_for > 0:
                    sleep(wait_for)
                    now = clock()
            self._last_request_at = now

    def reset(self) -> None:
        with self._lock:
            self._last_request_at = None


_DEFAULT_RATE_LIMITER = SharedRateLimiter()


def default_rate_limiter() -> SharedRateLimiter:
    return _DEFAULT_RATE_LIMITER


def reset_default_rate_limiter() -> None:
    """Clear the process-wide limiter budget (used by tests)."""
    _DEFAULT_RATE_LIMITER.reset()


class IngestionJobRunner:
    def __init__(
        self,
        requests_per_second: float | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        max_attempts: int = 4,
        retry_wait_multiplier: float = 1,
        retry_wait_min: float = 1,
        retry_wait_max: float = 4,
        alert_webhook_url: str | None = None,
        alert_failure_rate_threshold: float = 0.5,
        alert_post: PostFn | None = None,
        min_request_interval_seconds: float | None = None,
        rate_limiter: SharedRateLimiter | None = None,
        max_pdf_bytes: int = MAX_SOURCE_PDF_BYTES,
        stale_job_seconds: int = _DEFAULT_STALE_JOB_SECONDS,
    ) -> None:
        self.min_request_interval_seconds = _resolve_interval(
            min_request_interval_seconds, requests_per_second
        )
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.max_attempts = max_attempts
        self.retry_wait_multiplier = retry_wait_multiplier
        self.retry_wait_min = retry_wait_min
        self.retry_wait_max = retry_wait_max
        self.alert_webhook_url = alert_webhook_url
        self.alert_failure_rate_threshold = alert_failure_rate_threshold
        self.alert_post = alert_post or httpx.post
        self.max_pdf_bytes = max_pdf_bytes
        self.stale_job_seconds = stale_job_seconds
        self._rate_limiter = rate_limiter or default_rate_limiter()

    def run_job(
        self,
        source_adapter: BaseSourceAdapter,
        query: str,
        max_results: int,
        session_factory: Callable[[], Session],
        data_dir: Path | str,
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
                attempt=0,
                cursor=0,
                retry_eligible=False,
                quarantined=False,
            )
            session.add(job)
            session.commit()
            job_id = job.job_id
        return self._run_existing_job(
            source_adapter,
            job_id,
            session_factory,
            Path(data_dir),
            process_paper=process_paper,
        )

    def reprocess_failed(
        self,
        job_id: str,
        source_adapter: BaseSourceAdapter,
        session_factory: Callable[[], Session],
        data_dir: Path | str,
        process_paper: PaperProcessor | None = None,
    ) -> IngestionJob:
        return self._run_existing_job(
            source_adapter,
            job_id,
            session_factory,
            Path(data_dir),
            process_paper=process_paper,
        )

    def _run_existing_job(
        self,
        source_adapter: BaseSourceAdapter,
        job_id: str,
        session_factory: Callable[[], Session],
        data_dir: Path,
        process_paper: PaperProcessor | None = None,
    ) -> IngestionJob:
        paginated = getattr(source_adapter, "supports_pagination", False)
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            params = job.params or {}
            query = str(params.get("query", ""))
            max_results = int(params.get("max_results", 20))
            self._mark_running(session, job, paginated=paginated)

        try:
            if paginated:
                self._discover_and_process_pages(
                    source_adapter,
                    job_id,
                    query,
                    max_results,
                    session_factory,
                    data_dir,
                    process_paper,
                )
            else:
                papers = self._retry(lambda: source_adapter.search(query, max_results))
                progress = self._process_papers(
                    papers, source_adapter, job_id, session_factory, data_dir, process_paper
                )
                with session_factory() as session:
                    job = session.get(IngestionJob, job_id)
                    if job is None:
                        raise ValueError(f"Unknown ingestion job: {job_id}")
                    job.stage = "acquisition"
                    self._apply_progress(job, progress, discovered=len(papers))
                    session.commit()
        except Exception as exc:
            return self._fail_job(session_factory, job_id, f"discovery failed: {exc}", exc)

        return self._finalize(session_factory, job_id)

    def _discover_and_process_pages(
        self,
        source_adapter: BaseSourceAdapter,
        job_id: str,
        query: str,
        max_results: int,
        session_factory: Callable[[], Session],
        data_dir: Path,
        process_paper: PaperProcessor | None,
    ) -> None:
        """Page through a source, advancing the persisted cursor only after each
        page is durably processed, so a crashed job resumes without duplicates.

        A page's discovered/downloaded/processed/failed counts are committed in
        the *same* transaction that advances the cursor, so a crash mid-page
        commits neither: the page re-runs on resume without double-counting."""
        page_size = max(1, int(getattr(source_adapter, "page_size", 100)))
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            start = int(job.cursor or 0)

        while start < max_results:
            batch = min(page_size, max_results - start)
            page = self._retry(
                lambda start=start, batch=batch: source_adapter.fetch_page(query, start, batch)
            )
            if not page:
                break
            progress = self._process_papers(
                page, source_adapter, job_id, session_factory, data_dir, process_paper
            )
            start += len(page)
            with session_factory() as session:
                job = session.get(IngestionJob, job_id)
                if job is None:
                    raise ValueError(f"Unknown ingestion job: {job_id}")
                job.stage = "acquisition"
                self._apply_progress(job, progress, discovered=len(page), cursor=start)
                session.commit()
            if len(page) < batch:
                break

    def _process_papers(
        self,
        papers: list[PaperMetadata],
        source_adapter: BaseSourceAdapter,
        job_id: str,
        session_factory: Callable[[], Session],
        data_dir: Path,
        process_paper: PaperProcessor | None,
    ) -> _PageProgress:
        """Process a batch of papers, accumulating counter/error deltas.

        Paper metadata/PDF rows are upserted immediately (idempotent), but job
        counters and errors are only accumulated into the returned progress; the
        caller commits them atomically with the cursor advance so a re-run of the
        page does not double-count.
        """
        progress = _PageProgress()
        blob_store = LocalBlobStore(data_dir / "blobs")
        for meta in papers:
            try:
                self._store_metadata(session_factory, meta)
            except Exception as exc:
                progress.failed += 1
                code = getattr(exc, "failure_code", None)
                if code:
                    progress.failure_code = code
                progress.errors.append(f"{meta.title}: {exc}")
                continue

            # A missing/unfetchable/invalid PDF does not invalidate metadata that
            # is already stored, so PDF errors are logged but do not count as a
            # paper failure or block metadata-only processing.
            pdf_path: Path | None = None
            pdf_hash: str | None = None
            try:
                cached_pdf = self._cached_pdf(session_factory, meta, blob_store)
                if cached_pdf is not None:
                    pdf_path, pdf_hash = cached_pdf
                else:
                    with TemporaryDirectory(prefix="sciquery-pdf-") as temporary_dir:
                        downloaded_path = self._retry(
                            lambda meta=meta: source_adapter.fetch_pdf(meta, Path(temporary_dir))
                        )
                        if downloaded_path:
                            try:
                                validate_pdf_file(downloaded_path, max_bytes=self.max_pdf_bytes)
                                pdf_path, pdf_hash = self._store_pdf(
                                    session_factory,
                                    meta,
                                    downloaded_path,
                                    blob_store,
                                )
                            finally:
                                downloaded_path.unlink(missing_ok=True)
                            progress.downloaded += 1
            except SourcePdfError as exc:
                progress.failure_code = exc.failure_code
                progress.errors.append(f"{meta.title}: pdf rejected ({exc.failure_code}): {exc}")
                pdf_path = None
            except Exception as exc:
                pdf_path = None
                progress.errors.append(f"{meta.title}: pdf fetch failed: {exc}")

            try:
                if process_paper is not None:
                    process_paper(meta, pdf_path, pdf_hash)
                progress.processed += 1
            except Exception as exc:
                progress.failed += 1
                code = getattr(exc, "failure_code", None)
                if code:
                    progress.failure_code = code
                progress.errors.append(f"{meta.title}: {exc}")
        return progress

    def _apply_progress(
        self,
        job: IngestionJob,
        progress: _PageProgress,
        *,
        discovered: int | None = None,
        cursor: int | None = None,
    ) -> None:
        """Fold a page's accumulated deltas into the job (caller commits)."""
        if discovered is not None:
            job.papers_discovered = int(job.papers_discovered or 0) + discovered
        job.papers_downloaded = int(job.papers_downloaded or 0) + progress.downloaded
        job.papers_processed = int(job.papers_processed or 0) + progress.processed
        job.papers_failed = int(job.papers_failed or 0) + progress.failed
        if progress.failure_code:
            job.failure_code = progress.failure_code
        for message in progress.errors:
            self._append_error(job, message)
        if cursor is not None:
            job.cursor = cursor
        job.heartbeat_at = _now()

    def _finalize(self, session_factory: Callable[[], Session], job_id: str) -> IngestionJob:
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}")
            if job.papers_processed == 0:
                job.status = "failed"
                job.stage = "failed"
                if not job.failure_code:
                    job.failure_code = FAILURE_NO_PAPERS
                    job.retry_eligible = True
            else:
                job.status = "completed"
                job.stage = "completed"
                # Keep any per-paper failure code recorded during the run (e.g. a
                # rejected PDF) so partial failures remain visible; a completed
                # job is not itself retry-eligible.
                job.retry_eligible = False
            job.completed_at = _now()
            session.commit()
            self.alert(job)
            return job

    def _fail_job(
        self,
        session_factory: Callable[[], Session],
        job_id: str,
        message: str,
        exc: Exception,
    ) -> IngestionJob:
        code, retry_eligible = _classify_failure(exc)
        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise ValueError(f"Unknown ingestion job: {job_id}") from exc
            job.status = "failed"
            job.stage = "failed"
            job.failure_code = code
            job.retry_eligible = retry_eligible
            job.quarantined = job.quarantined or not retry_eligible
            job.completed_at = _now()
            self._append_error(job, message)
            session.commit()
            self.alert(job)
            return job

    def _store_metadata(
        self,
        session_factory: Callable[[], Session],
        meta: PaperMetadata,
    ) -> None:
        with session_factory() as session:
            upsert_paper(session, meta)
            session.commit()

    def _store_pdf(
        self,
        session_factory: Callable[[], Session],
        meta: PaperMetadata,
        pdf_path: Path,
        blob_store: BlobStore,
    ) -> tuple[Path, str]:
        pdf_hash = blob_store.put_file(pdf_path)
        with session_factory() as session:
            upsert_paper(session, meta, pdf_hash=pdf_hash)
            session.commit()
        return blob_store.path_for(pdf_hash), pdf_hash

    def _mark_running(self, session: Session, job: IngestionJob, *, paginated: bool) -> None:
        """Begin (or resume) a run and advance the attempt/heartbeat.

        Semantics per run:

        * Paginated jobs resume from the persisted cursor, so accumulated
          counters are preserved and only new pages add to them.
        * Non-paginated jobs have no cursor to honor and re-run from scratch, so
          per-run counters are reset to avoid double-counting a re-run; the
          attempt count still advances and ``error_log`` keeps its history.
        """
        job.status = "running"
        job.stage = "discovery"
        job.started_at = _now()
        job.heartbeat_at = job.started_at
        job.completed_at = None
        job.attempt = int(job.attempt or 0) + 1
        job.failure_code = None
        job.retry_eligible = False
        if not paginated:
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

    def throttle(self) -> None:
        """Wait out the shared source-request interval before a direct call.

        For callers that reach a source adapter themselves rather than through a
        job (the arXiv digest fetch), so they still share this runner's budget,
        clock and sleep instead of opening a second, unmetered channel.
        """
        self._rate_limit()

    def _rate_limit(self) -> None:
        self._rate_limiter.acquire(self.min_request_interval_seconds, self.clock, self.sleep)

    def _append_error(self, job: IngestionJob, message: str) -> None:
        job.error_log = [*(job.error_log or []), message]

    def _cached_pdf(
        self,
        session_factory: Callable[[], Session],
        meta: PaperMetadata,
        blob_store: BlobStore,
    ) -> tuple[Path, str] | None:
        with session_factory() as session:
            paper = find_duplicate(session, meta)
            if paper is None:
                return None
            path = _valid_cached_pdf(paper, blob_store)
            if path is None or paper.pdf_hash is None:
                return None
            return path, paper.pdf_hash

    def alert(self, job: IngestionJob) -> None:
        """Emit the configured operational alert for a terminal job."""
        emit_ingestion_alert(
            job,
            webhook_url=self.alert_webhook_url,
            failure_rate_threshold=self.alert_failure_rate_threshold,
            post=self.alert_post,
        )


def sweep_stale_jobs(
    session_factory: Callable[[], Session],
    stale_after_seconds: int = _DEFAULT_STALE_JOB_SECONDS,
    now: datetime | None = None,
) -> int:
    """Mark jobs stuck in ``running`` past the staleness window as interrupted.

    A crashed worker leaves a job ``running`` forever; a startup sweep flips
    these to ``interrupted`` and marks them retry-eligible so they can resume
    from their persisted cursor. Returns the number of jobs flipped.

    Staleness is measured from ``COALESCE(heartbeat_at, started_at)`` so a job
    that is still making progress (updating its heartbeat each page) is spared,
    and legacy jobs predating the heartbeat column fall back to ``started_at``.
    """
    now = now or _now()
    cutoff = now - timedelta(seconds=stale_after_seconds)
    flipped = 0
    with session_factory() as session:
        jobs = session.scalars(select(IngestionJob).where(IngestionJob.status == "running")).all()
        for job in jobs:
            reference = job.heartbeat_at or job.started_at
            if reference is not None and reference.tzinfo is None:
                reference = reference.replace(tzinfo=UTC)
            if reference is None or reference < cutoff:
                job.status = "interrupted"
                job.stage = "interrupted"
                job.failure_code = FAILURE_INTERRUPTED
                job.retry_eligible = True
                flipped += 1
        session.commit()
    return flipped


def _resolve_interval(
    min_request_interval_seconds: float | None,
    requests_per_second: float | None,
) -> float:
    if min_request_interval_seconds is not None:
        return max(0.0, min_request_interval_seconds)
    if requests_per_second is not None:
        return (1.0 / requests_per_second) if requests_per_second > 0 else 0.0
    # No explicit throttle configured: default to the arXiv-compliant 1-per-3s.
    return 3.0


def _classify_failure(exc: Exception) -> tuple[str, bool]:
    """Map a discovery-stage exception to (failure_code, retry_eligible)."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429 or status >= 500:
            return FAILURE_RATE_LIMIT, True
        if status == 404:
            return FAILURE_NOT_FOUND, False
        if 400 <= status < 500:
            # Other 4xx (e.g. 400/403) are client errors that will not fix
            # themselves on retry; only 429 above is treated as retryable.
            return FAILURE_DISCOVERY, False
    if isinstance(exc, httpx.HTTPError):
        return FAILURE_NETWORK, True
    code = getattr(exc, "failure_code", None)
    if code:
        return code, code in _RETRYABLE_CODES
    return FAILURE_DISCOVERY, False


def _now() -> datetime:
    return datetime.now(UTC)


def _valid_cached_pdf(paper: Paper, blob_store: BlobStore) -> Path | None:
    if not paper.pdf_hash or not blob_store.exists(paper.pdf_hash):
        return None
    return blob_store.path_for(paper.pdf_hash)
