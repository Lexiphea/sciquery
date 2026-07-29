from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import sciquery.ingestion.store as store
from sciquery.identifiers import normalize_arxiv, normalize_doi
from sciquery.ingestion import IngestionJobRunner, find_duplicate, upsert_paper
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.jobs import (
    FAILURE_DISCOVERY,
    FAILURE_NOT_FOUND,
    FAILURE_RATE_LIMIT,
    SharedRateLimiter,
    _classify_failure,
    reset_default_rate_limiter,
    sweep_stale_jobs,
)
from sciquery.models import Base, IngestionJob, Paper
from sciquery.schemas import PaperMetadata


class _FakeClock:
    """Deterministic monotonic clock advanced only by sleep calls."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_find_duplicate_uses_priority_order() -> None:
    factory = session_factory()
    with factory() as session:
        doi_paper = Paper(title="DOI", year=2020, doi="10.1/a", doi_key="10.1/a")
        arxiv_paper = Paper(title="Arxiv", year=2020, arxiv_id="1234.5", arxiv_id_key="1234.5")
        hash_paper = Paper(title="Hash", year=2020, pdf_hash="abc")
        title_paper = Paper(title="A Study: of RAG!", year=2024)
        session.add_all([doi_paper, arxiv_paper, hash_paper, title_paper])
        session.commit()

        assert (
            find_duplicate(
                session,
                PaperMetadata(title="x", doi="10.1/a", arxiv_id="1234.5", source="test"),
            )
            == doi_paper
        )
        assert find_duplicate(session, {"arxiv_id": "1234.5"}) == arxiv_paper
        assert find_duplicate(session, {"doi": "HTTPS://DOI.ORG/10.1/A"}) == doi_paper
        assert find_duplicate(session, {"arxiv_id": "1234.5V2"}) == arxiv_paper
        assert find_duplicate(session, {"pdf_hash": "abc"}) == hash_paper
        assert (
            find_duplicate(session, PaperMetadata(title="a study of rag", year=2024)) == title_paper
        )


def test_upsert_preserves_identifier_case_on_new_paper() -> None:
    factory = session_factory()
    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(
                title="Case-preserving identifiers",
                doi="10.5555/Mixed.Case",
                arxiv_id="Math.GT/0309136V2",
            ),
        )
        session.commit()

        assert paper.doi == "10.5555/Mixed.Case"
        assert paper.doi_key == "10.5555/mixed.case"
        assert paper.arxiv_id == "Math.GT/0309136V2"
        assert paper.arxiv_id_key == "math.gt/0309136"


def test_empty_normalized_identifiers_are_absent() -> None:
    assert normalize_doi("doi:") is None
    assert normalize_doi("https://doi.org/") is None
    assert normalize_arxiv("arxiv:") is None


def test_untrusted_arxiv_identifier_is_not_a_duplicate_key() -> None:
    factory = session_factory()
    with factory() as session:
        trusted = upsert_paper(
            session,
            PaperMetadata(title="Trusted", arxiv_id="2501.12345"),
        )
        untrusted = upsert_paper(
            session,
            PaperMetadata(title="Unrelated", arxiv_id="2501.12345"),
            pdf_hash="different-pdf",
            dedupe_identifiers=(None, None),
        )
        session.commit()

        assert untrusted.paper_id != trusted.paper_id
        assert untrusted.arxiv_id == "2501.12345"
        assert untrusted.arxiv_id_key is None


def test_reupload_preserves_unkeyed_existing_identifiers() -> None:
    factory = session_factory()
    with factory() as session:
        existing = Paper(
            title="Existing identifiers",
            doi="10.5555/existing",
            arxiv_id="2501.12345",
            doi_key=None,
            arxiv_id_key=None,
            pdf_hash="same-pdf",
        )
        session.add(existing)
        session.commit()

        reuploaded = upsert_paper(
            session,
            PaperMetadata(title="Re-uploaded"),
            pdf_hash="same-pdf",
            dedupe_identifiers=(None, None),
        )
        session.commit()

        assert reuploaded.paper_id == existing.paper_id
        assert reuploaded.doi == "10.5555/existing"
        assert reuploaded.arxiv_id == "2501.12345"


def test_explicit_identifier_promotes_same_pdf_untrusted_identifier() -> None:
    factory = session_factory()
    with factory() as session:
        first = upsert_paper(
            session,
            PaperMetadata(title="Paper", doi="10.5555/Promote"),
            pdf_hash="same-pdf",
            dedupe_identifiers=(None, None),
        )
        promoted = upsert_paper(
            session,
            PaperMetadata(title="Paper", doi="10.5555/Promote"),
            pdf_hash="same-pdf",
            dedupe_identifiers=("10.5555/Promote", None),
        )
        session.commit()

        assert promoted.paper_id == first.paper_id
        assert promoted.doi == "10.5555/Promote"
        assert promoted.doi_key == "10.5555/promote"


def test_upsert_paper_inserts_then_updates_duplicate(tmp_path: Path) -> None:
    factory = session_factory()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"pdf bytes")
    with factory() as session:
        first = upsert_paper(
            session,
            PaperMetadata(title="Original", doi="10.1/upsert", source="test"),
        )
        session.commit()
        first_confidence = first.metadata_confidence
        second = upsert_paper(
            session,
            PaperMetadata(
                title="Updated",
                abstract="Now with abstract",
                authors=["Ada"],
                doi="10.1/upsert",
                year=2024,
                source="test",
            ),
            pdf_hash=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        )
        session.commit()

        assert first.paper_id == second.paper_id
        assert second.title == "Updated"
        assert second.abstract == "Now with abstract"
        assert second.authors == ["Ada"]
        assert second.pdf_hash is not None
        assert second.metadata_confidence is not None
        assert first_confidence is not None
        assert second.metadata_confidence > first_confidence


def test_upsert_paper_recovers_from_unique_doi_insert_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'race.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    real_find_duplicate = store.find_duplicate
    race_inserted = False

    def racing_find_duplicate(
        session: Session, metadata: PaperMetadata | Mapping[str, Any]
    ) -> Paper | None:
        nonlocal race_inserted
        duplicate = real_find_duplicate(session, metadata)
        if duplicate is None and not race_inserted:
            race_inserted = True
            with factory() as other:
                other.add(Paper(title="Race winner", doi="10.1/race", doi_key="10.1/race"))
                other.commit()
        return duplicate

    monkeypatch.setattr(store, "find_duplicate", racing_find_duplicate)

    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(
                title="Recovered update",
                abstract="Updated after conflict",
                doi="10.1/race",
                source="test",
            ),
        )
        session.commit()

    with factory() as session:
        papers = session.scalars(select(Paper).where(Paper.doi == "10.1/race")).all()

    assert race_inserted is True
    assert len(papers) == 1
    assert paper.paper_id == papers[0].paper_id
    assert papers[0].title == "Recovered update"
    assert papers[0].abstract == "Updated after conflict"


class RetryAdapter(BaseSourceAdapter):
    source_name = "retry"

    def __init__(self) -> None:
        self.fetch_calls = 0

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [PaperMetadata(title="Retry Paper", doi="10.1/retry", source="retry")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        self.fetch_calls += 1
        if self.fetch_calls == 1:
            raise httpx.TransportError("temporary")
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "retry.pdf"
        path.write_bytes(b"%PDF-1.4 minimal")
        return path


def test_job_runner_happy_path_retries_http_errors(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = RetryAdapter()
    sleeps: list[float] = []
    runner = IngestionJobRunner(requests_per_second=0, sleep=sleeps.append)

    job = runner.run_job(adapter, "rag", 1, factory, tmp_path)

    with factory() as session:
        stored_job = session.get(IngestionJob, job.job_id)
        paper = session.scalar(select(Paper).where(Paper.doi == "10.1/retry"))

    assert stored_job is not None
    assert stored_job.status == "completed"
    assert stored_job.papers_discovered == 1
    assert stored_job.papers_processed == 1
    assert stored_job.papers_downloaded == 1
    assert stored_job.papers_failed == 0
    assert adapter.fetch_calls == 2
    assert sleeps
    assert paper is not None
    assert paper.pdf_hash is not None
    assert (tmp_path / "blobs" / f"{paper.pdf_hash}.pdf").is_file()


def test_job_runner_invokes_processor_for_pdf_and_metadata_only(tmp_path: Path) -> None:
    class MixedAdapter(BaseSourceAdapter):
        source_name = "mixed"

        def search(self, query: str, max_results: int) -> list[PaperMetadata]:
            return [
                PaperMetadata(title="With PDF", doi="10.1/pdf", source="mixed"),
                PaperMetadata(title="No PDF", doi="10.1/no-pdf", source="mixed"),
            ]

        def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
            if meta.doi == "10.1/no-pdf":
                return None
            dest_dir.mkdir(parents=True, exist_ok=True)
            path = dest_dir / "with-pdf.pdf"
            path.write_bytes(b"%PDF-1.4 minimal")
            return path

    factory = session_factory()
    processed: list[tuple[str, Path | None, str | None]] = []
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)

    runner.run_job(
        MixedAdapter(),
        "rag",
        2,
        factory,
        tmp_path,
        process_paper=lambda meta, pdf_path, pdf_hash: processed.append(
            (meta.title, pdf_path, pdf_hash)
        ),
    )

    assert processed[0][0] == "With PDF"
    assert processed[0][1] is not None
    assert processed[0][1].parent == tmp_path / "blobs"
    assert processed[0][1].is_file()
    assert processed[0][2] == processed[0][1].stem
    assert processed[1] == ("No PDF", None, None)


class FailingThenPassingAdapter(BaseSourceAdapter):
    source_name = "fail_then_pass"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [PaperMetadata(title="Failure Paper", doi="10.1/fail", source="fail_then_pass")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "ok.pdf"
        path.write_bytes(b"%PDF-1.4 minimal")
        return path


def test_job_runner_logs_failures_and_reprocesses(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    attempts = {"count": 0}

    def flaky_process(
        meta: PaperMetadata,
        pdf_path: Path | None,
        pdf_hash: str | None,
    ) -> None:
        del meta, pdf_path, pdf_hash
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("processing failed")

    failed = runner.run_job(
        FailingThenPassingAdapter(),
        "rag",
        1,
        factory,
        tmp_path,
        process_paper=flaky_process,
    )

    assert failed.status == "failed"
    assert failed.attempt == 1
    assert failed.papers_processed == 0
    assert failed.papers_failed == 1
    assert failed.error_log and "Failure Paper" in failed.error_log[0]

    completed = runner.reprocess_failed(
        failed.job_id,
        FailingThenPassingAdapter(),
        factory,
        tmp_path,
        process_paper=flaky_process,
    )

    assert completed.status == "completed"
    # A non-paginated retry re-runs from scratch: per-run counters reset at the
    # start of the attempt (only the attempt count carries over), so the prior
    # transient failure is not double-counted in the final tally.
    assert completed.attempt == 2
    assert completed.papers_processed == 1
    assert completed.papers_failed == 0
    # The PDF was cached during the first attempt, so this run serves it from
    # cache and downloads nothing new (per-run download count is 0).
    assert completed.papers_downloaded == 0
    assert completed.failure_code is None


class PdfFetchFailsAdapter(BaseSourceAdapter):
    source_name = "pdf_fetch_fails"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [
            PaperMetadata(title="No PDF Paper", doi="10.1/no-pdf-fetch", source="pdf_fetch_fails")
        ]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        raise RuntimeError("upstream PDF host unreachable")


def test_job_runner_treats_pdf_fetch_failure_as_partial_not_job_failure(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)

    job = runner.run_job(PdfFetchFailsAdapter(), "rag", 1, factory, tmp_path)

    with factory() as session:
        paper = session.scalar(select(Paper).where(Paper.doi == "10.1/no-pdf-fetch"))

    assert paper is not None, "metadata should be stored even though the PDF fetch failed"
    assert job.status == "completed"
    assert job.papers_processed == 1
    assert job.papers_downloaded == 0
    assert job.papers_failed == 0
    assert job.error_log and "PDF host unreachable" in job.error_log[0]


def test_runner_marks_discovery_failure(tmp_path: Path) -> None:
    class DiscoveryFailureAdapter(BaseSourceAdapter):
        source_name = "broken"

        def search(self, query: str, max_results: int) -> list[PaperMetadata]:
            raise RuntimeError("bad query")

        def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
            pytest.fail("fetch should not be called")

    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)

    job = runner.run_job(DiscoveryFailureAdapter(), "rag", 1, factory, tmp_path)

    assert job.status == "failed"
    assert job.error_log and "discovery failed" in job.error_log[0]


def test_retry_uses_spec_waits() -> None:
    calls = 0
    sleeps: list[float] = []
    runner = IngestionJobRunner(requests_per_second=0, sleep=sleeps.append)

    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 4:
            raise httpx.TransportError("temporary")
        return "ok"

    assert runner._retry(flaky) == "ok"
    assert calls == 4
    assert sleeps == [1.0, 2.0, 4.0]


class CachedPdfAdapter(BaseSourceAdapter):
    source_name = "cache"

    def __init__(self) -> None:
        self.fetch_calls = 0

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [PaperMetadata(title="Cached Paper", doi="10.1/cache", source="cache")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        self.fetch_calls += 1
        if self.fetch_calls > 1:
            pytest.fail("fetch_pdf should not be called for cached PDFs")
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "cached.pdf"
        path.write_bytes(b"%PDF-1.4 cached")
        return path


def test_job_runner_skips_fetch_when_pdf_cache_is_valid(tmp_path: Path) -> None:
    factory = session_factory()
    adapter = CachedPdfAdapter()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)

    first = runner.run_job(adapter, "rag", 1, factory, tmp_path)
    second = runner.run_job(adapter, "rag", 1, factory, tmp_path)

    assert first.status == "completed"
    assert first.papers_downloaded == 1
    assert second.status == "completed"
    assert second.papers_downloaded == 0
    assert adapter.fetch_calls == 1


def test_default_throttle_interval_is_arxiv_compliant() -> None:
    # A runner with no throttle configured must default to <= 1 request / 3s.
    assert IngestionJobRunner().min_request_interval_seconds == 3.0


def test_requests_per_second_still_maps_to_interval() -> None:
    assert IngestionJobRunner(requests_per_second=2.0).min_request_interval_seconds == 0.5
    assert IngestionJobRunner(requests_per_second=0).min_request_interval_seconds == 0.0


def test_rate_limiter_budget_is_shared_across_runner_instances() -> None:
    clock = _FakeClock()
    limiter = SharedRateLimiter()
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.sleep(seconds)

    runner_a = IngestionJobRunner(
        min_request_interval_seconds=3.0, clock=clock, sleep=sleep, rate_limiter=limiter
    )
    runner_b = IngestionJobRunner(
        min_request_interval_seconds=3.0, clock=clock, sleep=sleep, rate_limiter=limiter
    )

    runner_a._rate_limit()  # first request, no wait
    runner_b._rate_limit()  # different instance, must respect the shared budget

    assert sleeps == [3.0]


def test_default_rate_limiter_is_process_wide() -> None:
    reset_default_rate_limiter()
    clock = _FakeClock()
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.sleep(seconds)

    first = IngestionJobRunner(min_request_interval_seconds=3.0, clock=clock, sleep=sleep)
    second = IngestionJobRunner(min_request_interval_seconds=3.0, clock=clock, sleep=sleep)

    first._rate_limit()
    second._rate_limit()

    assert sleeps == [3.0]
    reset_default_rate_limiter()


class _OversizedPdfAdapter(BaseSourceAdapter):
    source_name = "oversized"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [PaperMetadata(title="Big Paper", doi="10.1/big", source="oversized")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "big.pdf"
        path.write_bytes(b"%PDF-1.4" + b"0" * 4096)
        return path


def test_oversized_source_pdf_is_rejected_with_failure_code(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None, max_pdf_bytes=64)

    job = runner.run_job(_OversizedPdfAdapter(), "rag", 1, factory, tmp_path)

    assert job.failure_code == "oversized_pdf"
    assert job.papers_downloaded == 0
    # Metadata-only processing still completes despite the rejected PDF.
    assert job.papers_processed == 1
    # The rejected PDF is fetched into a disposable directory and is not left
    # behind in the configured data directory.
    assert not (tmp_path / "big.pdf").exists()


class _BadMagicPdfAdapter(BaseSourceAdapter):
    source_name = "bad_magic"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [PaperMetadata(title="Fake Paper", doi="10.1/fake", source="bad_magic")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "fake.pdf"
        path.write_bytes(b"<html>not a pdf</html>")
        return path


def test_bad_magic_source_pdf_is_rejected_with_failure_code(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)

    job = runner.run_job(_BadMagicPdfAdapter(), "rag", 1, factory, tmp_path)

    assert job.failure_code == "invalid_pdf_signature"
    assert job.papers_downloaded == 0
    assert job.papers_processed == 1


def test_sweep_flips_stale_running_jobs_to_interrupted(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    factory = session_factory()
    now = datetime.now(UTC)
    with factory() as session:
        stale = IngestionJob(
            source="arxiv",
            status="running",
            started_at=now - timedelta(seconds=3600),
        )
        fresh = IngestionJob(source="arxiv", status="running", started_at=now)
        session.add_all([stale, fresh])
        session.commit()
        stale_id, fresh_id = stale.job_id, fresh.job_id

    flipped = sweep_stale_jobs(factory, stale_after_seconds=60, now=now)

    assert flipped == 1
    with factory() as session:
        stale = session.get(IngestionJob, stale_id)
        fresh = session.get(IngestionJob, fresh_id)
        assert stale is not None
        assert fresh is not None
        assert stale.status == "interrupted"
        assert stale.failure_code == "interrupted"
        assert stale.retry_eligible is True
        assert fresh.status == "running"


def test_sweep_spares_job_with_fresh_heartbeat() -> None:
    from datetime import UTC, datetime, timedelta

    factory = session_factory()
    now = datetime.now(UTC)
    with factory() as session:
        # started_at is well past the window, but the heartbeat is fresh: the
        # job is still making progress and must not be swept.
        job = IngestionJob(
            source="arxiv",
            status="running",
            started_at=now - timedelta(seconds=3600),
            heartbeat_at=now,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    flipped = sweep_stale_jobs(factory, stale_after_seconds=60, now=now)

    assert flipped == 0
    with factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == "running"


def test_sweep_spares_legacy_job_within_default_window() -> None:
    from datetime import UTC, datetime, timedelta

    factory = session_factory()
    now = datetime.now(UTC)
    with factory() as session:
        # A legacy job (predating the heartbeat column) never writes heartbeat_at.
        # Started an hour ago, it is well inside the raised default window and is
        # spared; a sub-window threshold would still sweep it.
        legacy = IngestionJob(
            source="arxiv",
            status="running",
            started_at=now - timedelta(seconds=3600),
            heartbeat_at=None,
        )
        session.add(legacy)
        session.commit()
        legacy_id = legacy.job_id

    flipped = sweep_stale_jobs(factory, stale_after_seconds=12 * 60 * 60, now=now)

    assert flipped == 0
    with factory() as session:
        legacy = session.get(IngestionJob, legacy_id)
        assert legacy is not None
        assert legacy.status == "running"


class _HeartbeatPagingAdapter(BaseSourceAdapter):
    source_name = "heartbeat_paging"
    supports_pagination = True
    page_size = 1

    def __init__(self) -> None:
        self.fetched_starts: list[int] = []

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:  # pragma: no cover
        raise AssertionError("paginated path should use fetch_page")

    def fetch_page(self, query: str, start: int, page_size: int) -> list[PaperMetadata]:
        self.fetched_starts.append(start)
        if start >= 2:
            return []
        return [PaperMetadata(title=f"HB {start}", doi=f"10.1/hb{start}", source=self.source_name)]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        return None


def test_processing_updates_heartbeat_and_sweep_spares_it(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    with factory() as session:
        job = IngestionJob(
            source="heartbeat_paging",
            status="pending",
            params={"query": "rag", "max_results": 2},
            error_log=[],
            cursor=0,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    result = runner.reprocess_failed(job_id, _HeartbeatPagingAdapter(), factory, tmp_path)

    assert result.status == "completed"
    assert result.papers_discovered == 2
    assert result.papers_processed == 2
    with factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.heartbeat_at is not None
        assert job.started_at is not None
        assert job.heartbeat_at >= job.started_at


def test_paginated_resume_counters_exact_after_mid_page_crash(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    adapter = _HeartbeatPagingAdapter()
    with factory() as session:
        job = IngestionJob(
            source="heartbeat_paging",
            status="pending",
            params={"query": "rag", "max_results": 3},
            error_log=[],
            cursor=0,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    original_fetch = adapter.fetch_page

    def crashing_fetch(query: str, start: int, page_size: int) -> list[PaperMetadata]:
        if start == 1:
            raise RuntimeError("crash after first page committed")
        return original_fetch(query, start, page_size)

    adapter.fetch_page = crashing_fetch  # type: ignore[assignment]
    crashed = runner.reprocess_failed(job_id, adapter, factory, tmp_path)
    assert crashed.status == "failed"
    with factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        # First page committed its cursor and its single discovered/processed
        # count; the crashed second page committed nothing.
        assert job.cursor == 1
        assert job.papers_discovered == 1
        assert job.papers_processed == 1

    adapter.fetched_starts.clear()
    adapter.fetch_page = original_fetch  # type: ignore[assignment]
    resumed = runner.reprocess_failed(job_id, adapter, factory, tmp_path)
    assert resumed.status == "completed"
    assert adapter.fetched_starts == [1, 2]
    # No double count: page 0 is not re-processed on resume.
    assert resumed.papers_discovered == 2
    assert resumed.papers_processed == 2
    with factory() as session:
        papers = session.scalars(select(Paper).order_by(Paper.doi)).all()
    dois = [paper.doi for paper in papers]
    assert all(doi is not None for doi in dois)
    assert sorted(doi for doi in dois if doi is not None) == ["10.1/hb0", "10.1/hb1"]


def test_classify_failure_maps_http_status_codes() -> None:
    request = httpx.Request("GET", "http://example.test")

    def status_error(status: int) -> httpx.HTTPStatusError:
        response = httpx.Response(status, request=request)
        return httpx.HTTPStatusError("boom", request=request, response=response)

    assert _classify_failure(status_error(403)) == (FAILURE_DISCOVERY, False)
    assert _classify_failure(status_error(400)) == (FAILURE_DISCOVERY, False)
    assert _classify_failure(status_error(404)) == (FAILURE_NOT_FOUND, False)
    assert _classify_failure(status_error(429)) == (FAILURE_RATE_LIMIT, True)
    assert _classify_failure(status_error(503)) == (FAILURE_RATE_LIMIT, True)
