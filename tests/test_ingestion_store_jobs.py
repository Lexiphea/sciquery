from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import sciquery.ingestion.store as store
from sciquery.ingestion import IngestionJobRunner, find_duplicate, upsert_paper
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import Base, IngestionJob, Paper
from sciquery.schemas import PaperMetadata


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
        doi_paper = Paper(title="DOI", year=2020, doi="10.1/a")
        arxiv_paper = Paper(title="Arxiv", year=2020, arxiv_id="1234.5")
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
        assert find_duplicate(session, {"pdf_hash": "abc"}) == hash_paper
        assert (
            find_duplicate(session, PaperMetadata(title="a study of rag", year=2024)) == title_paper
        )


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
            pdf_path=pdf,
        )
        session.commit()

        assert first.paper_id == second.paper_id
        assert second.title == "Updated"
        assert second.abstract == "Now with abstract"
        assert second.authors == ["Ada"]
        assert second.pdf_hash is not None
        assert second.pdf_path == str(pdf)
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

    def racing_find_duplicate(session: Session, metadata: object) -> Paper | None:
        nonlocal race_inserted
        duplicate = real_find_duplicate(session, metadata)
        if duplicate is None and not race_inserted:
            race_inserted = True
            with factory() as other:
                other.add(Paper(title="Race winner", doi="10.1/race"))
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
        path.write_bytes(b"pdf")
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
            path.write_bytes(b"pdf")
            return path

    factory = session_factory()
    processed: list[tuple[str, bool]] = []
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)

    runner.run_job(
        MixedAdapter(),
        "rag",
        2,
        factory,
        tmp_path,
        process_paper=lambda meta, pdf_path: processed.append((meta.title, pdf_path is not None)),
    )

    assert processed == [("With PDF", True), ("No PDF", False)]


class FailingThenPassingAdapter(BaseSourceAdapter):
    source_name = "fail_then_pass"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return [PaperMetadata(title="Failure Paper", doi="10.1/fail", source="fail_then_pass")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / "ok.pdf"
        path.write_bytes(b"pdf")
        return path


def test_job_runner_logs_failures_and_reprocesses(tmp_path: Path) -> None:
    factory = session_factory()
    runner = IngestionJobRunner(requests_per_second=0, sleep=lambda _: None)
    attempts = {"count": 0}

    def flaky_process(meta: PaperMetadata, pdf_path: Path | None) -> None:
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
    assert completed.papers_failed == 0
    # The PDF was already fetched and cached during the first (failed) attempt,
    # so reprocessing reuses the cache and does not count as a new download.
    assert completed.papers_downloaded == 0
    assert completed.error_log == []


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
        path.write_bytes(b"cached pdf")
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
