from __future__ import annotations

import builtins
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.api.app import create_app
from sciquery.api.container import AppState
from sciquery.api.routes.ingest import SourceIngestRequest, _compose_source_query
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.errors import ComponentUnavailable
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.jobs import IngestionJobRunner
from sciquery.ingestion.pipeline import run_existing_source_job
from sciquery.models import Base, Chunk, IngestionJob
from sciquery.schemas import PaperMetadata


def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


class QueueAdapter(BaseSourceAdapter):
    source_name = "arxiv"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        del query, max_results
        return [
            PaperMetadata(
                title="Queued RAG Paper",
                abstract="rag retrieval",
                doi="10.1000/queued-rag",
                source="arxiv",
            )
        ]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        return None


class FakeQueue:
    def __init__(self) -> None:
        self.enqueued: list[tuple[Any, tuple[Any, ...]]] = []

    def enqueue(self, fn: Any, *args: Any) -> None:
        self.enqueued.append((fn, args))


class QueueEmbedder(BaseEmbedder):
    model_name = "queue-fake-embedder"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray([len(text), text.lower().count("rag")], dtype=np.float32)


def _state(
    factory: sessionmaker[Session],
    tmp_path: Path,
    *,
    index_dir: str | None = None,
    reranker: Any = None,
    **settings: Any,
) -> AppState:
    return AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=index_dir or str(tmp_path / "index"),
            llm_provider="mock",
            **settings,
        ),
        session_factory=factory,
        embedder=QueueEmbedder(),
        general_embedder=QueueEmbedder(),
        bm25=None,
        tfidf=None,
        reranker=reranker,
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        source_adapters={"arxiv": QueueAdapter()},
    )


def test_ingest_source_enqueues_rq_job_without_redis(tmp_path: Path) -> None:
    factory = session_factory()
    queue = FakeQueue()
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
            task_queue="rq",
        ),
        session_factory=factory,
        source_adapters={"arxiv": QueueAdapter()},
        task_queue_client=queue,
    )
    client = TestClient(create_app(state))

    response = client.post(
        "/ingest/source",
        json={"source": "arxiv", "query": "rag", "max_results": 2},
    )

    assert response.status_code == 200
    job_id = response.json()["job_id"]
    assert queue.enqueued[0][0].__name__ == "run_ingestion_job"
    assert queue.enqueued[0][1] == ("arxiv", job_id)
    with factory() as session:
        job = session.scalar(select(IngestionJob).where(IngestionJob.job_id == job_id))
    assert job is not None
    assert job.status == "pending"


def test_ingest_source_returns_503_when_rq_dependencies_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = session_factory()
    state = _state(factory, tmp_path, task_queue="rq")
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"rq", "redis"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    client = TestClient(create_app(state))

    response = client.post(
        "/ingest/source",
        json={"source": "arxiv", "query": "rag", "max_results": 1},
    )

    assert response.status_code == 503
    assert "RQ task queue is configured" in response.json()["detail"]


def test_rq_worker_processes_papers_and_rebuilds_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = session_factory()
    state = _state(factory, tmp_path)
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="pending",
            params={"query": "rag", "max_results": 1},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    import sciquery.worker as worker

    monkeypatch.setattr(worker, "AppState", lambda: state)
    worker.run_ingestion_job("arxiv", job_id)

    with factory() as session:
        chunks = session.scalars(select(Chunk)).all()
        job = session.get(IngestionJob, job_id)

    assert job is not None
    assert job.status == "completed"
    assert len(chunks) == 1
    assert state.index_manager.namespaces["chunks"].index.count == 1
    assert state.index_manager.namespaces["papers"].index.count == 1


def test_index_rebuild_failure_updates_job_and_delivers_alert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = session_factory()
    state = _state(factory, tmp_path)
    alerts: list[dict[str, Any]] = []
    state.job_runner.alert_webhook_url = "https://alerts.test"
    state.job_runner.alert_post = lambda url, **kwargs: alerts.append(kwargs["json"])
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="pending",
            params={"query": "rag", "max_results": 1},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    import sciquery.ingestion.pipeline as pipeline

    monkeypatch.setattr(
        pipeline,
        "rebuild_ingestion_indexes",
        lambda state: (_ for _ in ()).throw(RuntimeError("index unavailable")),
    )

    with pytest.raises(RuntimeError, match="index unavailable"):
        pipeline.run_existing_source_job(state, state.adapter_for("arxiv"), job_id)

    with factory() as session:
        failed = session.get(IngestionJob, job_id)
        assert failed is not None
        assert failed.status == "failed"
        assert failed.failure_code == "index_rebuild_failed"
        assert failed.retry_eligible is True
        assert failed.error_log is not None
        assert failed.error_log[-1] == "index rebuild failed: index unavailable"
    assert alerts[-1]["job_id"] == job_id
    assert alerts[-1]["failure_code"] == "index_rebuild_failed"


def test_api_state_reloads_indexes_after_worker_rebuild(tmp_path: Path) -> None:
    factory = session_factory()
    index_dir = str(tmp_path / "index")

    # API-side state that materializes its cached indexes/retriever while empty.
    api_state = _state(factory, tmp_path, index_dir=index_dir)
    assert api_state.index_manager.namespaces["chunks"].index.count == 0
    _ = api_state.retriever  # cache the retriever built from the empty indexes

    # A separate worker-process state sharing the same DB and on-disk index dir.
    worker_state = _state(factory, tmp_path / "worker", index_dir=index_dir)
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="pending",
            params={"query": "rag", "max_results": 1},
            error_log=[],
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    run_existing_source_job(worker_state, worker_state.adapter_for("arxiv"), job_id)
    assert worker_state.index_manager.namespaces["chunks"].index.count == 1

    # The API state picks up the worker's persisted indexes on next access.
    assert api_state.retriever is not None
    assert api_state.index_manager.namespaces["chunks"].index.count == 1
    assert api_state.index_manager.namespaces["papers"].index.count == 1


def test_job_status_exposes_observability_fields(tmp_path: Path) -> None:
    factory = session_factory()
    state = _state(factory, tmp_path)
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            params={"query": "rag", "max_results": 1},
            error_log=["boom"],
            papers_discovered=2,
            attempt=1,
            failure_code="network_error",
            retry_eligible=True,
            cursor=1,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id
    client = TestClient(create_app(state))

    body = client.get(f"/jobs/{job_id}").json()

    assert body["stage"] is None
    assert body["attempt"] == 1
    assert body["failure_code"] == "network_error"
    assert body["retry_eligible"] is True
    assert body["cursor"] == 1


def test_retry_route_reenqueues_without_resetting_counters(tmp_path: Path) -> None:
    factory = session_factory()
    queue = FakeQueue()
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
            task_queue="rq",
        ),
        session_factory=factory,
        source_adapters={"arxiv": QueueAdapter()},
        task_queue_client=queue,
    )
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            params={"query": "rag", "max_results": 1},
            error_log=["boom"],
            papers_discovered=3,
            papers_failed=1,
            attempt=2,
            failure_code="network_error",
            retry_eligible=True,
            cursor=2,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id
    client = TestClient(create_app(state))

    response = client.post(f"/jobs/{job_id}/retry")

    assert response.status_code == 200
    assert queue.enqueued[0][1] == ("arxiv", job_id)
    with factory() as session:
        job = session.get(IngestionJob, job_id)
    assert job is not None
    # Retry preserves progress; the worker increments attempt when it starts.
    assert job.status == "pending"
    assert job.papers_discovered == 3
    assert job.papers_failed == 1
    assert job.cursor == 2
    assert job.attempt == 2


def _retry_state(factory: sessionmaker[Session], tmp_path: Path, queue: FakeQueue) -> AppState:
    return AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
            task_queue="rq",
        ),
        session_factory=factory,
        source_adapters={"arxiv": QueueAdapter()},
        task_queue_client=queue,
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "completed", "retry_eligible": True},
        {"status": "failed", "retry_eligible": True, "quarantined": True},
        {"status": "failed", "retry_eligible": False},
        {"status": "running", "retry_eligible": True},
    ],
)
def test_retry_returns_409_for_non_retryable_jobs(tmp_path: Path, fields: dict[str, Any]) -> None:
    factory = session_factory()
    queue = FakeQueue()
    state = _retry_state(factory, tmp_path, queue)
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            params={"query": "rag", "max_results": 1},
            error_log=[],
            **fields,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id
    client = TestClient(create_app(state))

    response = client.post(f"/jobs/{job_id}/retry")

    assert response.status_code == 409
    assert response.json()["code"] == "JOB_NOT_RETRYABLE"
    assert queue.enqueued == []


def test_retry_cas_blocks_concurrent_retry(tmp_path: Path) -> None:
    factory = session_factory()
    queue = FakeQueue()
    with factory() as session:
        job = IngestionJob(
            source="arxiv",
            status="failed",
            params={"query": "rag", "max_results": 1},
            error_log=["boom"],
            retry_eligible=True,
            cursor=1,
        )
        session.add(job)
        session.commit()
        job_id = job.job_id

    def racing_adapter() -> QueueAdapter:
        # Simulate a concurrent retry that flips the job to ``pending`` during
        # adapter resolution, before this request's compare-and-swap runs.
        with factory() as session:
            other = session.get(IngestionJob, job_id)
            assert other is not None
            other.status = "pending"
            session.commit()
        return QueueAdapter()

    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
            task_queue="rq",
        ),
        session_factory=factory,
        source_adapters={"arxiv": racing_adapter},
        task_queue_client=queue,
    )
    client = TestClient(create_app(state))

    response = client.post(f"/jobs/{job_id}/retry")

    # The CAS matched no rows because the status was already flipped: 409, and
    # the job is left as the concurrent winner set it, with nothing enqueued.
    assert response.status_code == 409
    assert response.json()["code"] == "JOB_NOT_RETRYABLE"
    assert queue.enqueued == []
    with factory() as session:
        job = session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == "pending"


def test_worker_main_migrates_before_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sciquery.worker as worker

    factory = session_factory()
    calls: list[str] = []
    fake_state = SimpleNamespace(
        settings=Settings(db_url="sqlite:///:memory:", llm_provider="mock"),
        session_factory=factory,
    )
    monkeypatch.setattr(worker, "AppState", lambda: fake_state)
    monkeypatch.setattr(worker, "init_db", lambda settings: calls.append("init_db"))
    monkeypatch.setattr(worker, "sweep_stale_jobs", lambda sf, secs: calls.append("sweep"))

    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"rq", "redis"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    with pytest.raises(ComponentUnavailable):
        worker.main()

    # Migration runs before the sweep so the sweep never selects an un-migrated
    # (missing-column) schema.
    assert calls == ["init_db", "sweep"]


def test_compose_source_query_parenthesizes_category_group() -> None:
    query = _compose_source_query(
        SourceIngestRequest(source="arxiv", query="rag", categories=["cs.AI", "cs.CL"])
    )
    assert query == "(rag) AND (cat:cs.AI OR cat:cs.CL)"


def test_compose_source_query_rejects_inverted_date_range() -> None:
    with pytest.raises(HTTPException) as excinfo:
        _compose_source_query(
            SourceIngestRequest(
                source="arxiv",
                query="rag",
                date_from=date(2024, 1, 2),
                date_to=date(2024, 1, 1),
            )
        )
    assert excinfo.value.status_code == 422
