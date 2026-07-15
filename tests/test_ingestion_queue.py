from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.api.app import create_app
from sciquery.api.container import AppState
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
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
    reloaded = api_state.retriever
    assert reloaded is not None
    assert api_state.index_manager.namespaces["chunks"].index.count == 1
    assert api_state.index_manager.namespaces["papers"].index.count == 1
