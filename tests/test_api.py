from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import fitz
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import sciquery.api.container as container_module
from sciquery.api.app import create_app
from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.api.middleware import IdempotencyMiddleware
from sciquery.api.routes.search import RetrieveRequest, SearchApiRequest, _mode
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.embedding.registry import EmbeddingRegistry
from sciquery.errors import SciQueryError
from sciquery.evaluation import generate_citation_pairs
from sciquery.graph import SEMANTICALLY_SIMILAR_TO, NetworkXKnowledgeGraph
from sciquery.index import Bm25Index, IndexManager
from sciquery.ingestion import IngestionJobRunner
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import (
    Base,
    Chunk,
    Citation,
    GraphEdge,
    IdempotencyRecord,
    Paper,
    ParserRun,
    SynthesisJob,
)
from sciquery.parsing.base import CitationContext, ParsedPaper, RawReference, Section
from sciquery.retrieval import Retriever
from sciquery.retrieval.base import RetrievalMode
from sciquery.schemas import PaperMetadata
from sciquery.synthesis import MockLLMProvider

TERMS = ("neural", "retrieval", "citation", "graph", "bayesian", "statistics", "search")
TOKEN_RE = re.compile(r"[a-z0-9]+")


class FakeEmbedder(BaseEmbedder):
    model_name = "fake-api-embedder"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        tokens = TOKEN_RE.findall(text.lower())
        vector = np.asarray([tokens.count(term) for term in TERMS], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            vector[0] = 1.0
            return vector
        return vector / norm


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        self.embed_text_calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.embed_text_calls.append(list(texts))
        return super().embed_texts(texts)


class StubAdapter(BaseSourceAdapter):
    source_name = "arxiv"

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        del query, max_results
        return [PaperMetadata(title="Stub Paper", source="arxiv", doi="10.1/stub")]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        del meta, dest_dir
        return None


@dataclass
class ApiWorld:
    client: TestClient
    state: AppState
    session_factory: sessionmaker[Session]
    tmp_path: Path


@pytest.fixture
def api_world(tmp_path: Path) -> ApiWorld:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    _seed_db(factory)

    settings = Settings(
        db_url="sqlite:///:memory:",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
        llm_provider="mock",
        enable_general_baseline_index=True,
    )
    embedder = FakeEmbedder()
    manager, bm25, graph = _seed_indexes(factory, embedder)
    retriever = Retriever(
        embedder=embedder,
        index_manager=manager,
        bm25=bm25,
        graph=graph,
        metadata_lookup=lambda paper_id: _metadata(factory, paper_id),
        chunk_lookup=lambda chunk_id: _chunk(factory, chunk_id),
        reranker=None,
        overfetch_factor=1,
        max_per_paper=2,
        current_year=2026,
    )
    provider = MockLLMProvider(
        [
            "Neural retrieval improves academic search [S1].",
            "Neural retrieval improves academic search [S1].",
        ]
    )
    state = AppState(
        settings=settings,
        session_factory=factory,
        embedder=embedder,
        general_embedder=embedder,
        index_manager=manager,
        bm25=bm25,
        graph=graph,
        retriever=retriever,
        llm_provider=provider,
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        source_adapters={"arxiv": StubAdapter()},
    )
    return ApiWorld(TestClient(create_app(state)), state, factory, tmp_path)


def test_app_lifespan_initializes_database(tmp_path: Path) -> None:
    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'app.db'}",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
        llm_provider="mock",
    )
    state = AppState(settings=settings)

    with TestClient(create_app(state)):
        pass

    assert "ingestion_jobs" in inspect(state.engine).get_table_names()


def test_health_papers_and_404(api_world: ApiWorld) -> None:
    health = api_world.client.get("/health").json()
    assert health["status"] == "ok"
    assert health["components"]["db"] == "ok"
    assert health["components"]["graph"]["nodes"] == 4

    papers = api_world.client.get("/papers", params={"query": "academic"}).json()
    assert [paper["paper_id"] for paper in papers] == ["p1"]
    assert api_world.client.get("/papers/p1").json()["title"] == "Neural Retrieval"
    assert "version" in api_world.client.get("/papers/p1").json()
    assert "content_hash" in api_world.client.get("/papers/p1").json()
    assert len(api_world.client.get("/papers/p1/chunks").json()) == 2
    assert api_world.client.get("/papers/p1/citations").json()[0]["cited_paper_id"] == "p2"
    assert api_world.client.get("/papers/p1/cited-by").json()[0]["citing_paper_id"] == "p3"
    assert api_world.client.get("/papers/missing").status_code == 404


def test_citations_endpoint_joins_titles_and_reports_resolution(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            Citation(
                citation_id="x-unresolved",
                citing_paper_id="p1",
                cited_paper_id=None,
                raw_reference="Doe et al. A dangling reference. 2019.",
                citation_marker="7",
                resolution_method=None,
            )
        )
        session.commit()

    rows = api_world.client.get("/papers/p1/citations").json()
    by_id = {row["citation_id"]: row for row in rows}

    resolved = by_id["x1"]
    assert resolved["cited_paper_id"] == "p2"
    assert resolved["cited_title"] == "Citation Graphs"
    assert resolved["context_sentence"] == "Neural retrieval cites graph work."
    # snake_case fields the drawer renders are always present, even when null.
    assert "resolution_method" in resolved
    assert "context_paragraph" in resolved
    assert "citation_marker" in resolved

    unresolved = by_id["x-unresolved"]
    assert unresolved["cited_paper_id"] is None
    assert unresolved["cited_title"] is None
    assert unresolved["raw_reference"].startswith("Doe et al.")
    assert unresolved["citation_marker"] == "7"


def test_cited_by_endpoint_returns_incoming_citing_context(api_world: ApiWorld) -> None:
    rows = api_world.client.get("/papers/p1/cited-by").json()
    assert len(rows) == 1
    row = rows[0]
    assert row["citing_paper_id"] == "p3"
    assert row["citing_title"] == "Survey of Retrieval"
    assert row["context_sentence"] == "Survey cites neural retrieval."


def test_citation_endpoints_404_on_unknown_paper(api_world: ApiWorld) -> None:
    assert api_world.client.get("/papers/missing/citations").status_code == 404
    assert api_world.client.get("/papers/missing/cited-by").status_code == 404


def test_citations_endpoint_caps_result_count(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add_all(
            Citation(citing_paper_id="p2", cited_paper_id=None, raw_reference=f"ref {index}")
            for index in range(205)
        )
        session.commit()

    rows = api_world.client.get("/papers/p2/citations").json()
    assert len(rows) == 200


def test_frontend_exposes_citations_view(api_world: ApiWorld) -> None:
    text = api_world.client.get("/").text
    assert text.count("SciQuery") >= 1
    assert '"/citations"' in text
    assert '"/cited-by"' in text
    assert 'id="drawer"' in text


def test_frontend_exposes_pdf_drop_ingestion(api_world: ApiWorld) -> None:
    response = api_world.client.get("/")

    assert response.status_code == 200
    assert 'id="pdf-drop-zone"' in response.text
    assert 'id="pdf-file"' in response.text
    assert 'fetch("/ingest/upload"' in response.text


def test_v1_prefix_aliases_legacy_paths(api_world: ApiWorld) -> None:
    legacy = api_world.client.get("/papers", params={"query": "academic"}).json()
    versioned = api_world.client.get("/v1/papers", params={"query": "academic"}).json()
    assert legacy == versioned == [versioned[0]]
    assert api_world.client.get("/v1/papers/p1").json()["title"] == "Neural Retrieval"

    legacy_search = api_world.client.post(
        "/search", json={"query": "neural retrieval", "top_k": 2}
    ).json()
    versioned_search = api_world.client.post(
        "/v1/search", json={"query": "neural retrieval", "top_k": 2}
    ).json()
    assert legacy_search["results"][0]["paper_id"] == versioned_search["results"][0]["paper_id"]


def test_health_live_ready_split(api_world: ApiWorld) -> None:
    live = api_world.client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert "components" not in live.json()

    ready = api_world.client.get("/health/ready").json()
    assert ready["status"] == "ok"
    assert ready["components"]["db"] == "ok"

    # /health remains as the legacy readiness alias.
    assert api_world.client.get("/health").json()["components"]["db"] == "ok"


def test_error_body_is_problem_shaped_with_stable_code(api_world: ApiWorld) -> None:
    response = api_world.client.get("/papers/missing")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")
    body = response.json()
    assert body["code"] == "NOT_FOUND"
    assert body["status"] == 404
    assert body["detail"] == "Paper not found"
    assert body["retryable"] is False
    assert body["correlation_id"]


def test_correlation_id_is_echoed_from_inbound_header(api_world: ApiWorld) -> None:
    inbound = "test-correlation-123"
    response = api_world.client.get("/papers/missing", headers={"X-Correlation-ID": inbound})
    assert response.headers["X-Correlation-ID"] == inbound
    assert response.json()["correlation_id"] == inbound

    generated = api_world.client.get("/papers/missing")
    assert generated.headers["X-Correlation-ID"]


def test_dependency_unavailable_maps_to_problem_body(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/ingest/source", json={"source": "arxiv", "query": "rag", "max_results": 1}
    )
    # Force the task-queue branch that raises ComponentUnavailable.
    api_world.state.settings.task_queue = "invalid"
    unavailable = api_world.client.post(
        "/ingest/source", json={"source": "arxiv", "query": "rag", "max_results": 1}
    )
    assert response.status_code == 200
    assert unavailable.status_code == 503
    body = unavailable.json()
    assert body["code"] == "DEPENDENCY_UNAVAILABLE"
    assert body["retryable"] is True
    assert body["correlation_id"]


def test_idempotency_key_replays_and_detects_conflict(api_world: ApiWorld) -> None:
    headers = {"Idempotency-Key": "abc-123"}
    payload = {"source": "arxiv", "query": "rag", "max_results": 1}
    first = api_world.client.post("/ingest/source", json=payload, headers=headers).json()
    replay = api_world.client.post("/ingest/source", json=payload, headers=headers).json()
    assert first["job_id"] == replay["job_id"]

    conflict = api_world.client.post(
        "/ingest/source",
        json={"source": "arxiv", "query": "different", "max_results": 1},
        headers=headers,
    )
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "IDEMPOTENCY_CONFLICT"


def test_transient_5xx_is_not_cached_by_idempotency_middleware(api_world: ApiWorld) -> None:
    headers = {"Idempotency-Key": "retry-me"}
    payload = {"source": "arxiv", "query": "rag", "max_results": 1}

    api_world.state.settings.task_queue = "invalid"
    failed = api_world.client.post("/ingest/source", json=payload, headers=headers)
    assert failed.status_code == 503

    # A 5xx must not be replayed: with the dependency healthy again, the same
    # idempotency key + body should re-execute rather than replay the 503.
    api_world.state.settings.task_queue = "background"
    retried = api_world.client.post("/ingest/source", json=payload, headers=headers)
    assert retried.status_code == 200
    assert retried.json()["job_id"]


def _idempotent_echo_app(ttl_seconds: float, max_entries: int) -> tuple[FastAPI, list[int]]:
    app = FastAPI()
    calls: list[int] = []

    @app.post("/echo")
    def echo(payload: dict) -> dict:
        del payload
        calls.append(len(calls) + 1)
        return {"calls": len(calls)}

    app.add_middleware(IdempotencyMiddleware, ttl_seconds=ttl_seconds, max_entries=max_entries)
    return app, calls


def test_idempotency_store_evicts_expired_entries() -> None:
    app, calls = _idempotent_echo_app(ttl_seconds=0, max_entries=10)
    client = TestClient(app)

    first = client.post("/echo", json={"v": 1}, headers={"Idempotency-Key": "k1"})
    assert first.status_code == 200

    # ttl=0 means the cached entry is already expired by the next request, so
    # a same-key request with a *different* body re-executes instead of 409ing.
    second = client.post("/echo", json={"v": 2}, headers={"Idempotency-Key": "k1"})
    assert second.status_code == 200
    assert second.json()["calls"] == 2


def test_idempotency_store_caps_entries_and_drops_oldest() -> None:
    app, calls = _idempotent_echo_app(ttl_seconds=300, max_entries=2)
    client = TestClient(app)

    client.post("/echo", json={"v": 1}, headers={"Idempotency-Key": "k1"})
    client.post("/echo", json={"v": 2}, headers={"Idempotency-Key": "k2"})
    client.post("/echo", json={"v": 3}, headers={"Idempotency-Key": "k3"})

    # max_entries=2 forces k1 (the oldest) out of the store; replaying it with
    # a different body re-executes instead of 409ing on a stale fingerprint.
    replay = client.post("/echo", json={"v": 999}, headers={"Idempotency-Key": "k1"})
    assert replay.status_code == 200
    assert replay.json()["calls"] == 4
    assert len(calls) == 4


def _idempotent_db_app(engine, ttl_seconds: int = 300) -> tuple[FastAPI, object, list[int]]:
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    app = FastAPI()
    calls: list[int] = []
    fail = {"on": False}

    @app.post("/echo")
    def echo(payload: dict) -> dict:
        calls.append(1)
        return {"calls": len(calls), "echo": payload}

    @app.post("/maybe")
    def maybe(payload: dict) -> JSONResponse:
        del payload
        calls.append(1)
        status = 503 if fail["on"] else 200
        return JSONResponse({"calls": len(calls)}, status_code=status)

    app.state.app_state = SimpleNamespace(session_factory=factory)
    app.state.fail = fail
    app.add_middleware(IdempotencyMiddleware, ttl_seconds=ttl_seconds)
    return app, factory, calls


def test_idempotency_db_replay_survives_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "idem.db"
    url = f"sqlite:///{db_path}"

    engine1 = create_engine(url, connect_args={"check_same_thread": False})
    app1, _factory1, calls1 = _idempotent_db_app(engine1)
    first = TestClient(app1).post("/echo", json={"v": 1}, headers={"Idempotency-Key": "k1"})
    assert first.status_code == 200
    assert len(calls1) == 1

    # A fresh app instance sharing the same DB file (i.e. a restart / second
    # worker) replays from the durable record without re-executing the handler.
    engine2 = create_engine(url, connect_args={"check_same_thread": False})
    app2, _factory2, calls2 = _idempotent_db_app(engine2)
    client2 = TestClient(app2)
    replay = client2.post("/echo", json={"v": 1}, headers={"Idempotency-Key": "k1"})
    assert replay.status_code == 200
    assert replay.json() == first.json()
    assert calls2 == []

    conflict = client2.post("/echo", json={"v": 2}, headers={"Idempotency-Key": "k1"})
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "IDEMPOTENCY_CONFLICT"


def test_idempotency_db_ttl_expiry_overwrites(tmp_path: Path) -> None:
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    app, factory, calls = _idempotent_db_app(engine, ttl_seconds=60)
    with factory() as session:
        session.add(
            IdempotencyRecord(
                key="stale",
                method="POST",
                path="/echo",
                body_sha256="deadbeef",
                status_code=200,
                response_body=b'{"stale": true}',
                content_type="application/json",
                created_at=datetime.now(UTC) - timedelta(seconds=120),
            )
        )
        session.commit()

    resp = TestClient(app).post("/echo", json={"fresh": 1}, headers={"Idempotency-Key": "stale"})
    # The record is older than the TTL, so it is treated as absent: the handler
    # re-executes and the fresh response is returned, not the stale body.
    assert resp.status_code == 200
    assert resp.json()["echo"] == {"fresh": 1}
    assert len(calls) == 1


def test_idempotency_db_does_not_store_5xx(tmp_path: Path) -> None:
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    app, _factory, calls = _idempotent_db_app(engine)
    client = TestClient(app)

    app.state.fail["on"] = True
    failed = client.post("/maybe", json={"v": 1}, headers={"Idempotency-Key": "m1"})
    assert failed.status_code == 503

    # A 5xx must not be persisted; with the dependency healthy the same key
    # re-executes rather than replaying the 503.
    app.state.fail["on"] = False
    retried = client.post("/maybe", json={"v": 1}, headers={"Idempotency-Key": "m1"})
    assert retried.status_code == 200
    assert len(calls) == 2


def test_idempotency_db_concurrent_insert_race(monkeypatch, tmp_path: Path) -> None:
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    app, factory, _calls = _idempotent_db_app(engine)
    client = TestClient(app)

    # Force every lookup to miss so the store path always runs, then seed the
    # row the "winning" concurrent request already committed. The insert then
    # loses on the PK and must resolve via the IntegrityError path.
    monkeypatch.setattr(IdempotencyMiddleware, "_db_lookup", lambda *a, **k: None)

    winner_body = b'{"v":1}'
    winner_fp = hashlib.sha256(b"POST /echo\n" + winner_body).hexdigest()
    with factory() as session:
        session.add(
            IdempotencyRecord(
                key="race-replay",
                method="POST",
                path="/echo",
                body_sha256=winner_fp,
                status_code=200,
                response_body=b'{"winner": true}',
                content_type="application/json",
                created_at=datetime.now(UTC),
            )
        )
        session.add(
            IdempotencyRecord(
                key="race-conflict",
                method="POST",
                path="/echo",
                body_sha256="0" * 64,
                status_code=200,
                response_body=b'{"winner": true}',
                content_type="application/json",
                created_at=datetime.now(UTC),
            )
        )
        session.commit()

    headers = {"Idempotency-Key": "race-replay", "Content-Type": "application/json"}
    replay = client.post("/echo", content=winner_body, headers=headers)
    assert replay.status_code == 200
    assert replay.json() == {"winner": True}

    headers = {"Idempotency-Key": "race-conflict", "Content-Type": "application/json"}
    conflict = client.post("/echo", content=b'{"v":9}', headers=headers)
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "IDEMPOTENCY_CONFLICT"


def test_retry_after_header_is_emitted_for_retryable_problem(api_world: ApiWorld) -> None:
    app = api_world.client.app

    @app.get("/_test/retryable")
    def _retryable() -> None:
        raise SciQueryError("DEPENDENCY_UNAVAILABLE", "boom", retry_after_seconds=7)

    response = api_world.client.get("/_test/retryable")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "7"
    assert response.json()["retry_after_seconds"] == 7


def test_method_not_allowed_maps_to_stable_code_and_keeps_allow_header(
    api_world: ApiWorld,
) -> None:
    response = api_world.client.post("/papers")
    assert response.status_code == 405
    body = response.json()
    assert body["code"] == "METHOD_NOT_ALLOWED"
    assert "Allow" in response.headers


def test_frontend_links_sources_and_exposes_ops_views(api_world: ApiWorld) -> None:
    text = api_world.client.get("/").text
    assert "https://arxiv.org/abs/" in text
    assert "https://doi.org/" in text
    assert 'id="job-out"' in text
    assert '/evaluate/corpus-snapshots' in text


def test_search_retrieve_synthesize_and_metrics(api_world: ApiWorld) -> None:
    search = api_world.client.post(
        "/search",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    ).json()
    assert search["results"][0]["paper_id"] == "p1"
    assert search["results"][0]["score_breakdown"]
    assert search["results"][0]["explanation"]

    retrieved = api_world.client.post(
        "/retrieve",
        json={
            "query": "bayesian statistics",
            "retrieval_mode": "baseline_bm25",
            "top_k": 1,
        },
    ).json()
    assert retrieved[0]["paper_id"] == "p4"
    assert "bm25" in retrieved[0]["score_breakdown"]

    synthesized = api_world.client.post(
        "/synthesize",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    ).json()
    assert synthesized["answer"].endswith("[S1].")
    assert synthesized["claims"]
    assert synthesized["sources"][0]["paper_id"] == "p1"
    assert synthesized["hallucination_rate"] == 0.0
    assert synthesized["retrieval_debug"]["retrieval_ms"] >= 0.0
    assert synthesized["retrieval_debug"]["synthesis_ms"] >= 0.0

    metrics = api_world.client.get("/metrics").json()["routes"]
    assert metrics["POST /search"]["requests"] == 1
    assert metrics["POST /synthesize"]["requests"] == 1


def test_query_text_is_hashed_not_logged(
    api_world: ApiWorld,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "very secret query text"
    caplog.clear()
    response = api_world.client.post("/search", json={"query": secret, "top_k": 1})
    assert response.status_code == 200
    assert secret not in caplog.text
    assert any(getattr(record, "query_sha256", None) for record in caplog.records)


def test_chunk_lookup_unknown_id_returns_none(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            Chunk(
                chunk_id="null-embedding",
                paper_id="p1",
                section_name="extra",
                chunk_index=99,
                text="extra chunk",
            )
        )
        session.commit()

    assert api_world.state.chunk_lookup("does-not-exist") is None


def test_neighbors_empty_graph_returns_empty(api_world: ApiWorld) -> None:
    empty_state = AppState(
        settings=api_world.state.settings,
        session_factory=api_world.session_factory,
        graph=NetworkXKnowledgeGraph(),
        retriever=api_world.state.retriever,
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )
    client = TestClient(create_app(empty_state))
    assert client.get("/papers/p1/neighbors").json() == []


def test_upload_rejects_non_pdf_and_accepts_tiny_pdf(api_world: ApiWorld, tmp_path: Path) -> None:
    bad = api_world.client.post(
        "/ingest/upload",
        files={"file": ("bad.txt", b"not a pdf", "text/plain")},
    )
    assert bad.status_code == 422

    pdf_path = tmp_path / "tiny.pdf"
    _write_pdf(pdf_path)
    with pdf_path.open("rb") as handle:
        ok = api_world.client.post(
            "/ingest/upload",
            data={"title": "Uploaded PDF", "authors": "Ada Lovelace"},
            files={"file": ("tiny.pdf", handle.read(), "application/pdf")},
        )
    payload = ok.json()
    assert ok.status_code == 200
    assert payload["paper_id"]
    assert payload["chunks"] >= 1
    assert payload["indexed"] is True
    assert api_world.state.tfidf is not None
    assert api_world.state.tfidf.search("uploaded retrieval paper", k=1)
    assert api_world.state.index_manager.namespaces["general_papers"].index.count > 0
    assert EmbeddingRegistry(api_world.state.settings.index_dir).entries["general_papers"][
        "count"
    ] > 0


def test_upload_skips_reference_resolution_by_default(
    api_world: ApiWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver_calls: list[str] = []

    class FakeResolver:
        def resolve(self, reference: RawReference) -> RawReference:
            resolver_calls.append(reference.raw_text)
            return reference

    def fake_parse(pdf_path: Path, resolver: object | None = None) -> ParsedPaper:
        del pdf_path
        if resolver is not None:
            resolver.resolve(RawReference(raw_text="External Reference"))
        return ParsedPaper(sections=[Section(name="Abstract", text="Uploaded retrieval paper.")])

    monkeypatch.setattr(container_module, "ReferenceResolver", FakeResolver)
    monkeypatch.setattr(container_module, "parse_and_extract", fake_parse)
    pdf_path = tmp_path / "skip-resolution.pdf"
    _write_pdf(pdf_path)

    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            data={"title": "No Upload Resolution"},
            files={"file": ("skip-resolution.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    assert resolver_calls == []


def test_upload_resolves_references_when_enabled(
    api_world: ApiWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver_calls: list[str] = []

    class FakeResolver:
        def resolve(self, reference: RawReference) -> RawReference:
            resolver_calls.append(reference.raw_text)
            return reference

    def fake_parse(pdf_path: Path, resolver: object | None = None) -> ParsedPaper:
        del pdf_path
        if resolver is not None:
            resolver.resolve(RawReference(raw_text="External Reference"))
        return ParsedPaper(sections=[Section(name="Abstract", text="Uploaded retrieval paper.")])

    monkeypatch.setattr(container_module, "ReferenceResolver", FakeResolver)
    monkeypatch.setattr(container_module, "parse_and_extract", fake_parse)
    api_world.state.settings.resolve_references_on_upload = True
    pdf_path = tmp_path / "resolve-references.pdf"
    _write_pdf(pdf_path)

    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            data={"title": "Upload Resolution Enabled"},
            files={"file": ("resolve-references.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    assert resolver_calls == ["External Reference"]


def test_upload_resolves_citation_rebuilds_graph_and_refreshes_retriever(
    api_world: ApiWorld,
    tmp_path: Path,
) -> None:
    parsed = iter(
        [
            ParsedPaper(sections=[Section(name="Abstract", text="Target citation graph paper.")]),
            ParsedPaper(
                sections=[Section(name="Introduction", text="Neural retrieval cites graph work.")],
                references=[
                    RawReference(
                        raw_text="Target citation graph paper. doi:10.999/target",
                        title="Target Citation Graph Paper",
                        venue="GraphConf",
                        year=2024,
                        doi="10.999/target",
                        marker="1",
                        extraction_confidence=0.8,
                    )
                ],
                citation_contexts=[
                    CitationContext(
                        marker="1",
                        sentence="Neural retrieval cites graph work [1].",
                        section_name="Introduction",
                    )
                ],
            ),
        ]
    )
    api_world.state.parser = lambda _path: next(parsed)
    target_pdf = tmp_path / "target.pdf"
    citing_pdf = tmp_path / "citing.pdf"
    _write_pdf(target_pdf, "Target citation graph paper.")
    _write_pdf(citing_pdf, "Neural retrieval cites graph work.")

    with target_pdf.open("rb") as handle:
        target = api_world.client.post(
            "/ingest/upload",
            data={"title": "Target Citation Graph Paper", "year": "2024", "doi": "10.999/target"},
            files={"file": ("target.pdf", handle.read(), "application/pdf")},
        ).json()
    with citing_pdf.open("rb") as handle:
        citing = api_world.client.post(
            "/ingest/upload",
            data={"title": "Citing Neural Retrieval", "year": "2025"},
            files={"file": ("citing.pdf", handle.read(), "application/pdf")},
        ).json()

    neighbors = api_world.client.get(
        f"/papers/{citing['paper_id']}/neighbors",
        params={"edge_types": "CITES"},
    ).json()
    assert [neighbor["paper_id"] for neighbor in neighbors] == [target["paper_id"]]

    with api_world.session_factory() as session:
        citation = session.scalar(
            select(Citation).where(Citation.citing_paper_id == citing["paper_id"])
        )
        pairs = generate_citation_pairs(session)

    assert citation is not None
    assert citation.cited_paper_id == target["paper_id"]
    assert citation.venue == "GraphConf"
    assert citation.resolution_confidence == 0.95
    assert any(pair["relevant_paper_ids"] == [target["paper_id"]] for pair in pairs)
    assert api_world.state.index_status()["papers"]["count"] >= 2
    assert api_world.state.index_status()["citation_contexts"]["count"] >= 1

    refreshed = api_world.client.post(
        "/retrieve",
        json={
            "query": "Target citation graph paper",
            "retrieval_mode": "baseline_bm25",
            "top_k": 1,
        },
    ).json()
    assert refreshed[0]["paper_id"] == target["paper_id"]


def test_reupload_same_pdf_replaces_chunks(api_world: ApiWorld, tmp_path: Path) -> None:
    parsed = ParsedPaper(sections=[Section(name="Abstract", text="Duplicate upload text.")])
    api_world.state.parser = lambda _path: parsed
    pdf_path = tmp_path / "duplicate.pdf"
    _write_pdf(pdf_path, "Duplicate upload text.")

    for _ in range(2):
        with pdf_path.open("rb") as handle:
            response = api_world.client.post(
                "/ingest/upload",
                data={"title": "Duplicate Upload", "doi": "10.999/duplicate"},
                files={"file": ("duplicate.pdf", handle.read(), "application/pdf")},
            )
        assert response.status_code == 200

    with api_world.session_factory() as session:
        paper = session.scalar(select(Paper).where(Paper.doi == "10.999/duplicate"))
        assert paper is not None
        chunks = session.scalars(select(Chunk).where(Chunk.paper_id == paper.paper_id)).all()

    assert len(chunks) == 1


def test_upload_indexes_new_paper_incrementally(api_world: ApiWorld, tmp_path: Path) -> None:
    state = api_world.state
    manager = state.index_manager
    chunks_before = manager.namespaces["chunks"].index.count
    papers_before = manager.namespaces["papers"].index.count
    nodes_before = set(state.graph.graph.nodes)
    token_before = state._read_index_token()

    parsed = ParsedPaper(sections=[Section(name="Abstract", text="Fresh neural retrieval upload.")])
    state.parser = lambda _path: parsed
    pdf_path = tmp_path / "incremental.pdf"
    _write_pdf(pdf_path, "Fresh neural retrieval upload.")
    with pdf_path.open("rb") as handle:
        payload = api_world.client.post(
            "/ingest/upload",
            data={"title": "Fresh Neural Upload", "doi": "10.1/fresh"},
            files={"file": ("incremental.pdf", handle.read(), "application/pdf")},
        ).json()

    new_id = payload["paper_id"]
    assert payload["indexed"] is True
    # Only the new paper's vectors are appended -- no full re-embed of the corpus.
    assert manager.namespaces["chunks"].index.count == chunks_before + payload["chunks"]
    assert manager.namespaces["papers"].index.count == papers_before + 1
    # The graph gains exactly the new paper's node; existing nodes are untouched.
    nodes_after = set(state.graph.graph.nodes)
    assert nodes_after - nodes_before == {new_id}
    assert nodes_before <= nodes_after
    # The generation stamp is bumped so rq-mode API processes reload from disk.
    assert state._read_index_token() != token_before
    assert state._read_index_token() is not None
    # Parser lineage (FR-018): the upload records a ParserRun linked to the paper.
    with state.session_factory() as session:
        runs = session.scalars(select(ParserRun).where(ParserRun.paper_id == new_id)).all()
    assert len(runs) == 1
    assert runs[0].input_sha256 is not None

    # The new paper is retrievable immediately and existing papers still are.
    new_hits = api_world.client.post(
        "/retrieve",
        json={
            "query": "Fresh neural retrieval upload",
            "retrieval_mode": "baseline_bm25",
            "top_k": 5,
        },
    ).json()
    assert new_id in [hit["paper_id"] for hit in new_hits]
    existing_hits = api_world.client.post(
        "/retrieve",
        json={
            "query": "Neural retrieval improves academic search",
            "retrieval_mode": "baseline_bm25",
            "top_k": 5,
        },
    ).json()
    assert "p1" in [hit["paper_id"] for hit in existing_hits]


def test_upload_full_rebuild_fallback_when_incremental_disabled(
    api_world: ApiWorld, tmp_path: Path
) -> None:
    api_world.state.settings.enable_incremental_upload_indexing = False
    parsed = ParsedPaper(
        sections=[Section(name="Abstract", text="Rebuild neural retrieval upload.")]
    )
    api_world.state.parser = lambda _path: parsed
    pdf_path = tmp_path / "rebuild.pdf"
    _write_pdf(pdf_path, "Rebuild neural retrieval upload.")

    with pdf_path.open("rb") as handle:
        payload = api_world.client.post(
            "/ingest/upload",
            data={"title": "Rebuild Neural Upload", "doi": "10.1/rebuild"},
            files={"file": ("rebuild.pdf", handle.read(), "application/pdf")},
        ).json()

    assert payload["indexed"] is True
    assert api_world.state._read_index_token() is not None
    hits = api_world.client.post(
        "/retrieve",
        json={
            "query": "Rebuild neural retrieval upload",
            "retrieval_mode": "baseline_bm25",
            "top_k": 5,
        },
    ).json()
    assert payload["paper_id"] in [hit["paper_id"] for hit in hits]


def test_ingest_source_and_job_status(api_world: ApiWorld) -> None:
    created = api_world.client.post(
        "/ingest/source",
        json={"source": "arxiv", "query": "rag", "max_results": 1},
    ).json()
    status = api_world.client.get(f"/jobs/{created['job_id']}").json()
    assert status["status"] == "completed"
    assert status["papers_processed"] == 1

    with api_world.session_factory() as session:
        paper = session.scalar(select(Paper).where(Paper.doi == "10.1/stub"))
        assert paper is not None
        chunk = session.scalar(select(Chunk).where(Chunk.paper_id == paper.paper_id))

    assert chunk is not None
    assert chunk.section_name == "Metadata"
    assert "Stub Paper" in chunk.text
    assert api_world.state.index_status()["papers"]["count"] >= 1


def test_ingestion_schedule_crud(api_world: ApiWorld) -> None:
    created = api_world.client.post(
        "/ingest/schedules",
        json={"source": "arxiv", "query": "graph rag", "max_results": 2, "interval_hours": 6},
    )

    assert created.status_code == 200
    schedule = created.json()
    assert schedule["source"] == "arxiv"
    assert schedule["query"] == "graph rag"
    assert schedule["interval_hours"] == 6

    listed = api_world.client.get("/ingest/schedules").json()
    assert [item["id"] for item in listed] == [schedule["id"]]

    deleted = api_world.client.delete(f"/ingest/schedules/{schedule['id']}")
    assert deleted.status_code == 200
    assert api_world.client.get("/ingest/schedules").json() == []


def test_search_semantic_only_does_not_expand_graph(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/search",
        json={"query": "neural retrieval", "retrieval_mode": "semantic_only", "top_k": 2},
    ).json()

    assert response["mode"] == "semantic_only"
    assert response["results"]
    assert all("graph" not in item["score_breakdown"] for item in response["results"])


def test_expand_citations_only_downgrades_hybrid_default_mode() -> None:
    assert SearchApiRequest(query="neural retrieval").expand_citations is True
    assert RetrieveRequest(query="neural retrieval").expand_citations is True
    assert _mode(RetrievalMode.hybrid, expand_citations=True) == RetrievalMode.hybrid
    assert (
        _mode(RetrievalMode.hybrid, expand_citations=False)
        == RetrievalMode.ablation_no_graph
    )
    assert (
        _mode(RetrievalMode.graph_expanded, expand_citations=False)
        == RetrievalMode.graph_expanded
    )
    assert (
        _mode(RetrievalMode.citation_only, expand_citations=False)
        == RetrievalMode.citation_only
    )
    assert (
        _mode(RetrievalMode.semantic_only, expand_citations=True)
        == RetrievalMode.semantic_only
    )


def test_co_citing_endpoint(api_world: ApiWorld) -> None:
    response = api_world.client.get("/graph/co-citing", params={"papers": "p1,p2"}).json()

    assert response == [
        {
            "paper_id": "p3",
            "metadata": {
                "paper_id": "p3",
                "title": "Survey of Retrieval",
                "abstract": "Survey citing neural retrieval.",
                "authors": ["Alan"],
                "venue": None,
                "year": 2025,
                "doi": None,
                "arxiv_id": None,
                "external_ids": {},
                "keywords": [],
                "source": "openalex",
                "field_of_study": None,
            },
        }
    ]


def test_rebuild_graph_adds_semantic_edges_from_paper_index(api_world: ApiWorld) -> None:
    api_world.state.settings.semantic_edge_threshold = 0.75

    graph = api_world.state.rebuild_graph()

    assert any(
        attrs.get("edge_type") == SEMANTICALLY_SIMILAR_TO
        for _, _, attrs in graph.graph.edges(data=True)
    )
    with api_world.session_factory() as session:
        assert session.scalar(
            select(GraphEdge).where(GraphEdge.edge_type == SEMANTICALLY_SIMILAR_TO)
        )


def test_semantic_similarity_pairs_reuse_stored_paper_vectors(api_world: ApiWorld) -> None:
    embedder = RecordingEmbedder()
    api_world.state._embedder = embedder

    with api_world.session_factory() as session:
        pairs = api_world.state._semantic_similarity_pairs(session)

    assert pairs
    assert embedder.embed_text_calls == []


def test_semantic_similarity_pairs_embed_only_missing_paper_vectors(api_world: ApiWorld) -> None:
    namespace = api_world.state.index_manager.namespaces["papers"]
    missing_int_id = namespace.entity_to_int.pop("p4")
    namespace.int_to_entity.pop(missing_int_id)
    embedder = RecordingEmbedder()
    api_world.state._embedder = embedder

    with api_world.session_factory() as session:
        pairs = api_world.state._semantic_similarity_pairs(session)

    assert pairs
    assert len(embedder.embed_text_calls) == 1
    assert len(embedder.embed_text_calls[0]) == 1
    assert "Bayesian Statistics" in embedder.embed_text_calls[0][0]


def test_index_registry_mismatch_raises_clear_error(api_world: ApiWorld, tmp_path: Path) -> None:
    api_world.state.index_manager.save_all(tmp_path / "stale-index")
    (tmp_path / "stale-index" / "embedding_registry.json").write_text(
        json.dumps(
            {"chunks": {"model_name": "old-model", "dim": len(TERMS), "version": 1, "count": 4}}
        ),
        encoding="utf-8",
    )
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "stale-index"),
            llm_provider="mock",
            paper_embedding_model="new-model",
        ),
        session_factory=api_world.session_factory,
        embedder=FakeEmbedder(),
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )

    with pytest.raises(ComponentUnavailable, match="old-model"):
        _ = state.index_manager


def test_openai_provider_requires_key_but_compatible_provider_does_not(tmp_path: Path) -> None:
    openai_state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="openai",
            openai_api_key=None,
        )
    )
    compatible_state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="openai-compatible",
            openai_api_key=None,
            openai_base_url="http://localhost:11434/v1",
        )
    )

    with pytest.raises(ComponentUnavailable, match="SCIQUERY_OPENAI_API_KEY"):
        _ = openai_state.llm_provider
    assert compatible_state.llm_provider.model == "gpt-4o-mini"


def test_evaluate_endpoints(api_world: ApiWorld, tmp_path: Path) -> None:
    _write_beir_fixture(tmp_path)
    result = api_world.client.post(
        "/evaluate/retrieval",
        json={
            "benchmark": "beir",
            "dataset_dir": str(tmp_path),
            "mode": "semantic_only",
            "k": 2,
        },
    ).json()
    assert result["benchmark_name"] == tmp_path.name
    assert result["metrics"]["num_queries"] == 1.0
    assert result["metrics"]["recall_at_k"] > 0.0

    citations = api_world.client.post(
        "/evaluate/citations",
        json={
            "predicted": [{"citing_paper_id": "p1", "cited_paper_id": "p2", "year": 2020}],
            "gold": [{"citing_paper_id": "p1", "cited_paper_id": "p2", "year": 2020}],
        },
    ).json()
    assert citations["edge_f1"] == 1.0

    synthesis = api_world.client.post(
        "/evaluate/synthesis",
        json={"results": [{"answer": "Cannot answer.", "claims": [], "sources": []}]},
    ).json()
    assert synthesis["answers_refused"] == 1

    context = api_world.client.post(
        "/evaluate/context-relevance",
        json={
            "records": [
                {
                    "context_sentence": "Neural retrieval improves academic search.",
                    "cited_abstract": "Neural retrieval improves academic search.",
                }
            ]
        },
    ).json()
    assert context["num_pairs"] == 1
    assert context["mean_context_relevance"] == pytest.approx(1.0)

    consistency = api_world.client.post(
        "/evaluate/self-consistency",
        json={"sample_size": 2, "mode": "semantic_only", "k": 2},
    ).json()
    assert consistency["metrics"]["num_queries"] == 2
    assert {"top_1_rate", "top_5_rate", "top_10_rate", "mrr"} <= set(
        consistency["metrics"]
    )


def test_evaluate_citations_rejects_empty_gold(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/citations",
        json={"predicted": [], "gold": []},
    )

    assert response.status_code == 422
    assert "gold citations must not be empty" in response.json()["detail"]


def test_evaluate_context_relevance_rejects_no_valid_pairs(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/context-relevance",
        json={"records": [{"context_sentence": "present", "cited_abstract": ""}]},
    )

    assert response.status_code == 422
    assert "at least one context_sentence and cited_abstract pair" in response.json()["detail"]


def test_evaluate_self_consistency_rejects_zero_usable_papers(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        for paper in session.scalars(select(Paper)).all():
            paper.abstract = None
        session.commit()

    response = api_world.client.post(
        "/evaluate/self-consistency",
        json={"sample_size": 2, "mode": "semantic_only", "k": 2},
    )

    assert response.status_code == 422
    assert "at least one paper with an abstract" in response.json()["detail"]


def _seed_db(factory: sessionmaker[Session]) -> None:
    with factory() as session:
        session.add_all(
            [
                Paper(
                    paper_id="p1",
                    title="Neural Retrieval",
                    abstract="Neural retrieval improves academic search.",
                    authors=["Ada"],
                    year=2024,
                    source="arxiv",
                    external_ids={"beir_id": "beir-neural-retrieval"},
                ),
                Paper(
                    paper_id="p2",
                    title="Citation Graphs",
                    abstract="Citation graph expansion improves discovery.",
                    authors=["Grace"],
                    year=2022,
                    source="crossref",
                ),
                Paper(
                    paper_id="p3",
                    title="Survey of Retrieval",
                    abstract="Survey citing neural retrieval.",
                    authors=["Alan"],
                    year=2025,
                    source="openalex",
                ),
                Paper(
                    paper_id="p4",
                    title="Bayesian Statistics",
                    abstract="Bayesian statistics primer.",
                    authors=["Katherine"],
                    year=2021,
                    source="arxiv",
                ),
            ]
        )
        session.add_all(
            [
                Chunk(
                    chunk_id="c1",
                    paper_id="p1",
                    section_name="abstract",
                    chunk_index=0,
                    text="Neural retrieval improves academic search.",
                    token_count=5,
                ),
                Chunk(
                    chunk_id="c2",
                    paper_id="p1",
                    section_name="methods",
                    chunk_index=1,
                    text="Dense neural retrieval ranks papers.",
                    token_count=5,
                ),
                Chunk(
                    chunk_id="c3",
                    paper_id="p2",
                    section_name="background",
                    chunk_index=0,
                    text="Citation graph expansion improves discovery.",
                    token_count=5,
                ),
                Chunk(
                    chunk_id="c4",
                    paper_id="p4",
                    section_name="primer",
                    chunk_index=0,
                    text="Bayesian statistics primer.",
                    token_count=3,
                ),
            ]
        )
        session.add_all(
            [
                Citation(
                    citation_id="x1",
                    citing_paper_id="p1",
                    cited_paper_id="p2",
                    context_sentence="Neural retrieval cites graph work.",
                    resolution_confidence=0.9,
                ),
                Citation(
                    citation_id="x2",
                    citing_paper_id="p3",
                    cited_paper_id="p1",
                    context_sentence="Survey cites neural retrieval.",
                    resolution_confidence=0.9,
                ),
            ]
        )
        session.commit()


def _seed_indexes(
    factory: sessionmaker[Session],
    embedder: FakeEmbedder,
) -> tuple[IndexManager, Bm25Index, NetworkXKnowledgeGraph]:
    with factory() as session:
        papers = session.query(Paper).order_by(Paper.paper_id).all()
        chunks = session.query(Chunk).order_by(Chunk.chunk_id).all()

    manager = IndexManager(dim=len(TERMS), initial_capacity=8, ef_search=20)
    manager.add_papers(
        [paper.paper_id for paper in papers],
        embedder.embed_texts([f"{paper.title} {paper.abstract}" for paper in papers]),
    )
    manager.add_chunks(
        [chunk.chunk_id for chunk in chunks],
        embedder.embed_texts([chunk.text for chunk in chunks]),
    )

    bm25 = Bm25Index()
    bm25.build([chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks])

    graph = NetworkXKnowledgeGraph()
    for paper in papers:
        graph.add_paper_node(paper.paper_id, title=paper.title, year=paper.year)
    graph.add_citation_edge("p1", "p2")
    graph.add_citation_edge("p3", "p1")
    graph.add_citation_edge("p3", "p2")
    graph.add_semantic_edge("p1", "p3", 0.9)
    return manager, bm25, graph


def _metadata(factory: sessionmaker[Session], paper_id: str) -> dict[str, object] | None:
    with factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            return None
        return {
            "title": paper.title,
            "abstract": paper.abstract,
            "authors": paper.authors or [],
            "year": paper.year,
            "source": paper.source,
        }


def _chunk(factory: sessionmaker[Session], chunk_id: str) -> dict[str, object] | None:
    with factory() as session:
        chunk = session.get(Chunk, chunk_id)
        if chunk is None:
            return None
        return {
            "paper_id": chunk.paper_id,
            "section_name": chunk.section_name,
            "text": chunk.text,
        }


def _write_pdf(
    path: Path,
    text: str = "Abstract\nUploaded retrieval paper text.\nIntroduction\nNeural retrieval content.",
) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def _write_beir_fixture(path: Path) -> None:
    (path / "qrels").mkdir()
    (path / "corpus.jsonl").write_text(
        json.dumps(
            {
                "_id": "beir-neural-retrieval",
                "title": "Neural Retrieval",
                "text": "neural retrieval",
            }
        ),
        encoding="utf-8",
    )
    (path / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "neural retrieval"}),
        encoding="utf-8",
    )
    with (path / "qrels" / "test.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query-id", "corpus-id", "score"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerow({"query-id": "q1", "corpus-id": "beir-neural-retrieval", "score": "1"})


# ---- Async synthesis job resource (FR-031/FR-040) --------------------------


def test_synthesis_job_create_poll_completed(api_world: ApiWorld) -> None:
    created = api_world.client.post(
        "/synthesize/jobs",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    )
    assert created.status_code == 202
    job_id = created.json()["job_id"]

    # TestClient runs the BackgroundTask synchronously, so the job is terminal
    # by the time the create call returns.
    job = api_world.client.get(f"/synthesize/jobs/{job_id}").json()
    assert job["status"] == "completed"
    assert job["result"]["answer"].endswith("[S1].")
    assert job["result"]["sources"][0]["paper_id"] == "p1"
    assert job["result"]["retrieval_debug"]["synthesis_ms"] >= 0.0

    # Privacy: the query text is not retained on the durable record; the hash is.
    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, job_id)
        assert row.query_text is None
        assert row.query_hash == hashlib.sha256(b"neural retrieval").hexdigest()
        assert row.finished_at is not None


def test_synthesis_job_cancel_while_pending(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-pending",
                status="pending",
                query_hash=hashlib.sha256(b"q").hexdigest(),
                query_text="a pending query",
                params={"retrieval_mode": "hybrid", "top_k": 3},
            )
        )
        session.commit()

    cancelled = api_world.client.post("/synthesize/jobs/synth-pending/cancel").json()
    assert cancelled["status"] == "cancelled"

    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, "synth-pending")
        assert row.status == "cancelled"
        assert row.query_text is None
        assert row.finished_at is not None


def test_synthesis_job_failed_provider_records_error_code(api_world: ApiWorld) -> None:
    class _RaisingSynth:
        def synthesize(self, query, items, output_format):  # noqa: ANN001, ARG002
            raise ComponentUnavailable("provider down")

    api_world.state._synthesizer = _RaisingSynth()

    created = api_world.client.post(
        "/synthesize/jobs",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    )
    job_id = created.json()["job_id"]

    job = api_world.client.get(f"/synthesize/jobs/{job_id}").json()
    assert job["status"] == "failed"
    # The sync path would surface ComponentUnavailable as DEPENDENCY_UNAVAILABLE.
    assert job["failure_code"] == "DEPENDENCY_UNAVAILABLE"
    assert "provider down" in job["error"]
    assert job["result"] is None

    with api_world.session_factory() as session:
        assert session.get(SynthesisJob, job_id).query_text is None


def test_synthesis_job_stale_running_observed_as_failed(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-stale",
                status="running",
                query_hash=hashlib.sha256(b"q").hexdigest(),
                query_text="still running",
                params={"retrieval_mode": "hybrid", "top_k": 3},
                started_at=datetime.now(UTC) - timedelta(minutes=20),
            )
        )
        session.commit()

    job = api_world.client.get("/synthesize/jobs/synth-stale").json()
    assert job["status"] == "failed"
    assert job["failure_code"] == "INTERNAL_ERROR"

    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, "synth-stale")
        assert row.status == "failed"
        assert row.query_text is None

    assert api_world.client.get("/synthesize/jobs/does-not-exist").status_code == 404


def test_frontend_references_synthesis_jobs(api_world: ApiWorld) -> None:
    text = api_world.client.get("/").text
    assert "/synthesize/jobs" in text


# ---------------------------------------------------------------------------
# Graph explorer: GET /graph/explore + page/vendored-asset smoke
# ---------------------------------------------------------------------------

# api_world's graph: nodes p1..p4; citation edges p1->p2, p3->p1, p3->p2;
# semantic edge p1<->p3 (0.9). p4 is isolated.
_NODE_KEYS = {
    "paper_id",
    "title",
    "year",
    "field_of_study",
    "arxiv_id",
    "doi",
    "in_citations",
    "out_citations",
}


def test_graph_explore_overview_shape(api_world: ApiWorld) -> None:
    data = api_world.client.get("/graph/explore").json()
    assert set(data.keys()) == {"nodes", "edges", "truncated"}
    assert data["truncated"] is False

    ids = {n["paper_id"] for n in data["nodes"]}
    # Overview lists most-connected papers; isolated p4 is excluded.
    assert ids == {"p1", "p2", "p3"}
    for node in data["nodes"]:
        assert _NODE_KEYS <= set(node.keys())

    p1 = next(n for n in data["nodes"] if n["paper_id"] == "p1")
    assert p1["in_citations"] == 1  # cited by p3
    assert p1["out_citations"] == 1  # cites p2

    # 3 citation edges + 1 semantic edge over {p1,p2,p3}.
    citation = [e for e in data["edges"] if e["type"] == "citation"]
    semantic = [e for e in data["edges"] if e["type"] == "semantic"]
    assert len(citation) == 3
    assert len(semantic) == 1
    assert all(e["direction"] == "cites" for e in citation)
    assert "direction" not in semantic[0]


def test_graph_explore_ego_shape(api_world: ApiWorld) -> None:
    data = api_world.client.get("/graph/explore", params={"seed": "p1", "depth": 1}).json()
    ids = {n["paper_id"] for n in data["nodes"]}
    # p1 plus its 1-hop neighbourhood: p2 (cited) and p3 (citing + semantic).
    assert ids == {"p1", "p2", "p3"}
    assert data["nodes"][0]["paper_id"] == "p1"  # seed first
    assert data["truncated"] is False


def test_graph_explore_edge_type_filter(api_world: ApiWorld) -> None:
    semantic = api_world.client.get("/graph/explore", params={"edge_types": "semantic"}).json()
    assert {n["paper_id"] for n in semantic["nodes"]} == {"p1", "p3"}
    assert all(e["type"] == "semantic" for e in semantic["edges"])
    assert len(semantic["edges"]) == 1

    citation = api_world.client.get("/graph/explore", params={"edge_types": "citation"}).json()
    assert {n["paper_id"] for n in citation["nodes"]} == {"p1", "p2", "p3"}
    assert all(e["type"] == "citation" for e in citation["edges"])

    bad = api_world.client.get("/graph/explore", params={"edge_types": "bogus"})
    assert bad.status_code == 422


def test_graph_explore_min_confidence_filter(api_world: ApiWorld) -> None:
    # Citation edges score 1.0; the semantic edge scores 0.9, so a 0.95 floor
    # drops it while keeping citations.
    data = api_world.client.get(
        "/graph/explore", params={"edge_types": "both", "min_confidence": 0.95}
    ).json()
    assert all(e["type"] == "citation" for e in data["edges"])
    assert len(data["edges"]) == 3


def test_graph_explore_node_cap_and_truncated(api_world: ApiWorld) -> None:
    overview = api_world.client.get("/graph/explore", params={"limit": 2}).json()
    assert len(overview["nodes"]) == 2
    assert overview["truncated"] is True

    ego = api_world.client.get(
        "/graph/explore", params={"seed": "p1", "depth": 1, "limit": 1}
    ).json()
    assert [n["paper_id"] for n in ego["nodes"]] == ["p1"]
    assert ego["truncated"] is True


def test_graph_explore_unknown_seed_404(api_world: ApiWorld) -> None:
    assert api_world.client.get("/graph/explore", params={"seed": "missing"}).status_code == 404


def test_graph_explore_frontend_and_vendored_d3(api_world: ApiWorld) -> None:
    text = api_world.client.get("/").text
    assert 'id="nav-graph"' in text
    assert 'id="graph-view"' in text
    assert '/static/vendor/d3.v7.min.js' in text
    assert "/graph/explore" in text

    asset = api_world.client.get("/static/vendor/d3.v7.min.js")
    assert asset.status_code == 200
    assert asset.text.lstrip().startswith("// https://d3js.org")
