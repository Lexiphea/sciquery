from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, TypeVar, cast
from unittest.mock import Mock

import fitz
import httpx
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import sciquery.api.container as container_module
import sciquery.api.routes.chat_tools as chat_tools_module
import sciquery.api.routes.papers as papers_module
from sciquery.api.app import create_app
from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.api.middleware import IdempotencyMiddleware
from sciquery.api.routes.search import (
    RetrieveRequest,
    SearchApiRequest,
    _mark_cancelled,
    _mark_failed,
    _mode,
    _retrieve_items,
)
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.embedding.registry import EmbeddingRegistry
from sciquery.errors import SciQueryError
from sciquery.evaluation import generate_citation_pairs
from sciquery.graph import CITES, SEMANTICALLY_SIMILAR_TO, NetworkXKnowledgeGraph
from sciquery.index import Bm25Index, IndexManager
from sciquery.ingestion import ArxivAdapter, CrossrefAdapter, IngestionJobRunner, OpenAlexAdapter
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import (
    Base,
    Chunk,
    Citation,
    Conversation,
    ConversationMessage,
    EvidencePackageRecord,
    GraphEdge,
    Highlight,
    IdempotencyRecord,
    Paper,
    ParserRun,
    SearchRun,
    SourceRecord,
    SynthesisJob,
)
from sciquery.parsing.base import CitationContext, ParsedPaper, RawReference, Section
from sciquery.retrieval import Retriever
from sciquery.retrieval.base import (
    BALANCED_POLICY,
    RetrievalMode,
    RetrievedItem,
    policy_for,
)
from sciquery.schemas import PaperMetadata
from sciquery.synthesis import MockLLMProvider, OpenAICompatibleProvider
from sciquery.synthesis.base import SynthesisResult
from sciquery.synthesis.chat import conversation_chat_events
from sciquery.synthesis.chat_sources import ChatSourceRegistry

TERMS = ("neural", "retrieval", "citation", "graph", "bayesian", "statistics", "search")
TOKEN_RE = re.compile(r"[a-z0-9]+")

PiPrompt = str | Callable[[], str]
OptionalPiPrompt = str | None | Callable[[], str | None]
PiCallback = Callable[[], Awaitable[None] | None]
_T = TypeVar("_T")


class _ReferenceResolver(Protocol):
    def resolve(self, reference: RawReference) -> RawReference: ...


def _required(value: _T | None) -> _T:
    assert value is not None
    return value


def _resolve_prompt(prompt: PiPrompt) -> str:
    return prompt() if callable(prompt) else prompt


def _resolve_optional_prompt(prompt: OptionalPiPrompt) -> str | None:
    return prompt() if callable(prompt) else prompt


async def _run_pi_callback(callback: PiCallback | None) -> None:
    if callback is None:
        return
    result = callback()
    if result is not None:
        await result


class FakeEmbedder(BaseEmbedder):
    model_name = "fake-api-embedder"
    target_dim: int | None = None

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


def _registry_embedders(
    *, target_dim: int | None = None, include_general: bool = False
) -> tuple[FakeEmbedder, FakeEmbedder | None]:
    embedder = FakeEmbedder()
    embedder.target_dim = target_dim
    return embedder, FakeEmbedder() if include_general else None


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
        enrich_metadata_on_upload=False,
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


def test_app_lifespan_warms_retrieval_and_pi_before_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: set[str] = set()

    class FakePiPool:
        async def start(self) -> None:
            events.add("pi_started")

        async def close(self) -> None:
            events.add("pi_closed")

    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'warm.db'}",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
        llm_provider="pi",
        startup_warmup_enabled=True,
    )
    state = AppState(settings=settings, pi_rpc_chat=FakePiPool())
    monkeypatch.setattr(state, "warm_retrieval", lambda: events.add("retrieval_warmed"))
    monkeypatch.setattr(state, "warm_nli", lambda: events.add("nli_warmed"))
    monkeypatch.setattr(state, "warm_llm_provider", lambda: events.add("llm_warmed"))

    with TestClient(create_app(state)) as client:
        assert client.get("/health/ready").status_code == 200
        assert events >= {"pi_started", "retrieval_warmed", "nli_warmed", "llm_warmed"}

    assert "pi_closed" in events


def test_app_lifespan_starts_and_cancels_ingestion_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sciquery.api.app as app_module

    events = {"constructed": False, "started": False, "cancelled": False}

    class RecorderScheduler:
        def __init__(self, **_kwargs: object) -> None:
            events["constructed"] = True

        async def run_forever(self) -> None:
            events["started"] = True
            try:
                await asyncio.sleep(float("inf"))
            finally:
                events["cancelled"] = True

    monkeypatch.setattr(app_module, "IngestionScheduler", RecorderScheduler)
    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'scheduler.db'}",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
        llm_provider="mock",
        ingestion_scheduler_enabled=True,
        ingestion_scheduler_interval_seconds=3600,
    )
    state = AppState(settings=settings)

    # The scheduler task starts on entry and must be cancelled cleanly on exit
    # rather than leaking a background task or hanging the shutdown.
    with TestClient(create_app(state)):
        assert events == {"constructed": True, "started": True, "cancelled": False}
    assert events == {"constructed": True, "started": True, "cancelled": True}


def test_validation_error_body_lists_field_errors(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/search", json={"query": "a valid query", "top_k": "not-a-number"}
    )
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "VALIDATION_ERROR"
    assert body["status"] == 422
    assert body["errors"]
    error = body["errors"][0]
    assert error["path"] == "body.top_k"
    assert error["code"]
    assert error["message"]


def test_frontend_assets_are_revalidated(api_world: ApiWorld) -> None:
    assert api_world.client.get("/").headers["cache-control"] == "no-cache"
    assert api_world.client.get("/static/css/app.css").headers["cache-control"] == "no-cache"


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


def test_similar_papers_fuses_vector_and_graph_signals(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p2")).venue = "SIGIR"
        session.commit()

    items = api_world.client.get("/papers/p1/similar").json()

    assert {item["paper_id"] for item in items} >= {"p2", "p3"}
    assert "p1" not in {item["paper_id"] for item in items}
    by_id = {item["paper_id"]: item for item in items}
    assert set(by_id["p2"]) == {
        "paper_id",
        "title",
        "authors",
        "year",
        "venue",
        "relation",
        "score",
    }
    assert by_id["p2"]["title"] == "Citation Graphs"
    assert by_id["p2"]["authors"] == ["Grace"]
    assert by_id["p2"]["year"] == 2022
    assert by_id["p2"]["venue"] == "SIGIR"
    # p2 is cited by p1; p3 is both a citing paper and a semantic neighbour, and
    # the more specific semantic relation wins.
    assert by_id["p2"]["relation"] == "cites"
    assert by_id["p3"]["relation"] == "semantic"
    scores = [item["score"] for item in items]
    assert scores == sorted(scores, key=lambda score: -(score or 0.0))
    assert len(api_world.client.get("/papers/p1/similar", params={"limit": 1}).json()) == 1
    assert api_world.client.get("/papers/missing/similar").status_code == 404


def test_similar_papers_rank_by_relation_without_vectors(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With no ANN vector the ranking falls back to the relation: an unscored
    # citation edge outranks a weak semantic edge, and a neighbour reached over
    # both edge types still reports the more specific ``semantic`` relation.
    graph = NetworkXKnowledgeGraph()
    for paper_id in ("p1", "p2", "p3", "p4"):
        graph.add_paper_node(paper_id)
    graph.add_citation_edge("p1", "p3")
    graph.add_semantic_edge("p1", "p2", 0.5)
    graph.add_citation_edge("p4", "p1")
    graph.add_semantic_edge("p1", "p4", 0.4)
    api_world.state.set_graph(graph)
    monkeypatch.setattr(api_world.state.index_manager, "get_vector", lambda *_: None)

    items = api_world.client.get("/papers/p1/similar").json()

    assert [item["paper_id"] for item in items] == ["p3", "p2", "p4"]
    assert [item["relation"] for item in items] == ["cites", "semantic", "semantic"]
    assert [item["score"] for item in items] == [None, 0.5, 0.4]


def test_paper_detail_exposes_source_lineage_and_citation_count(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p3"))
        paper.source_url = "https://openalex.org/W1"
        paper.pdf_url = "https://example.org/p3.pdf"
        paper.license = "cc-by"
        paper.arxiv_version = "v2"
        paper.version_history = [
            {"version": "v1", "seen_at": "2026-01-01T00:00:00+00:00", "source_updated_at": None}
        ]
        session.add(
            SourceRecord(paper_id="p3", source="openalex", raw_payload={"cited_by_count": 42})
        )
        session.commit()

    detail = api_world.client.get("/papers/p3").json()
    listed = {item["paper_id"]: item for item in api_world.client.get("/papers").json()}

    assert detail["source_url"] == "https://openalex.org/W1"
    assert detail["pdf_url"] == "https://example.org/p3.pdf"
    assert detail["license"] == "cc-by"
    assert detail["arxiv_version"] == "v2"
    assert detail["version_history"] == [
        {"version": "v1", "seen_at": "2026-01-01T00:00:00+00:00", "source_updated_at": None}
    ]
    assert detail["cited_by_count"] == 42
    # No source payload at all, and list rows never fan out over payloads.
    assert api_world.client.get("/papers/p1").json()["cited_by_count"] is None
    assert listed["p3"]["license"] == "cc-by"
    assert listed["p3"]["cited_by_count"] is None


def test_paper_details_can_be_edited(api_world: ApiWorld) -> None:
    response = api_world.client.patch(
        "/papers/p1",
        json={
            "title": "  A Better Title  ",
            "authors": [" Ada Lovelace ", "", "Grace Hopper"],
            "year": 2026,
            "venue": "  Journal of Useful Tests  ",
            "doi": "  10.1000/example  ",
            "arxiv_id": "  2607.12345v2  ",
        },
    )

    assert response.status_code == 200
    assert response.json()["title"] == "A Better Title"
    assert response.json()["authors"] == ["Ada Lovelace", "Grace Hopper"]
    assert response.json()["year"] == 2026
    assert response.json()["venue"] == "Journal of Useful Tests"
    assert response.json()["doi"] == "10.1000/example"
    assert response.json()["arxiv_id"] == "2607.12345v2"
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        assert paper.doi_key == "10.1000/example"
        assert paper.arxiv_id_key == "2607.12345"
    assert api_world.client.get("/papers/p1").json()["title"] == "A Better Title"
    assert isinstance(api_world.state.active_graph, NetworkXKnowledgeGraph)
    assert api_world.state.active_graph.graph.nodes["p1"]["year"] == 2026
    assert api_world.state.active_graph.graph.nodes["p1"]["title"] == "A Better Title"
    assert api_world.client.patch("/papers/p1", json={"title": "   "}).status_code == 422
    assert api_world.client.patch("/papers/p1", json={}).status_code == 422
    assert api_world.client.patch("/papers/missing", json={"title": "Title"}).status_code == 404


def test_reading_state_defaults_updates_and_filters(api_world: ApiWorld) -> None:
    detail = api_world.client.get("/papers/p1").json()
    assert detail["reading_status"] == "unread"
    assert detail["last_page"] is None
    listed = api_world.client.get("/papers").json()
    assert {paper["reading_status"] for paper in listed} == {"unread"}

    patched = api_world.client.patch(
        "/papers/p1", json={"reading_status": "reading", "last_page": 7}
    )
    assert patched.status_code == 200
    assert patched.json()["reading_status"] == "reading"
    assert patched.json()["last_page"] == 7
    assert api_world.client.get("/papers/p1").json()["last_page"] == 7

    reading = api_world.client.get("/papers", params={"reading_status": "reading"}).json()
    assert [paper["paper_id"] for paper in reading] == ["p1"]
    unread = api_world.client.get("/papers", params={"reading_status": "unread"}).json()
    assert "p1" not in {paper["paper_id"] for paper in unread}

    # Finishing a paper clears the bookmark by sending an explicit null.
    finished = api_world.client.patch(
        "/papers/p1", json={"reading_status": "read", "last_page": None}
    )
    assert finished.json()["reading_status"] == "read"
    assert finished.json()["last_page"] is None

    assert api_world.client.patch("/papers/p1", json={"reading_status": "skimmed"}).status_code == (
        422
    )
    assert api_world.client.patch("/papers/p1", json={"last_page": 0}).status_code == 422
    assert api_world.client.get("/papers", params={"reading_status": "skimmed"}).status_code == 422


def test_reading_state_edit_never_enriches(api_world: ApiWorld) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("reading state must not trigger a metadata lookup")

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        paper.doi = "10.1000/existing"
        paper.doi_key = "10.1000/existing"
        session.commit()

    response = api_world.client.patch("/papers/p1", json={"reading_status": "reading"})

    assert response.status_code == 200
    assert response.json()["reading_status"] == "reading"


def test_reading_fields_are_kept_out_of_enrichment_protection(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    protected: list[Collection[str]] = []

    def fake_enrich(
        metadata: PaperMetadata,
        adapter_for: object,
        *,
        protected_fields: Collection[str] = (),
    ) -> PaperMetadata:
        del adapter_for
        protected.append(set(protected_fields))
        return metadata

    api_world.state.settings.enrich_metadata_on_upload = True
    monkeypatch.setattr(papers_module, "enrich_metadata", fake_enrich)

    response = api_world.client.patch(
        "/papers/p1",
        json={"doi": "10.1000/fresh", "year": 2026, "reading_status": "reading", "last_page": 3},
    )

    assert response.status_code == 200
    assert protected == [{"doi", "year"}]
    assert response.json()["reading_status"] == "reading"
    assert response.json()["last_page"] == 3


def test_paper_edit_reports_doi_conflict(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p2"))
        paper.doi = "10.1000/b"
        paper.doi_key = "10.1000/b"
        session.commit()

    response = api_world.client.patch("/papers/p1", json={"doi": "10.1000/b"})

    assert response.status_code == 409
    assert "DOI" in response.json()["detail"]


def test_paper_can_be_enriched_by_stored_identifier(api_world: ApiWorld) -> None:
    payload = {
        "message": {
            "DOI": "10.1000/enrich",
            "title": ["Canonical Retrieval"],
            "abstract": "<jats:p>Canonical abstract.</jats:p>",
            "author": [{"given": "External", "family": "Author"}],
            "container-title": ["Metadata Journal"],
            "issued": {"date-parts": [[2023]]},
            "URL": "https://doi.org/10.1000/enrich",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/works/10.1000/enrich")
        return httpx.Response(200, json=payload)

    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        paper.abstract = None
        paper.venue = None
        paper.doi = "10.1000/enrich"
        paper.doi_key = "10.1000/enrich"
        session.commit()

    response = api_world.client.post("/papers/p1/enrich")

    assert response.status_code == 200
    assert response.json()["title"] == "Canonical Retrieval"
    assert response.json()["abstract"] == "Canonical abstract."
    assert response.json()["venue"] == "Metadata Journal"
    assert response.json()["authors"] == ["External Author"]
    assert isinstance(api_world.state.active_graph, NetworkXKnowledgeGraph)
    assert api_world.state.active_graph.graph.nodes["p1"]["title"] == "Canonical Retrieval"


def test_paper_enrich_keeps_values_the_api_omits(api_world: ApiWorld) -> None:
    payload = {"message": {"DOI": "10.1000/sparse", "title": ["Sparse Canonical Title"]}}
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        paper.abstract = "Kept abstract."
        paper.venue = "Kept Venue"
        paper.authors = ["Kept Author"]
        paper.year = 2019
        paper.doi = "10.1000/sparse"
        paper.doi_key = "10.1000/sparse"
        session.commit()

    response = api_world.client.post("/papers/p1/enrich")

    assert response.status_code == 200
    assert response.json()["title"] == "Sparse Canonical Title"
    assert response.json()["abstract"] == "Kept abstract."
    assert response.json()["venue"] == "Kept Venue"
    assert response.json()["authors"] == ["Kept Author"]
    assert response.json()["year"] == 2019


def test_paper_enrich_reports_a_lookup_that_found_nothing(api_world: ApiWorld) -> None:
    def unavailable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("provider is unavailable", request=request)

    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(unavailable))
    )
    api_world.state.source_adapters["openalex"] = OpenAlexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(unavailable))
    )
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        paper.doi = "10.1000/offline"
        paper.doi_key = "10.1000/offline"
        session.commit()

    response = api_world.client.post("/papers/p1/enrich")

    assert response.status_code == 502
    with api_world.session_factory() as session:
        assert _required(session.get(Paper, "p1")).doi == "10.1000/offline"


def test_paper_with_only_a_title_can_be_enriched(api_world: ApiWorld) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2607.01234v1</id>
        <title>Citation Graphs</title>
        <summary>Canonical graph abstract.</summary>
        <published>2023-01-02T00:00:00Z</published>
        <updated>2023-01-03T00:00:00Z</updated>
        <author><name>Canonical Author</name></author>
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == 'ti:"Citation Graphs"'
        if request.url.params["start"] != "0":
            return httpx.Response(
                200,
                text='<feed xmlns="http://www.w3.org/2005/Atom"></feed>',
            )
        assert request.url.params["max_results"] == "5"
        return httpx.Response(200, text=xml)

    api_world.state.source_adapters["arxiv"] = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    response = api_world.client.post("/papers/p2/enrich")

    assert response.status_code == 200
    assert response.json()["abstract"] == "Canonical graph abstract."
    assert response.json()["authors"] == ["Canonical Author"]
    assert response.json()["year"] == 2023
    assert response.json()["arxiv_id"] == "2607.01234"


def test_paper_enrich_requires_a_title_or_identifier(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p2"))
        paper.title = None
        paper.doi = None
        paper.doi_key = None
        paper.arxiv_id = None
        paper.arxiv_id_key = None
        session.commit()

    response = api_world.client.post("/papers/p2/enrich")

    assert response.status_code == 422
    assert "arXiv ID, DOI, or title" in response.json()["detail"]
    assert api_world.client.post("/papers/missing/enrich").status_code == 404


def test_paper_edit_enriches_a_new_doi_and_protects_patch_fields(
    api_world: ApiWorld,
) -> None:
    payload = {
        "message": {
            "DOI": "10.1000/patched",
            "title": ["Provider Title"],
            "abstract": "<jats:p>Provider abstract.</jats:p>",
            "author": [{"given": "Provider", "family": "Author"}],
            "container-title": ["Provider Journal"],
            "issued": {"date-parts": [[2025]]},
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/works/10.1000/patched")
        return httpx.Response(200, json=payload)

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        paper.arxiv_id = "2501.00001"
        paper.arxiv_id_key = "2501.00001"
        session.commit()

    response = api_world.client.patch(
        "/papers/p1",
        json={
            "doi": "10.1000/patched",
            "title": "User Title",
            "authors": ["User Author"],
            "year": 2026,
        },
    )

    assert response.status_code == 200
    assert response.json()["doi"] == "10.1000/patched"
    assert response.json()["title"] == "User Title"
    assert response.json()["authors"] == ["User Author"]
    assert response.json()["year"] == 2026
    assert response.json()["abstract"] == "Provider abstract."
    assert response.json()["venue"] == "Provider Journal"
    # The DOI path suppresses the arXiv id to pick the provider; it must not
    # clear the stored one.
    assert response.json()["arxiv_id"] == "2501.00001"


def test_paper_edit_does_not_enrich_an_unchanged_doi(api_world: ApiWorld) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with api_world.session_factory() as session:
        paper = _required(session.get(Paper, "p1"))
        paper.doi = "10.1000/existing"
        paper.doi_key = "10.1000/existing"
        session.commit()

    # Same DOI in a different surface form: the change check is on the
    # normalized key, so this must not re-fetch.
    response = api_world.client.patch(
        "/papers/p1", json={"doi": "https://doi.org/10.1000/Existing"}
    )

    assert response.status_code == 200
    assert calls == 0


def test_paper_edit_succeeds_when_identifier_enrichment_is_unavailable(
    api_world: ApiWorld,
) -> None:
    def unavailable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("provider is unavailable", request=request)

    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(transport=httpx.MockTransport(unavailable))
    )
    api_world.state.source_adapters["openalex"] = OpenAlexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(unavailable))
    )

    response = api_world.client.patch(
        "/papers/p1",
        json={"doi": "10.1000/offline-patch", "title": "Patched While Offline"},
    )

    assert response.status_code == 200
    assert response.json()["doi"] == "10.1000/offline-patch"
    assert response.json()["title"] == "Patched While Offline"
    assert response.json()["abstract"] == "Neural retrieval improves academic search."
    assert response.json()["venue"] is None


def test_paper_edit_survives_a_conflict_raised_while_applying_enrichment(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"message": {"DOI": "10.1000/conflicted", "title": ["Provider Title"]}}
    api_world.state.settings.enrich_metadata_on_upload = True
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )

    def conflict(*_args: object, **_kwargs: object) -> None:
        raise HTTPException(status_code=409, detail="Fetched DOI is already assigned")

    monkeypatch.setattr(papers_module, "_apply_enrichment", conflict)

    response = api_world.client.patch(
        "/papers/p1",
        json={"doi": "10.1000/conflicted", "title": "Patched Despite Conflict"},
    )

    # The patch is already committed, so enrichment failures cannot fail it.
    assert response.status_code == 200
    assert response.json()["doi"] == "10.1000/conflicted"
    assert response.json()["title"] == "Patched Despite Conflict"


def test_paper_enrich_reports_fetched_identifier_conflict(api_world: ApiWorld) -> None:
    payload = {
        "message": {
            "DOI": "10.1000/taken",
            "title": ["Conflicting Work"],
        }
    }
    api_world.state.source_adapters["crossref"] = CrossrefAdapter(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        )
    )
    with api_world.session_factory() as session:
        first = _required(session.get(Paper, "p1"))
        first.doi = "10.1000/query"
        first.doi_key = "10.1000/query"
        second = _required(session.get(Paper, "p2"))
        second.doi = "10.1000/taken"
        second.doi_key = "10.1000/taken"
        session.commit()

    response = api_world.client.post("/papers/p1/enrich")

    assert response.status_code == 409
    assert "DOI" in response.json()["detail"]


def test_paper_edit_does_not_mislabel_unrelated_integrity_error(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_commit(_session: Session) -> None:
        raise IntegrityError("unrelated constraint", {}, RuntimeError("boom"))

    monkeypatch.setattr(Session, "commit", fail_commit)

    with pytest.raises(IntegrityError, match="unrelated constraint"):
        api_world.client.patch("/papers/p1", json={"title": "Still valid"})


def test_paper_can_be_deleted_with_related_data(api_world: ApiWorld) -> None:
    content = b"%PDF-1.4\ndelete me\n%%EOF"
    pdf_hash = api_world.state.blob_store.put(content)
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        session.commit()

    response = api_world.client.delete("/papers/p1")

    assert response.status_code == 204
    assert api_world.client.get("/papers/p1").status_code == 404
    assert not api_world.state.blob_store.exists(pdf_hash)
    assert isinstance(api_world.state.active_graph, NetworkXKnowledgeGraph)
    assert "p1" not in api_world.state.active_graph.graph
    with api_world.session_factory() as session:
        assert session.scalar(select(Chunk).where(Chunk.paper_id == "p1")) is None
        assert session.scalar(select(Conversation).where(Conversation.paper_id == "p1")) is None
        incoming = session.scalar(select(Citation).where(Citation.citing_paper_id == "p3"))
        assert incoming is not None
        assert incoming.cited_paper_id is None
    assert api_world.client.delete("/papers/p1").status_code == 204


def test_deleting_a_paper_deletes_the_comparisons_that_named_it(api_world: ApiWorld) -> None:
    """A comparison was validated against every paper it names.

    Leaving the deleted id in its roster would answer a narrower comparison than
    the one the reader opened -- and a roster emptied down to nothing reads
    downstream as corpus scope. Comparisons go the way paper-scoped conversations
    already do; ones that never named the paper stay.
    """
    doomed = api_world.client.post("/conversations", json={"paper_ids": ["p1", "p2"]}).json()["id"]
    kept = api_world.client.post("/conversations", json={"paper_ids": ["p2", "p3"]}).json()["id"]
    corpus = api_world.client.post("/conversations", json={}).json()["id"]
    with api_world.session_factory() as session:
        session.add(
            ConversationMessage(conversation_id=doomed, role="user", text="How do they differ?")
        )
        session.commit()

    assert api_world.client.delete("/papers/p1").status_code == 204

    with api_world.session_factory() as session:
        assert session.get(Conversation, doomed) is None
        assert (
            session.scalars(
                select(ConversationMessage).where(ConversationMessage.conversation_id == doomed)
            ).all()
            == []
        )
        assert session.get(Conversation, kept) is not None
        assert session.get(Conversation, corpus) is not None


def test_a_comparison_missing_a_paper_errors_rather_than_narrowing_itself(
    api_world: ApiWorld,
) -> None:
    """Belt and braces for rows written before the delete sweep above existed.

    Such a roster cannot be honoured: answering the papers that remain is a
    different comparison, and an empty roster falls through to corpus scope. The
    turn ends in the error event the panel already renders with a retry -- not a
    404, which the panel reads as "open a fresh conversation" and would satisfy by
    silently replacing the closed scope.
    """

    class UnreachablePiChat:
        async def stream(self, *args: object, **kwargs: object) -> AsyncGenerator[dict[str, str]]:
            del args, kwargs
            pytest.fail("an unsatisfiable comparison must never reach the model")
            yield {}

        async def close(self) -> None:
            return None

    conversation_id = api_world.client.post(
        "/conversations", json={"paper_ids": ["p1", "p2"]}
    ).json()["id"]
    with api_world.session_factory() as session:
        _required(session.get(Conversation, conversation_id)).paper_ids = ["p1", "swept-away"]
        session.commit()
    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = UnreachablePiChat()  # noqa: SLF001

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "How do their methods differ?"},
    )
    events = _read_sse(response.iter_lines())

    assert response.status_code == 200
    assert [name for name, _payload in events] == ["error", "done"]
    assert "no longer in the library" in str(events[0][1]["message"])


def test_deleting_paper_keeps_shared_pdf_blob(api_world: ApiWorld) -> None:
    content = b"%PDF-1.4\nshared\n%%EOF"
    pdf_hash = api_world.state.blob_store.put(content)
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        _required(session.get(Paper, "p2")).pdf_hash = pdf_hash
        session.commit()

    response = api_world.client.delete("/papers/p1")

    assert response.status_code == 204
    assert api_world.state.blob_store.exists(pdf_hash)
    assert api_world.client.get("/papers/p2/pdf").content == content


def test_paper_delete_stays_successful_when_index_rebuild_fails(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_rebuild(_state: AppState) -> None:
        raise RuntimeError("index rebuild failed")

    monkeypatch.setattr(papers_module, "rebuild_ingestion_indexes", fail_rebuild)

    assert api_world.client.delete("/papers/p2").status_code == 204
    assert api_world.client.get("/papers/p2").status_code == 404


def test_papers_can_be_sorted_in_both_directions(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        for index, paper_id in enumerate(("p1", "p2", "p3", "p4"), start=1):
            _required(session.get(Paper, paper_id)).created_at = datetime(
                2025, 1, index, tzinfo=UTC
            )
        session.commit()

    expected = {
        "added": ["p1", "p2", "p3", "p4"],
        "title": ["p4", "p2", "p1", "p3"],
        "published": ["p4", "p2", "p1", "p3"],
    }
    for sort_by, ascending_ids in expected.items():
        ascending = api_world.client.get(
            "/papers", params={"sort_by": sort_by, "direction": "asc"}
        ).json()
        descending = api_world.client.get(
            "/papers", params={"sort_by": sort_by, "direction": "desc"}
        ).json()
        assert [paper["paper_id"] for paper in ascending] == ascending_ids
        assert [paper["paper_id"] for paper in descending] == list(reversed(ascending_ids))


def test_paper_pdf_is_served_inline(api_world: ApiWorld) -> None:
    content = b"%PDF-1.4\ncontract test\n%%EOF"
    pdf_hash = api_world.state.blob_store.put(content)
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        session.commit()

    response = api_world.client.get("/papers/p1/pdf")

    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"] == "inline"


def test_paper_pdf_returns_404_without_hash_or_for_dangling_hash(api_world: ApiWorld) -> None:
    missing_hash = api_world.client.get("/papers/p2/pdf")
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p2")).pdf_hash = "0" * 64
        session.commit()
    dangling_hash = api_world.client.get("/papers/p2/pdf")
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p2")).pdf_hash = "../outside"
        session.commit()
    invalid_hash = api_world.client.get("/papers/p2/pdf")

    assert missing_hash.status_code == 404
    assert dangling_hash.status_code == 404
    assert invalid_hash.status_code == 404


def test_legacy_retriever_is_not_passed_policy_when_mode_is_omitted() -> None:
    recorded: dict[str, object] = {}

    class LegacyRetriever:
        def retrieve(
            self,
            query: str,
            mode: RetrievalMode,
            top_k: int = 10,
            filters: dict[str, object] | None = None,
            max_hops: int = 2,
            **kwargs: object,
        ) -> list[RetrievedItem]:
            del query, mode, top_k, filters, max_hops
            recorded.update(kwargs)
            return []

    state = cast(AppState, SimpleNamespace(retriever=LegacyRetriever()))

    assert _retrieve_items(state, RetrieveRequest(query="legacy query")) == []
    assert "policy" not in recorded


def test_allowed_ann_ids_are_resolved_in_bulk(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        _required(session.get(Chunk, "c1")).embedding_id = 7
        session.add(Chunk(chunk_id="7", paper_id="p4", text="numeric id collision"))
        session.commit()

    paper_ids = api_world.state.allowed_paper_ids({"year_min": 2022})
    chunk_ids = api_world.state.allowed_chunk_ids({"paper_id": "p1"})

    assert paper_ids == {"p1", "p2", "p3"}
    assert {"c1", "c2"}.issubset(chunk_ids)
    assert "7" not in chunk_ids


def test_search_api_accepts_paper_id_filter(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/search",
        json={"query": "citation graph", "top_k": 4, "filters": {"paper_id": "p2"}},
    )

    assert response.status_code == 200
    assert response.json()["results"]
    assert {item["paper_id"] for item in response.json()["results"]} == {"p2"}


def test_chat_stream_searches_paper_then_answers_with_page_citations(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with api_world.session_factory() as session:
        c1 = _required(session.get(Chunk, "c1"))
        c2 = _required(session.get(Chunk, "c2"))
        c1.page_start = 3
        c1.page_end = 3
        c2.page_start = 7
        c2.page_end = 7
        session.commit()
    api_world.state._llm_provider = MockLLMProvider(  # noqa: SLF001
        [
            '{"action":"search_paper","query":"ablation results"}',
            '{"action":"answer","text":"The paper reports gains [S1].",'
            '"citations":[{"marker":"S1","chunk_id":"c1",'
            '"page_start":3,"quote":"Neural retrieval improves"}]}',
        ]
    )
    retrieve = Mock(wraps=api_world.state.retriever.retrieve)
    monkeypatch.setattr(api_world.state.retriever, "retrieve", retrieve)

    with api_world.client.stream(
        "POST",
        "/chat/stream",
        json={
            "paper_id": "p1",
            "messages": [{"role": "user", "content": "What were the ablation results?"}],
            "top_k": 2,
        },
    ) as response:
        events = _read_sse(response.iter_lines())
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"

    names = [name for name, _payload in events]
    assert retrieve.call_args.kwargs["mode"] == RetrievalMode.ablation_no_graph
    assert retrieve.call_args.kwargs["policy"] == policy_for("fast")
    assert retrieve.call_args.kwargs["include_citation_contexts"] is False
    assert names.index("tool_start") < names.index("tool_result") < names.index("answer")
    assert names[0] == "status"
    assert names[-1] == "done"
    tool_result = next(payload for name, payload in events if name == "tool_result")
    assert tool_result["tool"] == "search_paper"
    tool_items = tool_result["items"]
    assert isinstance(tool_items, list)
    assert tool_items and isinstance(tool_items[0], dict)
    assert tool_items[0].keys() == {
        "chunk_id",
        "section",
        "page_start",
        "page_end",
        "snippet",
    }
    answer = next(payload for name, payload in events if name == "answer")
    assert answer["citations"] == [
        {
            "marker": "S1",
            "chunk_id": "c1",
            "paper_id": "p1",
            "page_start": 3,
            "page_end": 3,
            "quote": "Neural retrieval improves",
        }
    ]


def test_chat_stream_requires_paper_retrieval_before_answering(api_world: ApiWorld) -> None:
    api_world.state._llm_provider = MockLLMProvider(  # noqa: SLF001
        [
            '{"action":"answer","text":"An unsupported factual claim.","citations":[]}',
            '{"action":"search_paper","query":"unsupported factual claim"}',
            '{"action":"answer","text":"Grounded [S1].","citations":'
            '[{"marker":"S1","chunk_id":"c1","quote":"Neural retrieval"}]}',
        ]
    )

    response = api_world.client.post(
        "/chat/stream",
        json={
            "paper_id": "p1",
            "messages": [{"role": "user", "content": "What does this paper claim?"}],
        },
    )

    events = _read_sse(response.iter_lines())
    assert any(
        name == "tool_start" and payload["tool"] == "search_paper"
        for name, payload in events
    )
    answer = next(payload for name, payload in events if name == "answer")
    assert answer["text"] == "Grounded [S1]."


def test_chat_stream_drops_citations_to_unretrieved_chunks(api_world: ApiWorld) -> None:
    api_world.state._llm_provider = MockLLMProvider(  # noqa: SLF001
        [
            '{"action":"search_paper","query":"ablation results"}',
            '{"action":"answer","text":"Gains [S1], losses [S9].",'
            '"citations":[{"marker":"S1","chunk_id":"c1","quote":"Neural retrieval improves"},'
            '{"marker":"S9","chunk_id":"deadbeef","page_start":42,"quote":"fabricated"}]}',
        ]
    )

    with api_world.client.stream(
        "POST",
        "/chat/stream",
        json={
            "paper_id": "p1",
            "messages": [{"role": "user", "content": "What were the ablation results?"}],
            "top_k": 2,
        },
    ) as response:
        events = _read_sse(response.iter_lines())

    assert response.status_code == 200
    answer = next(payload for name, payload in events if name == "answer")
    citations = answer["citations"]
    assert isinstance(citations, list)
    assert all(isinstance(citation, dict) for citation in citations)
    assert [citation["chunk_id"] for citation in citations] == ["c1"]


def test_chat_stream_unknown_paper_is_404(api_world: ApiWorld) -> None:
    payload = {
        "paper_id": "missing",
        "messages": [{"role": "user", "content": "Summarize it"}],
    }

    assert api_world.client.post("/chat/stream", json=payload).status_code == 404
    assert api_world.client.post("/v1/chat/stream", json=payload).status_code == 404


def test_chat_stream_provider_error_is_an_event(api_world: ApiWorld) -> None:
    api_world.state._llm_provider = MockLLMProvider()  # noqa: SLF001

    with api_world.client.stream(
        "POST",
        "/chat/stream",
        json={
            "paper_id": "p1",
            "messages": [{"role": "user", "content": "What is the result?"}],
        },
    ) as response:
        events = _read_sse(response.iter_lines())

    assert response.status_code == 200
    assert [name for name, _payload in events] == ["status", "error", "done"]
    message = events[1][1]["message"]
    assert isinstance(message, str)
    assert "no scripted responses" in message


def test_chat_stream_unparseable_output_after_retrieval_falls_back_to_raw_text(
    api_world: ApiWorld,
) -> None:
    api_world.state._llm_provider = MockLLMProvider(  # noqa: SLF001
        [
            '{"action":"search_paper","query":"method"}',
            "not valid JSON",
            "A plain-text fallback answer.",
        ]
    )

    with api_world.client.stream(
        "POST",
        "/chat/stream",
        json={
            "paper_id": "p1",
            "messages": [{"role": "user", "content": "Explain the method"}],
        },
    ) as response:
        events = _read_sse(response.iter_lines())

    assert response.status_code == 200
    assert events[-1] == ("done", {})
    answer = next(payload for name, payload in events if name == "answer")
    assert answer == {"text": "A plain-text fallback answer.", "citations": []}


def test_internal_chat_tools_register_sources(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "tool-session"
    api_world.state.chat_source_registry.create(token)
    api_world.state.chat_source_registry.activate(token)
    headers = {"X-Internal-Token": api_world.state.internal_token}
    retrieve = Mock(wraps=api_world.state.retriever.retrieve)
    metadata_batch_lookup = Mock(wraps=api_world.state.metadata_batch_lookup)
    monkeypatch.setattr(api_world.state.retriever, "retrieve", retrieve)
    monkeypatch.setattr(api_world.state, "metadata_batch_lookup", metadata_batch_lookup)

    paper_response = api_world.client.post(
        "/internal/chat-tools/search-paper",
        json={"paper_id": "p1", "query": "neural retrieval", "top_k": 5},
        headers=headers,
    )
    corpus_response = api_world.client.post(
        "/internal/chat-tools/search-corpus",
        json={"query": "citation graph"},
        headers=headers,
    )
    similar_response = api_world.client.post(
        "/internal/chat-tools/similar-papers",
        json={"paper_id": "p1"},
        headers=headers,
    )

    assert paper_response.status_code == 200
    assert retrieve.call_args_list[0].kwargs["mode"] == RetrievalMode.ablation_no_graph
    assert retrieve.call_args_list[0].kwargs["top_k"] == 5
    passage = paper_response.json()["passages"][0]
    assert set(passage) == {
        "source_id",
        "paper_id",
        "chunk_id",
        "text",
        "score",
        "page_start",
        "page_end",
    }
    assert passage["source_id"] == "S1"
    assert passage["paper_id"] == "p1"
    assert passage["text"]
    assert api_world.state.chat_source_registry.entries[token][0]["authors"] == ["Ada"]
    assert corpus_response.status_code == 200
    assert len(corpus_response.json()["papers"]) <= 5
    assert all("source_id" in paper for paper in corpus_response.json()["papers"])
    assert similar_response.status_code == 200
    related = similar_response.json()["papers"]
    assert {paper["paper_id"] for paper in related} >= {"p2", "p3"}
    assert {paper["relation"] for paper in related} >= {"cites", "semantic"}
    assert len(api_world.state.chat_source_registry.entries[token]) <= 64
    assert metadata_batch_lookup.call_count == 2


def test_internal_chat_tools_describe_the_library_paper_and_connections(
    api_world: ApiWorld,
) -> None:
    headers = {"X-Internal-Token": api_world.state.internal_token}

    overview = api_world.client.post(
        "/internal/chat-tools/library-overview", json={}, headers=headers
    ).json()
    details = api_world.client.post(
        "/internal/chat-tools/paper-details", json={"paper_id": "p1"}, headers=headers
    ).json()
    connections = api_world.client.post(
        "/internal/chat-tools/paper-connections", json={"paper_id": "p1"}, headers=headers
    ).json()

    assert overview == {
        "total_papers": 4,
        "by_reading_status": {"unread": 4},
        "by_source": {"arxiv": 2, "crossref": 1, "openalex": 1},
        "by_year": {"2021": 1, "2022": 1, "2024": 1, "2025": 1},
    }
    assert details["title"] == "Neural Retrieval"
    assert details["section_count"] == 2
    assert "[1] methods" in details["section_outline"]
    assert details["reference_count"] == details["cited_by_count"] == 1
    assert details["has_pdf"] is False
    assert details["page_count"] is None
    assert [item["paper_id"] for item in connections["references"]] == ["p2"]
    assert [item["paper_id"] for item in connections["cited_by"]] == ["p3"]
    assert {item["paper_id"] for item in connections["semantic_neighbors"]} == {"p3"}


def test_internal_chat_tools_find_papers_trace_paths_and_read_highlights(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        session.add(
            Highlight(
                id="h1",
                paper_id="p1",
                page=2,
                quote="Dense neural retrieval ranks papers.",
                tag="important",
            )
        )
        session.commit()
    headers = {"X-Internal-Token": api_world.state.internal_token}

    found = api_world.client.post(
        "/internal/chat-tools/find-papers",
        json={"author": "ada", "year": 2024},
        headers=headers,
    ).json()
    path = api_world.client.post(
        "/internal/chat-tools/trace-citation-path",
        json={"from_paper_id": "p1", "to_paper_id": "p2"},
        headers=headers,
    ).json()
    highlights = api_world.client.post(
        "/internal/chat-tools/highlights",
        json={"paper_id": "p1"},
        headers=headers,
    ).json()

    assert [paper["paper_id"] for paper in found["papers"]] == ["p1"]
    assert path["reachable"] is True
    assert path["path"] == ["p1", "p2"]
    assert path["hops"][0]["context_sentence"] == "Neural retrieval cites graph work."
    assert highlights == {
        "highlights": [
            {
                "highlight_id": "h1",
                "paper_id": "p1",
                "page": 2,
                "quote": "Dense neural retrieval ranks papers.",
                "tag": "important",
            }
        ]
    }


def test_comparison_scope_is_enforced_at_the_tool_and_not_only_in_the_prompt(
    api_world: ApiWorld,
) -> None:
    """A closed comparison has to be closed even when the model ignores the prompt.

    The tools take an arbitrary ``paper_id`` and no conversation id, so the roster
    is recovered from the registry's active token -- which for a persistent
    conversation is the conversation's own id. Out-of-scope calls come back empty
    with a reason rather than 4xx: the pi extension throws on a non-2xx and the
    reader would lose the turn over a recoverable mistake.
    """
    conversation_id = api_world.client.post(
        "/conversations", json={"paper_ids": ["p1", "p2"]}
    ).json()["id"]
    registry = api_world.state.chat_source_registry
    registry.create(conversation_id)
    registry.activate(conversation_id)
    headers = {"X-Internal-Token": api_world.state.internal_token}

    in_scope = api_world.client.post(
        "/internal/chat-tools/search-paper",
        json={"paper_id": "p1", "query": "neural retrieval"},
        headers=headers,
    )
    out_of_scope = api_world.client.post(
        "/internal/chat-tools/search-paper",
        json={"paper_id": "p3", "query": "neural retrieval"},
        headers=headers,
    )
    corpus_wide = api_world.client.post(
        "/internal/chat-tools/search-corpus",
        json={"query": "citation graph"},
        headers=headers,
    )

    assert in_scope.json()["passages"]
    assert out_of_scope.status_code == 200
    assert out_of_scope.json()["passages"] == []
    assert "outside this comparison's scope" in out_of_scope.json()["note"]
    assert corpus_wide.status_code == 200
    assert corpus_wide.json()["papers"] == []
    assert "out of scope in a comparison" in corpus_wide.json()["note"]
    # The point of the gate: nothing outside the roster became a citable [S#].
    assert {source["paper_id"] for source in registry.entries[conversation_id]} == {"p1"}


def test_read_section_returns_a_whole_section_without_minting_a_citation(
    api_world: ApiWorld,
) -> None:
    token = "read-section-session"
    api_world.state.chat_source_registry.create(token)
    api_world.state.chat_source_registry.activate(token)
    headers = {"X-Internal-Token": api_world.state.internal_token}

    by_index = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p1", "section_index": 1},
        headers=headers,
    )
    by_name = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p1", "section_name": "methods"},
        headers=headers,
    )
    missing_section = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p1", "section_index": 9},
        headers=headers,
    )
    unparsed = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p3", "section_index": 0},
        headers=headers,
    )

    assert by_index.json() == {
        "section_index": 1,
        "section_name": "methods",
        "page_start": None,
        "page_end": None,
        "text": "Dense neural retrieval ranks papers.",
    }
    assert by_name.json() == by_index.json()
    assert missing_section.json()["text"] == ""
    assert "[1] methods" in missing_section.json()["note"]
    assert unparsed.json()["note"] == "No parsed text is stored for this paper."
    # A section is not a passage: nothing here becomes a clickable [S#].
    assert api_world.state.chat_source_registry.entries[token] == []


def test_read_section_truncates_on_a_word_and_says_when_the_arguments_disagree(
    api_world: ApiWorld,
) -> None:
    long_text = " ".join(f"word{index}" for index in range(12_000))
    with api_world.session_factory() as session:
        session.add(
            Chunk(
                chunk_id="c-long",
                paper_id="p3",
                section_name="Discussion",
                chunk_index=0,
                text=long_text,
            )
        )
        session.commit()
    headers = {"X-Internal-Token": api_world.state.internal_token}

    truncated = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p3", "section_index": 0},
        headers=headers,
    ).json()
    disagreeing = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p1", "section_index": 0, "section_name": "methods"},
        headers=headers,
    ).json()

    assert len(truncated["text"]) < 40_000
    # Cut on a word boundary: a half-word is a claim the paper never made.
    assert not truncated["text"].endswith(" ")
    assert long_text.startswith(truncated["text"] + " ")
    assert "Truncated to the first" in truncated["note"]
    assert disagreeing["section_name"] == "abstract"
    assert "section_index won" in disagreeing["note"]


def test_read_section_and_view_page_honour_the_comparison_roster(api_world: ApiWorld) -> None:
    conversation_id = api_world.client.post(
        "/conversations", json={"paper_ids": ["p1", "p2"]}
    ).json()["id"]
    api_world.state.chat_source_registry.create(conversation_id)
    api_world.state.chat_source_registry.activate(conversation_id)
    headers = {"X-Internal-Token": api_world.state.internal_token}

    details = api_world.client.post(
        "/internal/chat-tools/paper-details",
        json={"paper_id": "p3"},
        headers=headers,
    )
    highlights = api_world.client.post(
        "/internal/chat-tools/highlights",
        json={"paper_id": "p3"},
        headers=headers,
    )
    path = api_world.client.post(
        "/internal/chat-tools/trace-citation-path",
        json={"from_paper_id": "p1", "to_paper_id": "p3"},
        headers=headers,
    )
    section = api_world.client.post(
        "/internal/chat-tools/read-section",
        json={"paper_id": "p3", "section_index": 0},
        headers=headers,
    )
    page = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p3", "page": 1},
        headers=headers,
    )
    page_text = api_world.client.post(
        "/internal/chat-tools/read-page",
        json={"paper_id": "p3", "page": 1},
        headers=headers,
    )

    assert details.status_code == 200
    assert highlights.status_code == 200
    assert path.status_code == 200
    assert section.status_code == 200
    assert page.status_code == 200
    assert page_text.status_code == 200
    assert "outside this comparison's scope" in details.json()["note"]
    assert highlights.json()["highlights"] == []
    assert path.json()["reachable"] is False
    assert "abstract" not in details.json()
    assert "outside this comparison's scope" in section.json()["note"]
    assert "outside this comparison's scope" in page.json()["note"]
    assert "outside this comparison's scope" in page_text.json()["note"]


def test_view_page_renders_a_page_image_and_explains_what_it_cannot_render(
    api_world: ApiWorld,
) -> None:
    pdf_path = api_world.tmp_path / "viewable.pdf"
    _write_pdf(pdf_path)
    pdf_hash = api_world.state.blob_store.put_file(pdf_path)
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        session.commit()
    headers = {"X-Internal-Token": api_world.state.internal_token}

    rendered = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p1", "page": 1},
        headers=headers,
    )
    past_the_end = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p1", "page": 4},
        headers=headers,
    )
    no_pdf = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p2", "page": 1},
        headers=headers,
    )
    unknown_paper = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "missing", "page": 1},
        headers=headers,
    )
    invalid_page = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p1", "page": 0},
        headers=headers,
    )

    body = rendered.json()
    assert body["page"] == 1
    assert body["page_count"] == 1
    assert body["mime_type"] == "image/png"
    assert "source_id" not in body
    image = base64.b64decode(body["image_base64"])
    assert image.startswith(b"\x89PNG")
    assert len(body["image_base64"]) <= 4_500_000
    with fitz.open(stream=image, filetype="png") as rendered_doc:
        assert max(rendered_doc[0].rect.width, rendered_doc[0].rect.height) <= 2000
    # Every recoverable mistake stays a 200 with a reason: a non-2xx throws in the
    # pi extension and costs the reader the turn. read_section answers the same
    # mistakes the same way, so the model never has to learn two conventions.
    assert [response.status_code for response in (past_the_end, unknown_paper, invalid_page)] == [
        200,
        200,
        200,
    ]
    assert "page 4 does not exist" in past_the_end.json()["note"]
    assert no_pdf.json()["note"] == "No PDF is stored for this paper."
    assert unknown_paper.json()["note"] == "No paper in the library has that paper_id."
    assert invalid_page.json()["note"] == "Pages are numbered from 1."


def test_read_page_returns_citable_text_that_can_anchor_a_highlight(api_world: ApiWorld) -> None:
    pdf_path = api_world.tmp_path / "readable-page.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Latent means projecting into a smaller representation.")
    document.save(pdf_path)
    document.close()
    pdf_hash = api_world.state.blob_store.put_file(pdf_path)
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        session.commit()
    token = "read-page-session"
    api_world.state.chat_source_registry.create(token)
    api_world.state.chat_source_registry.activate(token)

    response = api_world.client.post(
        "/internal/chat-tools/read-page",
        json={"paper_id": "p1", "page": 1},
        headers={"X-Internal-Token": api_world.state.internal_token},
    )

    passage = response.json()["passages"][0]
    assert passage["source_id"] == "S1"
    assert passage["page_start"] == 1
    assert passage["text"] == "Latent means projecting into a smaller representation."
    assert api_world.state.chat_source_registry.entries[token][0]["text"] == passage["text"]


def test_view_page_answers_an_unreadable_pdf_with_a_note_instead_of_a_500(
    api_world: ApiWorld,
) -> None:
    pdf_hash = api_world.state.blob_store.put(b"%PDF-1.7\nnot actually a pdf")
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        session.commit()

    response = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p1", "page": 1},
        headers={"X-Internal-Token": api_world.state.internal_token},
    )

    assert response.status_code == 200
    assert response.json() == {
        "page": 1,
        "note": "This PDF could not be opened or rendered.",
    }


def test_view_page_trades_png_for_jpeg_before_it_shrinks_the_page(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scanned page is exactly what view_page is for, so detail outranks format.

    Squeezed by the byte budget, the same pixels re-encoded as JPEG keep the
    figure legible; downscaling is the last resort, not the first.
    """
    pdf_path = api_world.tmp_path / "scanned.pdf"
    _write_scanned_pdf(pdf_path)
    pdf_hash = api_world.state.blob_store.put_file(pdf_path)
    with api_world.session_factory() as session:
        _required(session.get(Paper, "p1")).pdf_hash = pdf_hash
        session.commit()
    # Small enough that a PNG of the full-scale page busts it and a JPEG does not.
    monkeypatch.setattr(chat_tools_module, "VIEW_PAGE_MAX_BASE64_BYTES", 200_000)

    response = api_world.client.post(
        "/internal/chat-tools/view-page",
        json={"paper_id": "p1", "page": 1},
        headers={"X-Internal-Token": api_world.state.internal_token},
    )

    body = response.json()
    image = base64.b64decode(body["image_base64"])
    assert body["mime_type"] == "image/jpeg"
    assert image.startswith(b"\xff\xd8\xff")
    # The page was re-encoded, not shrunk: the full render scale is still in force.
    assert fitz.Pixmap(image).width == 600


def test_internal_chat_tools_require_shared_secret(api_world: ApiWorld) -> None:
    payload = {"paper_id": "p1", "query": "neural retrieval"}

    missing = api_world.client.post("/internal/chat-tools/search-paper", json=payload)
    wrong = api_world.client.post(
        "/internal/chat-tools/search-paper",
        json=payload,
        headers={"X-Internal-Token": "wrong"},
    )

    assert missing.status_code == 403
    assert wrong.status_code == 403


def test_unknown_chat_source_token_never_falls_back_to_latest(api_world: ApiWorld) -> None:
    registry = api_world.state.chat_source_registry
    registry.create("first")
    registry.create("latest")

    result = registry.register("unknown", [{"paper_id": "p2", "title": "Injected"}])

    assert result[0]["source_id"] == "S1"
    assert registry.entries["first"] == []
    assert registry.entries["latest"] == []


def test_pi_chat_streams_deltas_tools_and_cited_sources(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CannedPiChat:
        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            del session_id, recovery_prompt
            resolved_prompt = _resolve_prompt(prompt)
            assert "[1] methods" in resolved_prompt
            assert "Dense neural retrieval ranks papers." not in resolved_prompt
            assert "session_token=" not in resolved_prompt
            await _run_pi_callback(on_acquired)
            try:
                yield {
                    "type": "tool_start",
                    "tool": "search_paper",
                    "args_summary": '{"query":"method"}',
                }
                api_world.state.chat_source_registry.register_active(
                    [{"paper_id": "p1", "chunk_id": "c2", "text": "Dense neural retrieval."}]
                )
                yield {"type": "tool_result", "tool": "search_paper"}
                yield {"type": "text_delta", "text": "A grounded "}
                yield {"type": "text_delta", "text": "answer [S1]."}
                yield {"type": "done", "text": "A grounded answer [S1]."}
            finally:
                await _run_pi_callback(on_released)

        async def close(self) -> None:
            return None

    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = CannedPiChat()  # noqa: SLF001
    retrieve = Mock(wraps=api_world.state.retriever.retrieve)
    monkeypatch.setattr(api_world.state.retriever, "retrieve", retrieve)

    with api_world.client.stream(
        "POST",
        "/chat/stream",
        json={
            "paper_id": "p1",
            "messages": [{"role": "user", "content": "How does neural retrieval help?"}],
        },
    ) as response:
        events = _read_sse(response.iter_lines())

    names = [name for name, _payload in events]
    # The paper fits inline, so the first turn no longer pays for a prefetch.
    assert retrieve.call_count == 0
    assert names.index("tool_start") < names.index("answer_delta") < names.index("answer")
    assert names.count("answer_delta") == 2
    assert names[-1] == "done"
    answer = next(payload for name, payload in events if name == "answer")
    assert answer["text"] == "A grounded answer [S1]."
    sources = answer["sources"]
    citations = answer["citations"]
    assert isinstance(sources, list) and sources and isinstance(sources[0], dict)
    assert isinstance(citations, list) and citations and isinstance(citations[0], dict)
    assert sources[0]["source_id"] == "S1"
    assert citations[0]["marker"] == "S1"
    assert not api_world.state.chat_source_registry.entries


def test_conversation_crud_filters_and_archives(api_world: ApiWorld) -> None:
    paper = api_world.client.post("/conversations", json={"paper_id": "p1"})
    corpus = api_world.client.post("/v1/conversations", json={})

    assert paper.status_code == 200
    assert corpus.status_code == 200
    paper_id = paper.json()["id"]
    corpus_id = corpus.json()["id"]
    assert {item["id"] for item in api_world.client.get("/conversations").json()} >= {
        paper_id,
        corpus_id,
    }
    assert [
        item["id"]
        for item in api_world.client.get("/conversations", params={"paper_id": "p1"}).json()
    ] == [paper_id]
    assert [
        item["id"]
        for item in api_world.client.get("/conversations", params={"paper_id": ""}).json()
    ] == [corpus_id]
    assert api_world.client.post("/conversations", json={"paper_id": "missing"}).status_code == 404

    assert api_world.client.delete(f"/conversations/{paper_id}").json() == {"status": "archived"}
    assert paper_id not in {item["id"] for item in api_world.client.get("/conversations").json()}


def test_comparison_conversation_round_trips_its_papers(api_world: ApiWorld) -> None:
    created = api_world.client.post("/conversations", json={"paper_ids": ["p1", "p2"]})

    assert created.status_code == 200
    assert created.json()["paper_ids"] == ["p1", "p2"]
    conversation_id = created.json()["id"]
    # A comparison has no focused paper, so it carries its scope in paper_ids —
    # named after the papers it compares rather than left as "New conversation".
    listed = next(
        item
        for item in api_world.client.get("/conversations").json()
        if item["id"] == conversation_id
    )
    assert listed["paper_id"] is None
    assert listed["paper_ids"] == ["p1", "p2"]
    assert listed["title"] == "Comparing: Neural Retrieval vs Citation Graphs"


def test_corpus_listing_excludes_comparison_conversations(api_world: ApiWorld) -> None:
    """A comparison is pinned to its papers, so the corpus panel must not adopt it.

    Both rows have ``paper_id`` NULL. Listing the corpus scope on that alone would
    hand the newest comparison to a corpus conversation, whose prompt then forbids
    the corpus-wide search it exists to do.
    """
    corpus_id = api_world.client.post("/conversations", json={}).json()["id"]
    comparison_id = api_world.client.post(
        "/conversations", json={"paper_ids": ["p1", "p2"]}
    ).json()["id"]

    listed = [
        item["id"]
        for item in api_world.client.get("/conversations", params={"paper_id": ""}).json()
    ]

    assert listed == [corpus_id]
    assert comparison_id not in listed


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"paper_ids": ["p1"]}, id="one_paper_is_not_a_comparison"),
        pytest.param({"paper_ids": ["p1", "p2", "p3", "p4"]}, id="four_papers_exceeds_the_bound"),
        pytest.param({"paper_ids": ["p1", "p1"]}, id="a_paper_cannot_compare_with_itself"),
        pytest.param({"paper_ids": ["p1", "missing"]}, id="unknown_paper"),
        pytest.param({"paper_id": "p1", "paper_ids": ["p1", "p2"]}, id="two_scopes_at_once"),
    ],
)
def test_comparison_conversation_rejects_an_unsatisfiable_scope(
    api_world: ApiWorld, body: dict[str, object]
) -> None:
    assert api_world.client.post("/conversations", json=body).status_code == 422


def test_comparison_conversation_prompt_frames_the_papers_and_cites_across_them(
    api_world: ApiWorld,
) -> None:
    """The comparison turn: one system prompt naming the papers, and [S#] markers
    that resolve across all of them exactly as a corpus turn's do."""

    class ComparisonPiChat:
        def __init__(self, registry: object) -> None:
            self.registry = registry
            self.prompts: list[str] = []

        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            await _run_pi_callback(on_acquired)
            self.prompts.append(_resolve_prompt(prompt))
            try:
                yield {"type": "session", "session_id": "pi-session-cmp"}
                # What the pi extension's search_paper tool does per paper: hand
                # the passages to the active registry, which assigns the markers.
                for paper_id, chunk_id in (("p1", "p1-c1"), ("p2", "p2-c1")):
                    yield {
                        "type": "tool_start",
                        "tool": "search_paper",
                        "args_summary": json.dumps({"paper_id": paper_id, "query": "method"}),
                    }
                    cast(ChatSourceRegistry, self.registry).register_active(
                        [{"paper_id": paper_id, "chunk_id": chunk_id, "text": f"{paper_id} method"}]
                    )
                    yield {"type": "tool_result", "tool": "search_paper"}
                answer = "p1 embeds [S1]; p2 walks the graph [S2]."
                yield {"type": "text_delta", "text": answer}
                yield {"type": "done", "text": answer}
            finally:
                await _run_pi_callback(on_released)

        async def close(self) -> None:
            return None

    pi_chat = ComparisonPiChat(api_world.state.chat_source_registry)
    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = pi_chat  # noqa: SLF001
    conversation_id = api_world.client.post(
        "/conversations", json={"paper_ids": ["p1", "p2"]}
    ).json()["id"]

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "How do their methods differ?"},
    )
    events = _read_sse(response.iter_lines())

    prompt = pi_chat.prompts[0]
    assert "comparing exactly these 2 papers" in prompt
    for fragment in (
        "p1 — “Neural Retrieval” (Ada; 2024)",
        "p2 — “Citation Graphs” (Grace; 2022)",
        "Call search_paper once per paper",
        "Do not use search_corpus",
    ):
        assert fragment in prompt
    # A comparison declares its scope; it never preloads a focused paper.
    assert "Preloaded excerpts from the current paper" not in prompt

    answer = next(payload for name, payload in events if name == "answer")
    citations = cast(list[dict[str, object]], answer["citations"])
    assert [(item["marker"], item["paper_id"]) for item in citations] == [
        ("S1", "p1"),
        ("S2", "p2"),
    ]
    assert not api_world.state.chat_source_registry.entries

    # The stored transcript keeps those markers, and the comparison keeps its
    # name — the question does not rewrite the title of a named scope.
    messages = api_world.client.get(f"/conversations/{conversation_id}/messages").json()
    assert [source["source_id"] for source in messages[1]["sources"]] == ["S1", "S2"]
    with api_world.session_factory() as session:
        conversation = _required(session.get(Conversation, conversation_id))
        assert conversation.title == "Comparing: Neural Retrieval vs Citation Graphs"
        assert conversation.paper_ids == ["p1", "p2"]


def test_persistent_conversation_streams_and_rehydrates_messages(api_world: ApiWorld) -> None:
    class ConversationPiChat:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            await _run_pi_callback(on_acquired)
            prompt = _resolve_prompt(prompt)
            session_id = _resolve_optional_prompt(session_id)
            recovery_prompt = _resolve_optional_prompt(recovery_prompt)
            self.calls.append(
                {
                    "prompt": prompt,
                    "session_id": session_id,
                    "recovery_prompt": recovery_prompt,
                }
            )
            try:
                if session_id is None:
                    yield {"type": "session", "session_id": "pi-session-1"}
                yield {
                    "type": "tool_start",
                    "tool": "search_paper",
                    "args_summary": '{"query":"method"}',
                }
                api_world.state.chat_source_registry.register_active(
                    [{"paper_id": "p1", "chunk_id": "c2", "text": "Dense neural retrieval."}]
                )
                yield {"type": "tool_result", "tool": "search_paper"}
                answer = "First answer [S1]." if session_id is None else "Follow-up answer."
                yield {"type": "text_delta", "text": answer}
                yield {"type": "done", "text": answer}
            finally:
                await _run_pi_callback(on_released)

        async def close(self) -> None:
            return None

    pi_chat = ConversationPiChat()
    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = pi_chat  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={"paper_id": "p1"}).json()["id"]

    first = api_world.client.post(
        "/chat/stream",
        json={
            "conversation_id": conversation_id,
            "message": "Explain the method",
            "current_page": 12,
        },
    )
    second = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "What follows from that?"},
    )

    assert second.status_code == 200
    first_events = _read_sse(first.iter_lines())
    assert [name for name, _payload in first_events][-3:] == [
        "answer_delta",
        "answer",
        "done",
    ]
    first_prompt = str(pi_chat.calls[0]["prompt"])
    assert "Section outline" in first_prompt
    assert "PDF page 12 is currently in view" in first_prompt
    assert "Read it with read_page before searching" in first_prompt
    assert "Full text of the paper:" not in first_prompt
    assert "Preloaded excerpts" not in first_prompt
    assert "Dense neural retrieval ranks papers." not in first_prompt
    assert pi_chat.calls[1]["prompt"] == "What follows from that?"
    assert pi_chat.calls[1]["session_id"] == "pi-session-1"
    # The recovery prompt is thrown away unless a session switch fails, so it does
    # not rebuild the paper under the pi lock -- and it never advertises excerpts
    # or a full text that this turn did not actually load.
    recovery = str(pi_chat.calls[1]["recovery_prompt"])
    assert "Recovered conversation transcript" in recovery
    assert "Full text of the paper:" not in recovery
    assert "Preloaded excerpts" not in recovery
    assert "No relevant excerpts were found" not in recovery
    assert "call read_section with a section_index" in recovery

    messages = api_world.client.get(f"/conversations/{conversation_id}/messages").json()
    assert [(item["role"], item["text"]) for item in messages] == [
        ("user", "Explain the method"),
        ("assistant", "First answer [S1]."),
        ("user", "What follows from that?"),
        ("assistant", "Follow-up answer."),
    ]
    assert messages[1]["sources"][0]["source_id"] == "S1"
    assert [step["type"] for step in messages[1]["steps_summary"]] == [
        "tool_start",
        "tool_result",
    ]
    with api_world.session_factory() as session:
        conversation = session.get(Conversation, conversation_id)
        assert conversation is not None
        assert conversation.pi_session_id == "pi-session-1"
        assert conversation.title == "Explain the method"
        assert (
            session.scalar(
                select(ConversationMessage).where(
                    ConversationMessage.conversation_id == conversation_id
                )
            )
            is not None
        )


def test_conversation_citations_continue_numbering_across_turns(api_world: ApiWorld) -> None:
    class ContinuityPiChat:
        def __init__(self) -> None:
            self.turn = 0

        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            del recovery_prompt, on_released
            async with asyncio.Lock():
                await _run_pi_callback(on_acquired)
                prompt = _resolve_prompt(prompt)
                session_id = _resolve_optional_prompt(session_id)
                self.turn += 1
                if session_id is None:
                    assert "Recovered conversation transcript" not in prompt
                    assert "Preloaded excerpts" not in prompt
                    yield {"type": "session", "session_id": "continuity-session"}
                    registered = api_world.state.chat_source_registry.register_active(
                        [{"paper_id": "p1", "chunk_id": "first-tool", "text": "First evidence"}]
                    )
                    assert registered[0]["source_id"] == "S1"
                    answer = "First evidence [S1]."
                else:
                    assert prompt == "Follow up"
                    registered = api_world.state.chat_source_registry.register_active(
                        [{"paper_id": "p1", "chunk_id": "new-tool", "text": "New evidence"}]
                    )
                    assert registered[0]["source_id"] == "S2"
                    answer = "Prior cited [S1], new [S2]."
                yield {"type": "text_delta", "text": answer}
                yield {"type": "done", "text": answer}

        async def close(self) -> None:
            return None

    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = ContinuityPiChat()  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={"paper_id": "p1"}).json()["id"]

    api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "First question"},
    )
    follow_up = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Follow up"},
    )

    answer = next(
        payload for name, payload in _read_sse(follow_up.iter_lines()) if name == "answer"
    )
    answer_sources = answer["sources"]
    assert isinstance(answer_sources, list)
    assert all(isinstance(source, dict) for source in answer_sources)
    assert [(source["source_id"], source["chunk_id"]) for source in answer_sources] == [
        ("S1", "first-tool"),
        ("S2", "new-tool"),
    ]
    with api_world.session_factory() as session:
        assistants = session.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id,
                ConversationMessage.role == "assistant",
            )
            .order_by(ConversationMessage.created_at)
        ).all()

    assert assistants[0].sources is not None
    first_sources = {source["source_id"]: source for source in assistants[0].sources}
    assert set(first_sources) == {"S1"}
    assert first_sources["S1"]["cited"] is True
    assert assistants[1].sources is not None
    second_sources = {source["source_id"]: source for source in assistants[1].sources}
    assert set(second_sources) == {"S1", "S2"}
    assert second_sources["S1"]["cited"] is True
    assert second_sources["S2"]["cited"] is True


async def test_conversation_registry_lifetime_is_serialized(api_world: ApiWorld) -> None:
    class LockedPiChat:
        def __init__(self) -> None:
            self.lock = asyncio.Lock()
            self.turn = 0

        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            del prompt, session_id, recovery_prompt, on_released
            async with self.lock:
                await _run_pi_callback(on_acquired)
                self.turn += 1
                chunk_id = f"tool-{self.turn}"
                source = api_world.state.chat_source_registry.register_active(
                    [{"paper_id": "p1", "chunk_id": chunk_id, "text": chunk_id}]
                )[0]
                await asyncio.sleep(0.01)
                yield {"type": "session", "session_id": "serialized-session"}
                yield {"type": "done", "text": f"Answer [{source['source_id']}]."}

    conversation_id = api_world.client.post("/conversations", json={}).json()["id"]

    async def collect(question: str):
        return [
            event
            async for event in conversation_chat_events(
                conversation_id=conversation_id,
                paper=None,
                message=question,
                current_page=None,
                pi_chat=locked_pi,
                source_registry=api_world.state.chat_source_registry,
                session_factory=api_world.state.session_factory,
            )
        ]

    locked_pi = LockedPiChat()
    first, second = await asyncio.gather(collect("one"), collect("two"))
    first_answer = next(payload for name, payload in first if name == "answer")
    second_answer = next(payload for name, payload in second if name == "answer")
    first_sources = first_answer["sources"]
    second_sources = second_answer["sources"]
    assert isinstance(first_sources, list) and first_sources
    assert isinstance(second_sources, list) and second_sources
    assert isinstance(first_sources[0], dict)
    assert isinstance(second_sources[0], dict)
    assert first_sources[0]["chunk_id"] == "tool-1"
    assert second_sources[0]["chunk_id"] == "tool-2"
    assert first_sources[0]["source_id"] == "S1"
    assert second_sources[0]["source_id"] == "S2"
    assert conversation_id not in api_world.state.chat_source_registry.entries


def test_empty_conversation_with_session_still_gets_first_turn_context(
    api_world: ApiWorld,
) -> None:
    class CapturingPiChat:
        def __init__(self) -> None:
            self.prompt = ""

        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            del recovery_prompt, on_released
            await _run_pi_callback(on_acquired)
            self.prompt = _resolve_prompt(prompt)
            session_id = _resolve_optional_prompt(session_id)
            assert session_id == "stranded-session"
            yield {"type": "done", "text": "Recovered first turn."}

        async def close(self) -> None:
            return None

    api_world.state.settings.llm_provider = "pi"
    pi_chat = CapturingPiChat()
    api_world.state._pi_rpc_chat = pi_chat  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={"paper_id": "p1"}).json()["id"]
    with api_world.session_factory() as session:
        _required(session.get(Conversation, conversation_id)).pi_session_id = "stranded-session"
        session.commit()

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Retry first question"},
    )

    assert response.status_code == 200
    assert "focused paper's metadata and section outline" in pi_chat.prompt
    assert "Section outline" in pi_chat.prompt
    assert "Full text of the paper:" not in pi_chat.prompt
    assert "Dense neural retrieval ranks papers." not in pi_chat.prompt
    assert "Recovered conversation transcript" not in pi_chat.prompt


def test_conversation_chat_route_errors(api_world: ApiWorld) -> None:
    missing = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": "missing", "message": "Question"},
    )
    conversation_id = api_world.client.post("/conversations", json={}).json()["id"]
    api_world.client.delete(f"/conversations/{conversation_id}")
    archived = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Question"},
    )
    active_id = api_world.client.post("/conversations", json={}).json()["id"]
    non_pi = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": active_id, "message": "Question"},
    )

    assert missing.status_code == 404
    assert archived.status_code == 404
    assert non_pi.status_code == 400


def test_conversation_mid_turn_error_persists_no_messages(api_world: ApiWorld) -> None:
    class ErrorPiChat:
        async def stream(
            self,
            prompt: PiPrompt,
            *,
            session_id: OptionalPiPrompt = None,
            recovery_prompt: OptionalPiPrompt = None,
            on_acquired: PiCallback | None = None,
            on_released: PiCallback | None = None,
        ) -> AsyncGenerator[dict[str, str], None]:
            del prompt, session_id, recovery_prompt, on_released
            await _run_pi_callback(on_acquired)
            yield {"type": "session", "session_id": "failed-session"}
            yield {"type": "text_delta", "text": "Partial"}
            yield {"type": "error", "message": "failed mid-turn"}

        async def close(self) -> None:
            return None

    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = ErrorPiChat()  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={}).json()["id"]
    with api_world.session_factory() as session:
        before = session.get(Conversation, conversation_id)
        assert before is not None
        created_at = before.created_at
        updated_at = before.updated_at

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Do not persist this"},
    )

    events = _read_sse(response.iter_lines())
    assert any(name == "error" for name, _payload in events)
    with api_world.session_factory() as session:
        conversation = session.get(Conversation, conversation_id)
        messages = session.scalars(
            select(ConversationMessage).where(
                ConversationMessage.conversation_id == conversation_id
            )
        ).all()
        assert messages == []
        assert conversation is not None
        assert conversation.title == "New conversation"
        assert conversation.created_at == created_at
        assert conversation.updated_at == updated_at


class _StaticPiChat:
    """Pi chat double that emits one ``done`` event with a fixed final text."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.recovery_prompt: str | None = None

    async def stream(
        self,
        prompt: PiPrompt,
        *,
        session_id: OptionalPiPrompt = None,
        recovery_prompt: OptionalPiPrompt = None,
        on_acquired: PiCallback | None = None,
        on_released: PiCallback | None = None,
    ) -> AsyncGenerator[dict[str, str], None]:
        del prompt, session_id, on_released
        await _run_pi_callback(on_acquired)
        self.recovery_prompt = _resolve_optional_prompt(recovery_prompt)
        yield {"type": "done", "text": self.text}

    async def close(self) -> None:
        return None


def _seed_messages(api_world: ApiWorld, conversation_id: str, turns: list[tuple[str, str]]) -> None:
    now = datetime.now(UTC)
    with api_world.session_factory() as session:
        for offset, (role, text) in enumerate(turns):
            session.add(
                ConversationMessage(
                    conversation_id=conversation_id,
                    role=role,
                    text=text,
                    created_at=now + timedelta(microseconds=offset),
                )
            )
        session.commit()


def test_conversation_empty_answer_errors_and_persists_nothing(api_world: ApiWorld) -> None:
    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = _StaticPiChat("   ")  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={}).json()["id"]

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Do not persist this"},
    )

    events = _read_sse(response.iter_lines())
    assert [name for name, _payload in events] == ["status", "error", "done"]
    error = next(payload for name, payload in events if name == "error")
    assert isinstance(error["message"], str) and error["message"]
    assert not any(name == "answer" for name, _payload in events)
    with api_world.session_factory() as session:
        messages = session.scalars(
            select(ConversationMessage).where(
                ConversationMessage.conversation_id == conversation_id
            )
        ).all()
        assert messages == []
        assert _required(session.get(Conversation, conversation_id)).title == "New conversation"


def test_conversation_retry_reuses_unanswered_user_message(api_world: ApiWorld) -> None:
    api_world.state.settings.llm_provider = "pi"
    api_world.state._pi_rpc_chat = _StaticPiChat("Answer at last.")  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={}).json()["id"]
    _seed_messages(api_world, conversation_id, [("user", "Retry me"), ("assistant", "")])

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Retry me"},
    )

    assert response.status_code == 200
    _read_sse(response.iter_lines())
    with api_world.session_factory() as session:
        messages = session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at, ConversationMessage.id)
        ).all()
    assert [(item.role, item.text) for item in messages] == [
        ("user", "Retry me"),
        ("assistant", "Answer at last."),
    ]


def test_conversation_history_skips_empty_assistant_messages(api_world: ApiWorld) -> None:
    api_world.state.settings.llm_provider = "pi"
    pi_chat = _StaticPiChat("Third answer.")
    api_world.state._pi_rpc_chat = pi_chat  # noqa: SLF001
    conversation_id = api_world.client.post("/conversations", json={}).json()["id"]
    _seed_messages(
        api_world,
        conversation_id,
        [
            ("user", "Old question"),
            ("assistant", ""),
            ("user", "Second question"),
            ("assistant", "Second answer"),
        ],
    )

    response = api_world.client.post(
        "/chat/stream",
        json={"conversation_id": conversation_id, "message": "Third question"},
    )

    assert response.status_code == 200
    _read_sse(response.iter_lines())
    recovery_prompt = _required(pi_chat.recovery_prompt)
    transcript = recovery_prompt.split("Recovered conversation transcript:\n", 1)[1]
    transcript = transcript.split("\n\nNew user question:", 1)[0]
    assert transcript.splitlines() == [
        "user: Old question",
        "user: Second question",
        "assistant: Second answer",
    ]


def _read_sse(lines: Iterable[str]) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    event_name: str | None = None
    for line in lines:
        if line.startswith("event: "):
            event_name = line.removeprefix("event: ")
        elif line.startswith("data: ") and event_name is not None:
            payload = cast(object, json.loads(line.removeprefix("data: ")))
            assert isinstance(payload, dict)
            events.append((event_name, cast(dict[str, object], payload)))
            event_name = None
    return events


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


def test_citations_recover_an_arxiv_id_for_unresolved_references(api_world: ApiWorld) -> None:
    """A ``Citation`` row has no arXiv column, so the id is recovered from the
    reference text or an arXiv DOI -- and reported as null when neither says
    anything, because the graph panel turns it into an "add from arXiv" button.
    """
    with api_world.session_factory() as session:
        session.add_all(
            [
                Citation(
                    citation_id="x-prose",
                    citing_paper_id="p1",
                    raw_reference="Vaswani et al. Attention is all you need. arXiv:1706.03762v5.",
                ),
                Citation(
                    citation_id="x-doi",
                    citing_paper_id="p1",
                    raw_reference="Doe et al. A preprint known only by its DOI. 2024.",
                    doi="10.48550/arXiv.2401.09999",
                ),
                Citation(
                    citation_id="x-nothing",
                    citing_paper_id="p1",
                    raw_reference="Roe. An unfindable technical report. 1998.",
                ),
            ]
        )
        session.commit()

    by_id = {row["citation_id"]: row for row in api_world.client.get("/papers/p1/citations").json()}

    assert by_id["x-prose"]["arxiv_id"] == "1706.03762"
    assert by_id["x-doi"]["arxiv_id"] == "2401.09999"
    assert by_id["x-nothing"]["arxiv_id"] is None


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


def test_chunks_endpoint_previews_in_reading_order(api_world: ApiWorld) -> None:
    body = "Dense retrieval. " * 40
    with api_world.session_factory() as session:
        session.add(
            Chunk(chunk_id="c9", paper_id="p1", section_name="results", chunk_index=2, text=body)
        )
        session.commit()

    rows = api_world.client.get("/papers/p1/chunks").json()

    assert [row["chunk_id"] for row in rows] == ["c1", "c2", "c9"]
    assert [row["section_name"] for row in rows] == ["abstract", "methods", "results"]
    assert rows[0]["preview"] == "Neural retrieval improves academic search."
    assert rows[0]["page_start"] is None
    # A long chunk is truncated, and the body is withheld unless asked for.
    assert len(rows[2]["preview"]) <= 241
    assert rows[2]["preview"].endswith("…")
    assert all(row["text"] is None for row in rows)

    full = api_world.client.get("/papers/p1/chunks", params={"full": "true"}).json()
    assert full[2]["text"] == body
    assert full[0]["preview"] == full[0]["text"]


def test_chunks_endpoint_404s_on_unknown_paper(api_world: ApiWorld) -> None:
    assert api_world.client.get("/papers/missing/chunks").status_code == 404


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
    shell = api_world.client.get("/").text
    drawer_js = _frontend_chunk(api_world, "drawer")
    assert 'id="drawer"' in shell
    assert "/citations" in drawer_js
    assert "/cited-by" in drawer_js


def test_frontend_loads_a_single_bundled_module(api_world: ApiWorld) -> None:
    shell = api_world.client.get("/").text

    assert '<script type="module" src="/static/js/app.js"></script>' in shell
    assert "vendor/d3" not in shell
    assert shell.count("<script") == 1


def test_frontend_bundles_lazy_pdfjs_and_worker(api_world: ApiWorld) -> None:
    app_js = api_world.client.get("/static/js/app.js").text
    worker_match = re.search(r'"(?P<url>/[^"]*pdf\.worker\.min[^"]*\.mjs)"', app_js)

    assert "/chat/stream" in _frontend_chunk(api_world, "chatpanel")
    assert worker_match is not None
    assert api_world.client.get(worker_match.group("url")).status_code == 200
    assert api_world.client.get("/static/vendor/pdfjs/pdf.min.mjs").status_code == 404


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


def _idempotent_echo_app(ttl_seconds: int, max_entries: int) -> tuple[FastAPI, list[int]]:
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


def _idempotent_db_app(
    engine: Engine, ttl_seconds: int = 300
) -> tuple[FastAPI, sessionmaker[Session], list[int]]:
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


def test_idempotency_db_ttl_expiry_overwrites() -> None:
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


def test_idempotency_memory_5xx_response_is_not_cached() -> None:
    app, calls = _idempotent_echo_app(ttl_seconds=300, max_entries=10)
    fail = {"on": True}

    @app.post("/maybe")
    def maybe(payload: dict) -> JSONResponse:
        del payload
        calls.append(1)
        return JSONResponse(
            {"calls": len(calls)},
            status_code=503 if fail["on"] else 200,
        )

    client = TestClient(app)

    failed = client.post("/maybe", json={"v": 1}, headers={"Idempotency-Key": "m1"})
    assert failed.status_code == 503

    # A 5xx must not be persisted; with the dependency healthy the same key
    # re-executes rather than replaying the 503.
    fail["on"] = False
    retried = client.post("/maybe", json={"v": 1}, headers={"Idempotency-Key": "m1"})
    assert retried.status_code == 200
    assert len(calls) == 2


def test_idempotency_db_concurrent_insert_race(monkeypatch) -> None:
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


def test_idempotency_db_lookup_skips_expired_rows_outside_cleanup_batch() -> None:
    """A row past its TTL is normally swept by the bounded opportunistic
    cleanup before the lookup even runs. This seeds >_CLEANUP_LIMIT other
    expired rows ahead of the target key so it survives that sweep and is
    instead caught by `_db_lookup`'s own `_is_expired` check.
    """
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    app, factory, calls = _idempotent_db_app(engine, ttl_seconds=60)
    stale = datetime.now(UTC) - timedelta(seconds=120)
    with factory() as session:
        for index in range(IdempotencyMiddleware._CLEANUP_LIMIT + 5):
            session.add(
                IdempotencyRecord(
                    key=f"filler-{index}",
                    method="POST",
                    path="/echo",
                    body_sha256="0" * 64,
                    status_code=200,
                    response_body=b"{}",
                    content_type="application/json",
                    created_at=stale,
                )
            )
        session.add(
            IdempotencyRecord(
                key="past-the-batch",
                method="POST",
                path="/echo",
                body_sha256="deadbeef",
                status_code=200,
                response_body=b'{"stale": true}',
                content_type="application/json",
                created_at=stale,
            )
        )
        session.commit()

    response = TestClient(app).post(
        "/echo", json={"fresh": 1}, headers={"Idempotency-Key": "past-the-batch"}
    )
    # Not swept by the batch cleanup, but still recognized as expired on
    # direct lookup: the handler re-executes rather than replaying the stale
    # cached body.
    assert response.status_code == 200
    assert response.json()["echo"] == {"fresh": 1}
    assert len(calls) == 1


def test_idempotency_db_store_race_where_winner_is_also_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The IntegrityError-recovery path treats an expired committed winner as
    if it were absent, so the racing request's own response is returned
    rather than replaying (or 409ing against) a stale row.
    """
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    app, factory, calls = _idempotent_db_app(engine)
    monkeypatch.setattr(IdempotencyMiddleware, "_db_lookup", lambda *a, **k: None)

    with factory() as session:
        session.add(
            IdempotencyRecord(
                key="race-expired-winner",
                method="POST",
                path="/echo",
                body_sha256="0" * 64,
                status_code=200,
                response_body=b'{"winner": true}',
                content_type="application/json",
                created_at=datetime.now(UTC) - timedelta(seconds=600),
            )
        )
        session.commit()

    response = TestClient(app).post(
        "/echo",
        json={"v": 1},
        headers={"Idempotency-Key": "race-expired-winner"},
    )
    assert response.status_code == 200
    assert response.json()["echo"] == {"v": 1}
    assert len(calls) == 1


def test_idempotency_memory_replay_and_conflict() -> None:
    app, calls = _idempotent_echo_app(ttl_seconds=300, max_entries=10)
    client = TestClient(app)
    headers = {"Idempotency-Key": "mem-replay"}

    first = client.post("/echo", json={"v": 1}, headers=headers)
    replay = client.post("/echo", json={"v": 1}, headers=headers)
    conflict = client.post("/echo", json={"v": 2}, headers=headers)

    assert first.json() == replay.json() == {"calls": 1}
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "IDEMPOTENCY_CONFLICT"
    assert len(calls) == 1


def test_query_hash_ignores_unparsable_json_body(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/search",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    # FastAPI's own body parsing rejects it as a validation error; the
    # logging middleware's best-effort query hash must not raise first.
    assert response.status_code == 422


def test_find_query_recurses_through_nested_dicts_and_lists(
    api_world: ApiWorld, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()
    nested_in_dict = api_world.client.post(
        "/evaluate/synthesis",
        json={"results": [], "meta": {"filters": {"query": "nested-dict-secret"}}},
    )
    assert nested_in_dict.status_code == 200
    assert "nested-dict-secret" not in caplog.text
    assert any(getattr(r, "query_sha256", None) for r in caplog.records)

    caplog.clear()
    nested_in_list = api_world.client.post(
        "/evaluate/synthesis",
        json={"results": [], "meta": [{"other": 1}, {"query": "nested-list-secret"}]},
    )
    assert nested_in_list.status_code == 200
    assert "nested-list-secret" not in caplog.text
    assert any(getattr(r, "query_sha256", None) for r in caplog.records)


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


def test_frontend_links_external_sources(api_world: ApiWorld) -> None:
    drawer_js = _frontend_chunk(api_world, "drawer")
    assert "https://arxiv.org/abs/" in drawer_js
    assert "https://doi.org/" in drawer_js


def test_search_retrieve_synthesize_and_metrics(
    api_world: ApiWorld,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieve = Mock(wraps=api_world.state.retriever.retrieve)
    retrieve_with_diagnostics = Mock(wraps=api_world.state.retriever.retrieve_with_diagnostics)
    monkeypatch.setattr(api_world.state.retriever, "retrieve", retrieve)
    monkeypatch.setattr(
        api_world.state.retriever,
        "retrieve_with_diagnostics",
        retrieve_with_diagnostics,
    )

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
            "mode": "balanced",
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
    assert synthesized["search_run_id"]
    assert synthesized["retrieval_debug"]["retrieval_ms"] >= 0.0
    assert synthesized["retrieval_debug"]["synthesis_ms"] >= 0.0
    with api_world.session_factory() as session:
        synthesis_run = session.get(SearchRun, synthesized["search_run_id"])
        evidence = session.get(EvidencePackageRecord, synthesized["evidence_package_id"])
    assert synthesis_run is not None
    assert synthesis_run.query_hash == hashlib.sha256(b"neural retrieval").hexdigest()
    assert evidence is not None
    assert evidence.search_run_id == synthesized["search_run_id"]
    assert synthesis_run.operating_mode == "balanced"
    assert retrieve.call_args.kwargs["policy"] is BALANCED_POLICY
    assert all(
        call.kwargs["policy"] is BALANCED_POLICY
        for call in retrieve_with_diagnostics.call_args_list[:2]
    )
    assert retrieve_with_diagnostics.call_args_list[2].kwargs["policy"] is BALANCED_POLICY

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
    assert api_world.state.chunk_lookup("does-not-exist") is None
    assert api_world.state.chunk_lookup("424242") is None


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
    content = pdf_path.read_bytes()
    ok = api_world.client.post(
        "/ingest/upload",
        data={"title": "Uploaded PDF", "authors": "Ada Lovelace"},
        files={"file": ("tiny.pdf", content, "application/pdf")},
    )
    payload = ok.json()
    assert ok.status_code == 200
    assert payload["paper_id"]
    assert payload["chunks"] >= 1
    assert payload["indexed"] is True
    assert api_world.state.tfidf is not None
    assert api_world.state.tfidf.search("uploaded retrieval paper", k=1)
    assert api_world.state.index_manager.namespaces["general_papers"].index.count > 0
    assert (
        EmbeddingRegistry(api_world.state.settings.index_dir).entries["general_papers"]["count"] > 0
    )
    with api_world.session_factory() as session:
        paper = session.get(Paper, payload["paper_id"])
        assert paper is not None
        assert paper.pdf_hash == hashlib.sha256(content).hexdigest()
        assert paper.pdf_hash is not None
        assert api_world.state.blob_store.path_for(paper.pdf_hash).read_bytes() == content
    assert not (api_world.tmp_path / "uploads").exists()


@pytest.mark.parametrize(
    ("enabled", "expected_calls"),
    [(False, []), (True, ["External Reference"])],
    ids=["disabled", "enabled"],
)
def test_upload_reference_resolution_setting(
    enabled: bool,
    expected_calls: list[str],
    api_world: ApiWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver_calls: list[str] = []

    class FakeResolver:
        def resolve(self, reference: RawReference) -> RawReference:
            resolver_calls.append(reference.raw_text)
            return reference

    def fake_parse(pdf_path: Path, resolver: _ReferenceResolver | None = None) -> ParsedPaper:
        del pdf_path
        if resolver is not None:
            resolver.resolve(RawReference(raw_text="External Reference"))
        return ParsedPaper(sections=[Section(name="Abstract", text="Uploaded retrieval paper.")])

    monkeypatch.setattr(container_module, "ReferenceResolver", FakeResolver)
    monkeypatch.setattr(container_module, "parse_and_extract", fake_parse)
    api_world.state.settings.resolve_references_on_upload = enabled
    pdf_path = tmp_path / "reference-resolution.pdf"
    _write_pdf(pdf_path)

    with pdf_path.open("rb") as handle:
        response = api_world.client.post(
            "/ingest/upload",
            data={"title": "Upload Resolution Setting"},
            files={"file": ("reference-resolution.pdf", handle.read(), "application/pdf")},
        )

    assert response.status_code == 200
    assert resolver_calls == expected_calls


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
    api_world: ApiWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sciquery.api.routes.ingest as ingest_module

    rebuilt = False
    original_rebuild = ingest_module._rebuild_vector_indexes

    def recording_rebuild(state: AppState) -> None:
        nonlocal rebuilt
        rebuilt = True
        original_rebuild(state)

    monkeypatch.setattr(ingest_module, "_rebuild_vector_indexes", recording_rebuild)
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
    assert rebuilt is True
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
    assert _mode(RetrievalMode.hybrid, expand_citations=False) == RetrievalMode.ablation_no_graph
    assert (
        _mode(RetrievalMode.graph_expanded, expand_citations=False) == RetrievalMode.graph_expanded
    )
    assert _mode(RetrievalMode.citation_only, expand_citations=False) == RetrievalMode.citation_only
    assert _mode(RetrievalMode.semantic_only, expand_citations=True) == RetrievalMode.semantic_only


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


def test_co_citing_endpoint_returns_empty_when_graph_absent(api_world: ApiWorld) -> None:
    empty_state = AppState(
        settings=api_world.state.settings,
        session_factory=api_world.session_factory,
        graph=NetworkXKnowledgeGraph(),
        retriever=api_world.state.retriever,
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )
    client = TestClient(create_app(empty_state))
    response = client.get("/graph/co-citing", params={"papers": "p1,p2"})
    assert response.status_code == 200
    assert response.json() == []


def test_rebuild_graph_endpoint_returns_node_and_edge_counts(api_world: ApiWorld) -> None:
    response = api_world.client.post("/graph/rebuild")
    assert response.status_code == 200
    body = response.json()
    assert body["nodes"] == 4
    assert body["edges"] >= 3


def test_graph_explore_with_empty_graph_returns_db_metadata_and_no_edges(
    api_world: ApiWorld,
) -> None:
    empty_state = AppState(
        settings=api_world.state.settings,
        session_factory=api_world.session_factory,
        graph=NetworkXKnowledgeGraph(),
        retriever=api_world.state.retriever,
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )
    client = TestClient(create_app(empty_state))

    overview = client.get("/graph/explore").json()
    assert overview == {"nodes": [], "edges": [], "clusters": [], "truncated": False}

    with_seed = client.get("/graph/explore", params={"seed": "p1"}).json()
    assert with_seed["nodes"][0]["paper_id"] == "p1"
    # Node metadata still comes from the DB even with an empty in-memory graph;
    # only the graph-derived citation counts fall back to zero.
    assert with_seed["nodes"][0]["title"] == "Neural Retrieval"
    assert with_seed["nodes"][0]["in_citations"] == 0
    assert with_seed["nodes"][0]["out_citations"] == 0
    assert with_seed["edges"] == []


def test_graph_explore_ego_seed_absent_from_graph_returns_seed_only(
    api_world: ApiWorld,
) -> None:
    # A paper that exists in the DB but was never added to the in-memory graph
    # node set at all (distinct from a graph node with zero edges).
    with api_world.session_factory() as session:
        session.add(Paper(paper_id="ungraphed", title="Ungraphed Paper", source="upload"))
        session.commit()

    data = api_world.client.get("/graph/explore", params={"seed": "ungraphed", "depth": 1}).json()
    assert [node["paper_id"] for node in data["nodes"]] == ["ungraphed"]
    assert data["edges"] == []
    assert data["truncated"] is False


def test_graph_explore_hydrates_graph_only_node_without_db_row(
    api_world: ApiWorld,
) -> None:
    api_world.state.graph.add_paper_node("ghost-paper", title="Ghost", year=2020)
    api_world.state.graph.add_citation_edge("p1", "ghost-paper")

    data = api_world.client.get("/graph/explore", params={"seed": "p1", "depth": 1}).json()

    ghost = next(node for node in data["nodes"] if node["paper_id"] == "ghost-paper")
    # The node exists in the graph but has no `Paper` row, so every DB-sourced
    # field is null rather than raising.
    assert ghost["title"] is None
    assert ghost["year"] is None
    assert ghost["doi"] is None


def test_graph_explore_edge_confidence_defaults_to_one_without_score_attrs(
    api_world: ApiWorld,
) -> None:
    from sciquery.graph.knowledge_graph import CITES

    # Bypass add_citation_edge (which always sets a confidence) to add a raw
    # CITES edge with no confidence/weight/score attribute at all.
    api_world.state.graph.graph.add_edge("p1", "p4", key=CITES, edge_type=CITES)
    data = api_world.client.get(
        "/graph/explore", params={"seed": "p1", "depth": 1, "edge_types": "citation"}
    ).json()
    unscored = next(
        edge for edge in data["edges"] if edge["source"] == "p1" and edge["target"] == "p4"
    )
    assert unscored["confidence"] == 1.0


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


@pytest.mark.parametrize(
    ("registry_payload", "settings_overrides", "embedder_factory", "match"),
    [
        pytest.param(
            {"chunks": {"model_name": "old-model", "dim": len(TERMS), "version": 1, "count": 4}},
            {"paper_embedding_model": "new-model"},
            lambda: _registry_embedders(),
            "old-model",
            id="chunk-model",
        ),
        pytest.param(
            {
                "chunks": {
                    "model_name": "fake-api-embedder",
                    "dim": len(TERMS) + 5,
                    "version": 1,
                    "count": 4,
                }
            },
            {},
            lambda: _registry_embedders(target_dim=len(TERMS)),
            "dim",
            id="configured-dim",
        ),
        pytest.param(
            {
                "chunks": {
                    "model_name": "fake-api-embedder",
                    "dim": len(TERMS) + 1,
                    "version": 1,
                    "count": 4,
                }
            },
            {},
            lambda: _registry_embedders(),
            "registry dim",
            id="loaded-dim",
        ),
        pytest.param(
            {
                "general_papers": {
                    "model_name": "old-general-model",
                    "dim": 4,
                    "version": 1,
                    "count": 1,
                }
            },
            {"general_embedding_model": "new-general-model"},
            lambda: _registry_embedders(include_general=True),
            "general_papers",
            id="general-model",
        ),
    ],
)
def test_index_registry_mismatch_raises_clear_error(
    api_world: ApiWorld,
    tmp_path: Path,
    registry_payload: dict[str, dict[str, object]],
    settings_overrides: dict[str, object],
    embedder_factory: Callable[[], tuple[FakeEmbedder, FakeEmbedder | None]],
    match: str,
) -> None:
    index_dir = tmp_path / re.sub(r"[^a-z]+", "-", match)
    api_world.state.index_manager.save_all(index_dir)
    if "general_papers" in registry_payload:
        (index_dir / "general_papers").mkdir(parents=True, exist_ok=True)
    (index_dir / "embedding_registry.json").write_text(
        json.dumps(registry_payload),
        encoding="utf-8",
    )
    embedder, general_embedder = embedder_factory()
    state = AppState(
        settings=Settings.model_validate(
            {
                "db_url": "sqlite:///:memory:",
                "data_dir": str(tmp_path),
                "index_dir": str(index_dir),
                "llm_provider": "mock",
                **settings_overrides,
            }
        ),
        session_factory=api_world.session_factory,
        embedder=embedder,
        general_embedder=general_embedder,
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )

    with pytest.raises(ComponentUnavailable, match=match):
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
    compatible_provider = compatible_state.llm_provider
    assert isinstance(compatible_provider, OpenAICompatibleProvider)
    assert compatible_provider.model == "gpt-4o-mini"


def test_anthropic_provider_requires_key(tmp_path: Path) -> None:
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="anthropic",
            anthropic_api_key=None,
        )
    )
    with pytest.raises(ComponentUnavailable, match="SCIQUERY_ANTHROPIC_API_KEY"):
        _ = state.llm_provider


def test_build_index_manager_recovers_from_corrupt_id_map(
    api_world: ApiWorld, tmp_path: Path
) -> None:
    index_dir = tmp_path / "corrupt-index"
    api_world.state.index_manager.save_all(index_dir)
    (index_dir / "chunks" / "id_map.json").write_text("{not valid json", encoding="utf-8")

    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(index_dir),
            llm_provider="mock",
        ),
        session_factory=api_world.session_factory,
        embedder=FakeEmbedder(),
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )

    # Must not raise: the corrupt id_map is swallowed. The vector index for
    # "chunks" loads before the id_map is read, so its raw vectors are already
    # in place, but the id map itself never populated.
    manager = state.index_manager
    assert manager.namespaces["chunks"].entity_to_int == {}


def test_bm25_and_tfidf_properties_load_from_disk(api_world: ApiWorld, tmp_path: Path) -> None:
    from sciquery.index import Bm25Index, TfidfKeywordIndex

    index_dir = tmp_path / "keyword-index"
    bm25 = Bm25Index()
    bm25.build(["c1"], ["neural retrieval text"])
    bm25.save(index_dir / "bm25")
    tfidf = TfidfKeywordIndex()
    tfidf.build(["c1"], ["neural retrieval text"])
    tfidf.save(index_dir / "tfidf")

    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(index_dir),
            llm_provider="mock",
        ),
        session_factory=api_world.session_factory,
        embedder=FakeEmbedder(),
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )

    assert state.bm25 is not None
    assert state.tfidf is not None


def test_keyword_index_properties_are_none_when_files_are_absent(
    api_world: ApiWorld, tmp_path: Path
) -> None:
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "missing-indexes"),
            llm_provider="mock",
        ),
        session_factory=api_world.session_factory,
        embedder=FakeEmbedder(),
        llm_provider=MockLLMProvider(["unused"]),
    )

    assert state.bm25 is None
    assert state.tfidf is None


def test_graph_property_returns_fresh_empty_graph_when_explicitly_none(
    api_world: ApiWorld,
) -> None:
    api_world.state.set_graph(None)
    graph = api_world.state.graph
    assert graph.graph.number_of_nodes() == 0


def test_metadata_lookup_and_citation_context_lookup_unknown_ids(
    api_world: ApiWorld,
) -> None:
    assert api_world.state.metadata_lookup("does-not-exist") is None
    assert api_world.state.citation_context_lookup("does-not-exist") is None

    with api_world.session_factory() as session:
        citation = session.scalar(select(Citation).limit(1))
    assert citation is not None
    context = api_world.state.citation_context_lookup(citation.citation_id)
    assert context is not None
    assert context["citation_id"] == citation.citation_id
    assert context["citing_paper_id"] == citation.citing_paper_id


def test_chunk_lookup_falls_back_to_embedding_id(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            Chunk(
                chunk_id="c-embed-lookup",
                paper_id="p1",
                section_name="extra",
                chunk_index=100,
                text="lookup by embedding id",
                embedding_id=999,
            )
        )
        session.commit()

    found = api_world.state.chunk_lookup("999")
    assert found is not None
    assert found["chunk_id"] == "c-embed-lookup"


def test_adapter_for_builds_each_supported_source_without_override(
    api_world: ApiWorld,
) -> None:
    from sciquery.ingestion import (
        ArxivAdapter,
        CrossrefAdapter,
        LocalPdfAdapter,
        OpenAlexAdapter,
        SemanticScholarAdapter,
    )

    state = AppState(
        settings=api_world.state.settings,
        session_factory=api_world.session_factory,
        embedder=FakeEmbedder(),
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )
    assert isinstance(state.adapter_for("arxiv"), ArxivAdapter)
    assert isinstance(state.adapter_for("semantic_scholar"), SemanticScholarAdapter)
    assert isinstance(state.adapter_for("crossref"), CrossrefAdapter)
    assert isinstance(state.adapter_for("openalex"), OpenAlexAdapter)
    assert isinstance(state.adapter_for("local"), LocalPdfAdapter)
    assert isinstance(state.adapter_for("local_pdf"), LocalPdfAdapter)


def test_maybe_reload_indexes_second_check_short_circuits_on_race(
    api_world: ApiWorld,
) -> None:
    real_read_token = api_world.state._read_index_token
    calls = {"count": 0}

    def _racing_read_token():
        calls["count"] += 1
        token = real_read_token() or "generation-a"
        if calls["count"] == 2:
            # Simulate another thread having already applied this exact token
            # while we were waiting on the reload lock.
            api_world.state._index_generation = token
        return token

    api_world.state._index_generation = "stale-generation"
    api_world.state._read_index_token = _racing_read_token
    reload_called = {"value": False}
    original_reload = api_world.state._reload_indexes_from_disk

    def _tracking_reload(token):
        reload_called["value"] = True
        return original_reload(token)

    api_world.state._reload_indexes_from_disk = _tracking_reload

    api_world.state._maybe_reload_indexes()

    assert reload_called["value"] is False


def test_task_queue_client_is_none_when_not_configured_for_rq(
    api_world: ApiWorld,
) -> None:
    api_world.state.settings.task_queue = "background"
    assert (
        AppState(
            settings=api_world.state.settings,
            session_factory=api_world.session_factory,
            embedder=FakeEmbedder(),
            llm_provider=MockLLMProvider(["unused [S1]."]),
        ).task_queue_client
        is None
    )


def test_task_queue_client_builds_rq_queue_when_configured(
    api_world: ApiWorld,
) -> None:
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(api_world.tmp_path),
            index_dir=str(api_world.tmp_path / "rq-index"),
            llm_provider="mock",
            task_queue="rq",
        ),
        session_factory=api_world.session_factory,
        embedder=FakeEmbedder(),
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )
    # redis-py/rq connections are lazy, so constructing the client does not
    # require a live Redis server.
    client = state.task_queue_client
    assert client is not None
    assert client.name == "ingestion"


def test_add_paper_to_graph_missing_paper_returns_graph_unchanged(
    api_world: ApiWorld,
) -> None:
    before_nodes = set(api_world.state.graph.graph.nodes)
    graph = api_world.state.add_paper_to_graph("does-not-exist")
    assert set(graph.graph.nodes) == before_nodes


def test_add_paper_to_graph_skips_low_confidence_citation_edge(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        session.add(
            Citation(
                citing_paper_id="p1",
                cited_paper_id="p4",
                resolution_confidence=0.01,
            )
        )
        session.commit()
    api_world.state.settings.citation_confidence_threshold = 0.7

    graph = api_world.state.add_paper_to_graph("p1")

    assert not any(
        target == "p4" and key == CITES
        for _, target, key in graph.graph.edges(keys=True)
        if _ == "p1"
    )


def test_default_parser_toggles_on_reference_resolution_setting(tmp_path: Path) -> None:
    from sciquery.parsing import parse_and_extract

    disabled = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index-a"),
            llm_provider="mock",
            enable_reference_resolution=False,
        )
    )
    assert disabled.parser is parse_and_extract

    enabled = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index-b"),
            llm_provider="mock",
            enable_reference_resolution=True,
        )
    )
    assert enabled.parser is not parse_and_extract
    pdf_path = tmp_path / "resolution-default.pdf"
    _write_pdf(pdf_path, "Abstract\nDefault parser closure text.")
    parsed = enabled.parser(pdf_path)
    assert parsed.sections


def test_semantic_similarity_pairs_empty_when_index_or_corpus_empty(
    fresh_db: Settings,
) -> None:
    from sciquery.models import Base

    state = AppState(settings=fresh_db, embedder=FakeEmbedder())
    with state.session_factory() as session:
        Base.metadata.create_all(session.get_bind())
        # Empty index, empty corpus: both early-return branches apply.
        assert state._semantic_similarity_pairs(session) == []


def test_semantic_similarity_pairs_empty_when_corpus_has_no_papers(
    fresh_db: Settings,
) -> None:
    from sciquery.models import Base

    state = AppState(settings=fresh_db, embedder=FakeEmbedder())
    with state.session_factory() as session:
        Base.metadata.create_all(session.get_bind())

    # A vector exists in the index (so the index-empty guard does not fire),
    # but the DB has zero Paper rows.
    state.index_manager.add_papers(["ghost"], np.zeros((1, 1), dtype=np.float32))
    with state.session_factory() as session:
        assert state._semantic_similarity_pairs(session) == []


@pytest.mark.parametrize("seeded_vector_ids", [[], ["indexed"]], ids=["empty", "other-paper"])
def test_add_semantic_edges_for_paper_noop_without_target_vector(
    fresh_db: Settings, seeded_vector_ids: list[str]
) -> None:
    from sciquery.models import Base, Paper

    state = AppState(settings=fresh_db, embedder=FakeEmbedder())
    with state.session_factory() as session:
        Base.metadata.create_all(session.get_bind())
        session.add(Paper(paper_id="target", title="Target Paper", source="upload"))
        for paper_id in seeded_vector_ids:
            session.add(Paper(paper_id=paper_id, title="Indexed Paper", source="upload"))
        session.commit()

    if seeded_vector_ids:
        state.index_manager.add_papers(
            seeded_vector_ids,
            np.zeros((len(seeded_vector_ids), 1), dtype=np.float32),
        )
    graph = state.add_paper_to_graph("target")
    assert graph.graph.number_of_edges() == 0


def test_citation_confidence_fallback_chain() -> None:
    from sciquery.api.container import _citation_confidence
    from sciquery.parsing.resolve import UNKNOWN_CITATION_CONFIDENCE

    extraction_only = Citation(
        citing_paper_id="p1",
        cited_paper_id="p2",
        resolution_confidence=None,
        extraction_confidence=0.42,
    )
    unknown = Citation(
        citing_paper_id="p1",
        cited_paper_id="p2",
        resolution_confidence=None,
        extraction_confidence=None,
    )
    assert _citation_confidence(extraction_only) == pytest.approx(0.42)
    assert _citation_confidence(unknown) == UNKNOWN_CITATION_CONFIDENCE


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
    assert {"top_1_rate", "top_5_rate", "top_10_rate", "mrr"} <= set(consistency["metrics"])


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


def test_evaluate_retrieval_beir_requires_dataset_dir(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/retrieval",
        json={"benchmark": "beir", "mode": "semantic_only", "k": 2},
    )
    assert response.status_code == 422
    assert "dataset_dir is required for BEIR" in response.json()["detail"]


def test_evaluate_retrieval_rejects_unsupported_benchmark(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/retrieval",
        json={"benchmark": "not-a-real-benchmark", "mode": "semantic_only", "k": 2},
    )
    assert response.status_code == 422
    assert "Unsupported retrieval benchmark" in response.json()["detail"]


def test_evaluate_retrieval_citation_pairs_benchmark(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/retrieval",
        json={"benchmark": "citation_pairs", "mode": "semantic_only", "k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert "num_queries" in body["metrics"]


def test_evaluate_retrieval_404_for_unknown_corpus_snapshot(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/retrieval",
        json={
            "benchmark": "citation_pairs",
            "mode": "semantic_only",
            "k": 2,
            "corpus_snapshot_id": "does-not-exist",
        },
    )
    assert response.status_code == 404


def test_corpus_snapshot_defaults_to_all_papers_when_ids_omitted(
    api_world: ApiWorld,
) -> None:
    response = api_world.client.post("/evaluate/corpus-snapshots", json={"name": "full-corpus"})
    assert response.status_code == 200
    body = response.json()
    with api_world.session_factory() as session:
        all_ids = sorted(session.scalars(select(Paper.paper_id)).all())
    assert body["member_count"] == len(all_ids)
    assert body["sealed"] is False


def test_corpus_snapshot_rejects_unknown_paper_ids(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/evaluate/corpus-snapshots",
        json={"name": "partial", "paper_ids": ["p1", "does-not-exist"]},
    )
    assert response.status_code == 422
    assert "does-not-exist" in response.json()["detail"]


def test_corpus_snapshot_seal_and_reject_double_seal(api_world: ApiWorld) -> None:
    created = api_world.client.post(
        "/evaluate/corpus-snapshots", json={"name": "sealable", "paper_ids": ["p1"]}
    ).json()

    sealed = api_world.client.post(f"/evaluate/corpus-snapshots/{created['snapshot_id']}/seal")
    assert sealed.status_code == 200
    assert sealed.json()["sealed"] is True
    assert sealed.json()["sealed_at"] is not None

    double = api_world.client.post(f"/evaluate/corpus-snapshots/{created['snapshot_id']}/seal")
    assert double.status_code == 409


def test_corpus_snapshot_seal_404_for_unknown_snapshot(api_world: ApiWorld) -> None:
    response = api_world.client.post("/evaluate/corpus-snapshots/does-not-exist/seal")
    assert response.status_code == 404


def test_corpus_snapshot_list_returns_newest_first(api_world: ApiWorld) -> None:
    first = api_world.client.post(
        "/evaluate/corpus-snapshots", json={"name": "first", "paper_ids": ["p1"]}
    ).json()
    second = api_world.client.post(
        "/evaluate/corpus-snapshots", json={"name": "second", "paper_ids": ["p2"]}
    ).json()

    listed = api_world.client.get("/evaluate/corpus-snapshots").json()
    ids = [row["snapshot_id"] for row in listed]
    assert ids.index(second["snapshot_id"]) < ids.index(first["snapshot_id"])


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
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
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


def _write_scanned_pdf(path: Path) -> None:
    """A page of photographic pixels -- the kind PNG stores badly and JPEG well."""
    size = 600
    ramp = np.linspace(0, 255, size, dtype=np.float32)
    grain = np.random.default_rng(0).normal(0, 6, size=(size, size))
    grey = np.clip((ramp[None, :] + ramp[:, None]) / 2 + grain, 0, 255).astype(np.uint8)
    pixmap = fitz.Pixmap(fitz.csRGB, size, size, np.repeat(grey[:, :, None], 3, 2).tobytes(), False)
    doc = fitz.open()
    page = doc.new_page(width=300, height=300)
    page.insert_image(page.rect, pixmap=pixmap)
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
    assert job["result"]["search_run_id"]
    assert job["result"]["evidence_package_id"]
    assert job["result"]["retrieval_debug"]["synthesis_ms"] >= 0.0
    with api_world.session_factory() as session:
        evidence = session.get(EvidencePackageRecord, job["result"]["evidence_package_id"])
    assert evidence is not None
    assert evidence.search_run_id == job["result"]["search_run_id"]

    # Privacy: the query text is not retained on the durable record; the hash is.
    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, job_id)
        assert row is not None
        assert row.query_text is None
        assert row.query_hash == hashlib.sha256(b"neural retrieval").hexdigest()
        assert row.finished_at is not None


def test_synthesis_job_stream_returns_terminal_result(api_world: ApiWorld) -> None:
    created = api_world.client.post(
        "/synthesize/jobs",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    )
    response = api_world.client.post(f"/synthesize/jobs/{created.json()['job_id']}/stream")

    events = _read_sse(response.iter_lines())
    assert events[-1][0] == "job"
    assert events[-1][1]["status"] == "completed"
    result = cast(dict[str, object], events[-1][1]["result"])
    assert str(result["answer"]).endswith("[S1].")


def test_synthesis_job_stream_unknown_job_is_404(api_world: ApiWorld) -> None:
    response = api_world.client.post("/synthesize/jobs/does-not-exist/stream")
    assert response.status_code == 404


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
        assert row is not None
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
        row = session.get(SynthesisJob, job_id)
        assert row is not None
        assert row.query_text is None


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
        assert row is not None
        assert row.status == "failed"
        assert row.query_text is None


def test_get_synthesis_job_returns_404_for_unknown_job(api_world: ApiWorld) -> None:
    assert api_world.client.get("/synthesize/jobs/does-not-exist").status_code == 404


def test_search_swallows_index_revision_lookup_failure(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `_read_index_token` is also called once per request from inside the
    # `retriever` property's reload check; only the *later* call made directly
    # by the search route's revision lookup should be made to fail here.
    real_read_token = api_world.state._read_index_token
    calls = {"count": 0}

    def _flaky():
        calls["count"] += 1
        if calls["count"] == 1:
            return real_read_token()
        raise RuntimeError("token read failed")

    monkeypatch.setattr(api_world.state, "_read_index_token", _flaky)
    response = api_world.client.post("/search", json={"query": "neural retrieval", "top_k": 1})
    assert response.status_code == 200
    assert response.json()["revisions"]["index_revision"] is None


def test_search_swallows_search_run_persistence_failure(
    api_world: ApiWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FailingSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def add(self, _obj):
            pass

        def commit(self):
            raise RuntimeError("db unavailable")

    # `_session_factory` is a plain instance attribute (the `session_factory`
    # property only lazily builds it once and then returns it as-is), so it
    # can be swapped directly without touching the read-only property.
    monkeypatch.setattr(api_world.state, "_session_factory", lambda: _FailingSession())
    response = api_world.client.post("/search", json={"query": "neural retrieval", "top_k": 1})
    assert response.status_code == 200
    assert response.json()["search_run_id"] is None


def test_cancel_synthesis_job_404_for_unknown_job(api_world: ApiWorld) -> None:
    response = api_world.client.post("/synthesize/jobs/does-not-exist/cancel")
    assert response.status_code == 404


def test_cancel_synthesis_job_running_flags_cancel_requested_without_changing_status(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-running",
                status="running",
                query_hash=hashlib.sha256(b"q").hexdigest(),
                query_text="in flight",
                params={"retrieval_mode": "hybrid", "top_k": 3},
                started_at=datetime.now(UTC),
            )
        )
        session.commit()

    response = api_world.client.post("/synthesize/jobs/synth-running/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, "synth-running")
        assert row is not None
        assert row.cancel_requested is True
        assert row.status == "running"


def test_cancel_synthesis_job_terminal_status_is_unchanged(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-done",
                status="completed",
                query_hash=hashlib.sha256(b"q").hexdigest(),
                params={"retrieval_mode": "hybrid", "top_k": 3},
                result={"answer": "done"},
            )
        )
        session.commit()

    response = api_world.client.post("/synthesize/jobs/synth-done/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "completed"


def test_synthesis_terminal_commit_retries(api_world: ApiWorld) -> None:
    import sciquery.api.routes.search as search_routes

    attempts = 0
    real_factory = api_world.state.session_factory

    class FlakySession:
        def __init__(self) -> None:
            self.session = real_factory()

        def __enter__(self):
            self.session.__enter__()
            return self

        def __exit__(self, *args):
            return self.session.__exit__(*args)

        def get(self, *args):
            return self.session.get(*args)

        def commit(self) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("database is locked")
            self.session.commit()

    with real_factory() as session:
        session.add(SynthesisJob(job_id="synth-retry", status="running", query_hash="hash"))
        session.commit()

    original_factory = api_world.state._session_factory
    api_world.state._session_factory = FlakySession
    try:
        search_routes._commit_synthesis_job(  # noqa: SLF001
            api_world.state, "synth-retry", lambda job: setattr(job, "status", "completed")
        )
    finally:
        api_world.state._session_factory = original_factory

    with real_factory() as session:
        row = session.get(SynthesisJob, "synth-retry")
        assert row is not None and row.status == "completed"
    assert attempts == 2


def test_run_synthesis_job_skips_already_claimed_job(api_world: ApiWorld) -> None:
    from sciquery.api.routes.search import _run_synthesis_job

    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-already-cancelled",
                status="cancelled",
                query_hash=hashlib.sha256(b"q").hexdigest(),
                params={"retrieval_mode": "hybrid", "top_k": 3},
                finished_at=datetime.now(UTC),
            )
        )
        session.commit()

    # Must be a no-op: a non-pending job is never (re)run.
    _run_synthesis_job(api_world.state, "synth-already-cancelled")

    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, "synth-already-cancelled")
        assert row is not None
        assert row.status == "cancelled"


def test_run_synthesis_job_cancels_mid_flight_before_provider_call(
    api_world: ApiWorld,
) -> None:
    from sciquery.api.routes.search import _run_synthesis_job

    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-race-cancel",
                status="pending",
                query_hash=hashlib.sha256(b"neural retrieval").hexdigest(),
                query_text="neural retrieval",
                params={"retrieval_mode": "hybrid", "top_k": 3},
                # Cancellation "arrived" before the runner even claimed the job.
                cancel_requested=True,
            )
        )
        session.commit()

    _run_synthesis_job(api_world.state, "synth-race-cancel")

    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, "synth-race-cancel")
        assert row is not None
        assert row.status == "cancelled"
        assert row.query_text is None
        assert row.finished_at is not None


def test_run_synthesis_job_cancelled_after_provider_call_persists_as_cancelled(
    api_world: ApiWorld,
) -> None:
    from sciquery.api.routes.search import _run_synthesis_job

    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-race-late-cancel",
                status="pending",
                query_hash=hashlib.sha256(b"neural retrieval").hexdigest(),
                query_text="neural retrieval",
                params={"retrieval_mode": "hybrid", "top_k": 3},
            )
        )
        session.commit()

    class _CancellingDuringSynth:
        def synthesize(self, query, items, output_format):  # noqa: ANN001, ARG002
            with api_world.session_factory() as session:
                row = session.get(SynthesisJob, "synth-race-late-cancel")
                assert row is not None
                row.cancel_requested = True
                session.commit()
            return SynthesisResult(answer="unused", claims=[], sources=[], retrieval_debug={})

    api_world.state._synthesizer = _CancellingDuringSynth()
    _run_synthesis_job(api_world.state, "synth-race-late-cancel")

    with api_world.session_factory() as session:
        row = session.get(SynthesisJob, "synth-race-late-cancel")
        assert row is not None
        assert row.status == "cancelled"
        assert row.result is None


def test_run_synthesis_job_job_deleted_before_final_persist_is_a_noop(
    api_world: ApiWorld,
) -> None:
    from sciquery.api.routes.search import _run_synthesis_job

    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-deleted-mid-run",
                status="pending",
                query_hash=hashlib.sha256(b"neural retrieval").hexdigest(),
                query_text="neural retrieval",
                params={"retrieval_mode": "hybrid", "top_k": 3},
            )
        )
        session.commit()

    class _DeletingDuringSynth:
        def synthesize(self, query, items, output_format):  # noqa: ANN001, ARG002
            with api_world.session_factory() as session:
                session.delete(session.get(SynthesisJob, "synth-deleted-mid-run"))
                session.commit()
            return SynthesisResult(answer="unused", claims=[], sources=[], retrieval_debug={})

    api_world.state._synthesizer = _DeletingDuringSynth()
    # Must not raise even though the job row vanished mid-run.
    _run_synthesis_job(api_world.state, "synth-deleted-mid-run")

    with api_world.session_factory() as session:
        assert session.get(SynthesisJob, "synth-deleted-mid-run") is None


def test_synthesis_job_failure_code_covers_sciquery_error_and_generic_exception(
    api_world: ApiWorld,
) -> None:
    class _SciQueryRaisingSynth:
        def synthesize(self, query, items, output_format):  # noqa: ANN001, ARG002
            raise SciQueryError("JOB_NOT_RETRYABLE", detail="not retryable")

    api_world.state._synthesizer = _SciQueryRaisingSynth()
    created = api_world.client.post(
        "/synthesize/jobs",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    )
    job = api_world.client.get(f"/synthesize/jobs/{created.json()['job_id']}").json()
    assert job["failure_code"] == "JOB_NOT_RETRYABLE"

    class _GenericRaisingSynth:
        def synthesize(self, query, items, output_format):  # noqa: ANN001, ARG002
            raise ValueError("unexpected")

    api_world.state._synthesizer = _GenericRaisingSynth()
    created = api_world.client.post(
        "/synthesize/jobs",
        json={"query": "neural retrieval", "retrieval_mode": "hybrid", "top_k": 3},
    )
    job = api_world.client.get(f"/synthesize/jobs/{created.json()['job_id']}").json()
    assert job["failure_code"] == "INTERNAL_ERROR"


def test_synthesis_job_running_without_started_at_is_not_treated_as_stale(
    api_world: ApiWorld,
) -> None:
    with api_world.session_factory() as session:
        session.add(
            SynthesisJob(
                job_id="synth-no-start-time",
                status="running",
                query_hash=hashlib.sha256(b"q").hexdigest(),
                params={"retrieval_mode": "hybrid", "top_k": 3},
                started_at=None,
            )
        )
        session.commit()

    job = api_world.client.get("/synthesize/jobs/synth-no-start-time").json()
    assert job["status"] == "running"


def test_retrieve_filters_apply_top_level_source_venue_categories_and_years(
    api_world: ApiWorld,
) -> None:
    accepted = api_world.client.post(
        "/retrieve",
        json={
            "query": "neural retrieval",
            "retrieval_mode": "semantic_only",
            "top_k": 5,
            "source": "arxiv",
            "year_min": 2000,
            "year_max": 2030,
        },
    )
    assert accepted.status_code == 200
    assert {item["paper_id"] for item in accepted.json()} <= {"p1", "p4"}

    excluded = api_world.client.post(
        "/retrieve",
        json={
            "query": "neural retrieval",
            "retrieval_mode": "semantic_only",
            "top_k": 5,
            "source": "arxiv",
            "venue": "NeurIPS",
            "categories": ["cs.AI"],
            "year_min": 2000,
            "year_max": 2030,
        },
    )
    # Filters that exclude every candidate (no paper is venue="NeurIPS" with
    # category "cs.AI") legitimately return an empty result set -- the
    # contract under test is that the request is accepted and every filter
    # field is threaded through without error.
    assert excluded.status_code == 200
    assert excluded.json() == []


def test_search_accepts_structured_filters_block(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/search",
        json={
            "query": "neural retrieval",
            "top_k": 5,
            "filters": {"source": "arxiv"},
        },
    )
    assert response.status_code == 200
    assert {item["paper_id"] for item in response.json()["results"]} <= {"p1", "p4"}

    excluded = api_world.client.post(
        "/search",
        json={
            "query": "neural retrieval",
            "top_k": 5,
            "filters": {"source": "arxiv", "venue": "does-not-exist"},
        },
    )
    assert excluded.status_code == 200
    assert excluded.json()["results"] == []


def test_search_query_field_validator_rejects_whitespace_only_content(
    api_world: ApiWorld,
) -> None:
    # Raw length (6) clears the pydantic Field(min_length=3) constraint, but
    # the stripped content ("ab") is below QUERY_MIN_LENGTH, so the custom
    # validator -- not the Field constraint -- must be what rejects it.
    response = api_world.client.post("/search", json={"query": "  ab  ", "top_k": 1})
    assert response.status_code == 422
    assert "query must be between" in str(response.json()["errors"])


@pytest.mark.parametrize(
    ("marker", "args"),
    [
        pytest.param(_mark_failed, (RuntimeError("boom"),), id="failed"),
        pytest.param(_mark_cancelled, (), id="cancelled"),
    ],
)
def test_mark_missing_job_is_a_noop(
    api_world: ApiWorld,
    marker: Callable[..., None],
    args: tuple[object, ...],
) -> None:
    # Must not raise even though the job row does not exist.
    marker(api_world.state, "does-not-exist", *args)


def _frontend_chunk(api_world: ApiWorld, name: str) -> str:
    app_js = api_world.client.get("/static/js/app.js").text
    chunk = re.search(rf"chunks/{name}-[A-Za-z0-9_-]+\.js", app_js)
    assert chunk is not None
    return api_world.client.get(f"/static/js/{chunk.group()}").text


def test_frontend_initial_bundle_stays_below_budget(api_world: ApiWorld) -> None:
    app_js = api_world.client.get("/static/js/app.js").content
    assert len(app_js) < 60_000


def test_frontend_references_synthesis_jobs(api_world: ApiWorld) -> None:
    assert "/synthesize/jobs" in _frontend_chunk(api_world, "ask")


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
    "cluster",
}


def test_graph_explore_overview_shape(api_world: ApiWorld) -> None:
    data = api_world.client.get("/graph/explore").json()
    assert set(data.keys()) == {"nodes", "edges", "clusters", "truncated"}
    assert data["truncated"] is False

    ids = {n["paper_id"] for n in data["nodes"]}
    # Overview lists most-connected papers; isolated p4 is excluded.
    assert ids == {"p1", "p2", "p3"}
    for node in data["nodes"]:
        assert _NODE_KEYS <= set(node.keys())

    assert sum(cluster["size"] for cluster in data["clusters"]) == len(data["nodes"])
    assert {cluster["id"] for cluster in data["clusters"]} == {
        node["cluster"] for node in data["nodes"]
    }
    assert all(cluster["label"] for cluster in data["clusters"])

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


def test_graph_explore_clusters_are_deterministic(api_world: ApiWorld) -> None:
    first = api_world.client.get("/graph/explore").json()
    second = api_world.client.get("/graph/explore").json()

    assert first["nodes"] == second["nodes"]
    assert first["clusters"] == second["clusters"]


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


def test_graph_explore_frontend_uses_the_public_bundle(api_world: ApiWorld) -> None:
    shell = api_world.client.get("/").text
    assert 'data-view="graph"' in shell
    assert 'id="view-graph"' in shell
    assert "/graph/explore" in _frontend_chunk(api_world, "graph")
    assert api_world.client.get("/static/vendor/d3.v7.min.js").status_code == 404


# ---------------------------------------------------------------------------
# Claim chains: GET /graph/path
# ---------------------------------------------------------------------------

# Reuses api_world's graph (citations p1->p2, p3->p1, p3->p2; p4 isolated) plus
# its citation rows: x1 for p1->p2 and x2 for p3->p1. p3->p2 has no row.


def _claim_chain(
    api_world: ApiWorld, source: str, target: str, **params: object
) -> dict[str, object]:
    response = api_world.client.get("/graph/path", params={"from": source, "to": target, **params})
    assert response.status_code == 200
    return response.json()


def _hops(chain: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], chain["hops"])


def _paper_id(hop: dict[str, object], role: str) -> object:
    return cast(dict[str, object], hop[role])["paper_id"]


def test_claim_path_forward_hop_carries_citation_evidence(api_world: ApiWorld) -> None:
    assert _claim_chain(api_world, "p1", "p2") == {
        "from_paper_id": "p1",
        "to_paper_id": "p2",
        "reachable": True,
        "direction": "forward",
        "hop_count": 1,
        "max_hops": 6,
        "path": ["p1", "p2"],
        "hops": [
            {
                "citing": {"paper_id": "p1", "title": "Neural Retrieval", "year": 2024},
                "cited": {"paper_id": "p2", "title": "Citation Graphs", "year": 2022},
                "direction": "forward",
                "citation_id": "x1",
                "context_sentence": "Neural retrieval cites graph work.",
                "section_name": None,
                "intent": None,
                "resolution_confidence": 0.9,
                "other_citations": 0,
            }
        ],
    }


def test_claim_path_walks_against_the_citation_when_only_the_reverse_exists(
    api_world: ApiWorld,
) -> None:
    # p2 cites nothing, so the only chain to p3 is p3's own citation of p2: the
    # walk runs against the edge. That edge has no Citation row, so no quote.
    data = _claim_chain(api_world, "p2", "p3")

    assert data["path"] == ["p2", "p3"]
    assert data["direction"] == "reverse"
    hop = _hops(data)[0]
    assert _paper_id(hop, "citing") == "p3"
    assert _paper_id(hop, "cited") == "p2"
    assert hop["direction"] == "reverse"
    assert hop["citation_id"] is None
    assert hop["context_sentence"] is None
    assert hop["other_citations"] == 0


def test_claim_path_multi_hop_chain_reports_mixed_direction(api_world: ApiWorld) -> None:
    # p4 -> p2 <- p1: reaching p1 from p4 follows one citation forwards and one
    # backwards, which is a mixed chain rather than a single direction.
    api_world.state.graph.add_citation_edge("p4", "p2")
    with api_world.session_factory() as session:
        session.add(
            Citation(
                citation_id="x3",
                citing_paper_id="p4",
                cited_paper_id="p2",
                context_sentence="Bayesian primer cites graph work.",
                section_name="related work",
                intent="background",
                resolution_confidence=0.8,
            )
        )
        session.commit()

    data = _claim_chain(api_world, "p4", "p1")

    assert data["path"] == ["p4", "p2", "p1"]
    assert data["hop_count"] == 2
    assert data["direction"] == "mixed"
    first, second = _hops(data)
    assert first["direction"] == "forward"
    assert first["section_name"] == "related work"
    assert first["intent"] == "background"
    assert first["resolution_confidence"] == 0.8
    assert second["direction"] == "reverse"
    assert _paper_id(second, "citing") == "p1"
    assert second["citation_id"] == "x1"


def test_claim_path_max_hops_bounds_the_chain(api_world: ApiWorld) -> None:
    api_world.state.graph.add_citation_edge("p4", "p2")

    capped = _claim_chain(api_world, "p4", "p1", max_hops=1)
    assert capped["reachable"] is False
    assert capped["max_hops"] == 1
    assert capped["path"] == []

    allowed = _claim_chain(api_world, "p4", "p1", max_hops=2)
    assert allowed["reachable"] is True
    assert allowed["hop_count"] == 2

    for out_of_range in (0, 11):
        response = api_world.client.get(
            "/graph/path", params={"from": "p1", "to": "p2", "max_hops": out_of_range}
        )
        assert response.status_code == 422


def test_claim_path_unreachable_pair_is_a_clean_200(api_world: ApiWorld) -> None:
    # p4 is a graph node with no citation edges at all.
    assert _claim_chain(api_world, "p1", "p4") == {
        "from_paper_id": "p1",
        "to_paper_id": "p4",
        "reachable": False,
        "direction": None,
        "hop_count": 0,
        "max_hops": 6,
        "path": [],
        "hops": [],
    }


def test_claim_path_hop_picks_the_highest_confidence_citation_row(api_world: ApiWorld) -> None:
    with api_world.session_factory() as session:
        session.add_all(
            [
                Citation(
                    citation_id="x3",
                    citing_paper_id="p1",
                    cited_paper_id="p2",
                    context_sentence="Strongest evidence sentence.",
                    section_name="results",
                    intent="uses",
                    resolution_confidence=0.98,
                ),
                Citation(
                    citation_id="x4",
                    citing_paper_id="p1",
                    cited_paper_id="p2",
                    context_sentence="Weaker duplicate.",
                    resolution_confidence=0.2,
                ),
            ]
        )
        session.commit()

    hop = _hops(_claim_chain(api_world, "p1", "p2"))[0]
    assert hop["citation_id"] == "x3"
    assert hop["context_sentence"] == "Strongest evidence sentence."
    assert hop["section_name"] == "results"
    assert hop["resolution_confidence"] == 0.98
    # x1 and x4 also cite p2 from p1 but lost the confidence ranking.
    assert hop["other_citations"] == 2


def test_claim_path_of_a_paper_to_itself_is_rejected(api_world: ApiWorld) -> None:
    """A paper is not its own provenance, so the empty chain is not "reachable"."""
    response = api_world.client.get("/graph/path", params={"from": "p1", "to": "p1"})
    assert response.status_code == 422


def test_claim_path_unknown_paper_404(api_world: ApiWorld) -> None:
    missing_from = api_world.client.get("/graph/path", params={"from": "missing", "to": "p1"})
    missing_to = api_world.client.get("/graph/path", params={"from": "p1", "to": "missing"})
    assert missing_from.status_code == 404
    assert missing_to.status_code == 404


def test_claim_path_without_a_built_graph_is_unreachable(api_world: ApiWorld) -> None:
    empty_state = AppState(
        settings=api_world.state.settings,
        session_factory=api_world.session_factory,
        graph=NetworkXKnowledgeGraph(),
        retriever=api_world.state.retriever,
        llm_provider=MockLLMProvider(["unused [S1]."]),
    )
    client = TestClient(create_app(empty_state))

    data = client.get("/graph/path", params={"from": "p1", "to": "p2"}).json()
    assert data["reachable"] is False
    assert data["hops"] == []
    assert data["direction"] is None
