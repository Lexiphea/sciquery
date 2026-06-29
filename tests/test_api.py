from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.api.app import create_app
from sciquery.api.container import AppState, ComponentUnavailable
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.evaluation import generate_citation_pairs
from sciquery.graph import NetworkXKnowledgeGraph
from sciquery.index import Bm25Index, IndexManager
from sciquery.ingestion import IngestionJobRunner
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import Base, Chunk, Citation, Paper
from sciquery.parsing.base import CitationContext, ParsedPaper, RawReference, Section
from sciquery.retrieval import Retriever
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
        index_manager=manager,
        bm25=bm25,
        graph=graph,
        retriever=retriever,
        llm_provider=provider,
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        source_adapters={"arxiv": StubAdapter()},
    )
    return ApiWorld(TestClient(create_app(state)), state, factory, tmp_path)


def test_health_papers_and_404(api_world: ApiWorld) -> None:
    health = api_world.client.get("/health").json()
    assert health["status"] == "ok"
    assert health["components"]["db"] == "ok"
    assert health["components"]["graph"]["nodes"] == 4

    papers = api_world.client.get("/papers", params={"query": "academic"}).json()
    assert [paper["paper_id"] for paper in papers] == ["p1"]
    assert api_world.client.get("/papers/p1").json()["title"] == "Neural Retrieval"
    assert len(api_world.client.get("/papers/p1/chunks").json()) == 2
    assert api_world.client.get("/papers/p1/citations").json()[0]["cited_paper_id"] == "p2"
    assert api_world.client.get("/papers/p1/cited-by").json()[0]["citing_paper_id"] == "p3"
    assert api_world.client.get("/papers/missing").status_code == 404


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

    neighbors = api_world.client.get(f"/papers/{citing['paper_id']}/neighbors").json()
    assert [neighbor["paper_id"] for neighbor in neighbors] == [target["paper_id"]]

    with api_world.session_factory() as session:
        citation = session.scalar(
            select(Citation).where(Citation.citing_paper_id == citing["paper_id"])
        )
        pairs = generate_citation_pairs(session)

    assert citation is not None
    assert citation.cited_paper_id == target["paper_id"]
    assert citation.resolution_confidence == 0.95
    assert any(pair["relevant_paper_ids"] == [target["paper_id"]] for pair in pairs)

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


def test_ingest_source_and_job_status(api_world: ApiWorld) -> None:
    created = api_world.client.post(
        "/ingest/source",
        json={"source": "arxiv", "query": "rag", "max_results": 1},
    ).json()
    status = api_world.client.get(f"/jobs/{created['job_id']}").json()
    assert status["status"] == "completed"
    assert status["papers_processed"] == 1


def test_search_semantic_only_does_not_expand_graph(api_world: ApiWorld) -> None:
    response = api_world.client.post(
        "/search",
        json={"query": "neural retrieval", "retrieval_mode": "semantic_only", "top_k": 2},
    ).json()

    assert response["mode"] == "semantic_only"
    assert response["results"]
    assert all("graph" not in item["score_breakdown"] for item in response["results"])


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
