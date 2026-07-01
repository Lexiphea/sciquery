from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pytest

from sciquery.embedding.base import BaseEmbedder
from sciquery.errors import ComponentUnavailable
from sciquery.graph import NetworkXKnowledgeGraph
from sciquery.index.bm25 import Bm25Index
from sciquery.index.manager import IndexManager
from sciquery.index.tfidf import TfidfKeywordIndex
from sciquery.retrieval import (
    CrossEncoderReranker,
    RetrievalMode,
    RetrievedItem,
    Retriever,
    diversify,
    fuse,
    normalize_scores,
)

TERMS = ("modern", "neural", "retrieval", "citation", "graph", "bayesian", "statistics")
TOKEN_RE = re.compile(r"[a-z0-9]+")


class KeywordEmbedder(BaseEmbedder):
    model_name = "keyword-test-embedder"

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


@dataclass
class RetrievalWorld:
    retriever: Retriever
    embedder: KeywordEmbedder
    papers: dict[str, dict[str, object]]
    chunks: dict[str, dict[str, object]]
    graph: NetworkXKnowledgeGraph


@pytest.fixture
def world() -> RetrievalWorld:
    papers: dict[str, dict[str, object]] = {
        "p1": {
            "title": "Modern Neural Retrieval",
            "year": 2024,
            "venue": "SIGIR",
            "source": "arxiv",
            "abstract": "Dense retrieval for academic papers.",
        },
        "p2": {
            "title": "Citation Graph Expansion",
            "year": 2022,
            "venue": "KDD",
            "source": "crossref",
            "abstract": "Citation graph expansion and ranking.",
        },
        "p3": {
            "title": "Bridge Ranking",
            "year": 2023,
            "venue": "SIGIR",
            "source": "arxiv",
            "abstract": "Bridge papers connect citation neighborhoods.",
        },
        "p4": {
            "title": "Old Neural Retrieval",
            "year": 2018,
            "venue": "SIGIR",
            "source": "arxiv",
            "abstract": "Older neural retrieval baseline.",
        },
        "p5": {
            "title": "Survey Citing Retrieval",
            "year": 2025,
            "venue": "ACL",
            "source": "crossref",
            "abstract": "Survey that cites modern retrieval work.",
        },
        "p6": {
            "title": "Bayesian Statistics Primer",
            "year": 2021,
            "venue": "JMLR",
            "source": "arxiv",
            "abstract": "Bayesian statistics for modeling.",
        },
    }
    chunks: dict[str, dict[str, object]] = {
        "c1": {
            "paper_id": "p1",
            "section_name": "introduction",
            "text": "modern neural retrieval",
        },
        "c2": {
            "paper_id": "p1",
            "section_name": "methods",
            "text": "modern modern neural retrieval",
        },
        "c8": {
            "paper_id": "p1",
            "section_name": "ranking",
            "text": "modern neural retrieval retrieval",
        },
        "c9": {
            "paper_id": "p1",
            "section_name": "abstract",
            "text": "modern neural neural retrieval",
        },
        "c3": {
            "paper_id": "p2",
            "section_name": "related work",
            "text": "citation graph expansion",
        },
        "c4": {
            "paper_id": "p3",
            "section_name": "analysis",
            "text": "bayesian bridge ranking",
        },
        "c5": {
            "paper_id": "p4",
            "section_name": "background",
            "text": "old neural retrieval",
        },
        "c6": {
            "paper_id": "p5",
            "section_name": "survey",
            "text": "survey cites retrieval systems",
        },
        "c7": {
            "paper_id": "p6",
            "section_name": "primer",
            "text": "bayesian statistics inference",
        },
    }

    embedder = KeywordEmbedder()
    manager = IndexManager(dim=len(TERMS), initial_capacity=4, ef_search=20)
    chunk_ids = list(chunks)
    manager.add_chunks(
        chunk_ids, embedder.embed_texts([str(chunks[key]["text"]) for key in chunk_ids])
    )
    paper_ids = list(papers)
    manager.add_papers(
        paper_ids,
        embedder.embed_texts(
            [f"{papers[key]['title']} {papers[key]['abstract']}" for key in paper_ids]
        ),
    )
    manager.add_general_papers(
        paper_ids,
        embedder.embed_texts(
            [f"{papers[key]['title']} {papers[key]['abstract']}" for key in paper_ids]
        ),
    )
    contexts = {"x1": {"citing_paper_id": "p1", "cited_paper_id": "p2"}}
    manager.add_contexts(["x1"], embedder.embed_texts(["citation graph expansion"]))

    bm25 = Bm25Index()
    bm25.build(chunk_ids, [str(chunks[key]["text"]) for key in chunk_ids])
    tfidf = TfidfKeywordIndex()
    tfidf.build(chunk_ids, [str(chunks[key]["text"]) for key in chunk_ids])

    graph = NetworkXKnowledgeGraph()
    for paper_id, metadata in papers.items():
        graph.add_paper_node(paper_id, citation_count=0, **metadata)
    graph.add_citation_edge("p1", "p2")
    graph.add_citation_edge("p5", "p1")
    graph.add_citation_edge("p3", "p1")
    graph.add_citation_edge("p3", "p2")

    retriever = Retriever(
        embedder=embedder,
        index_manager=manager,
        bm25=bm25,
        tfidf=tfidf,
        general_embedder=embedder,
        graph=graph,
        metadata_lookup=papers.get,
        chunk_lookup=chunks.get,
        citation_context_lookup=contexts.get,
        overfetch_factor=1,
        max_per_paper=2,
        current_year=2026,
    )
    return RetrievalWorld(retriever, embedder, papers, chunks, graph)


def test_semantic_only_ranking_and_explanation(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.semantic_only,
        top_k=3,
    )

    assert results[0].paper_id == "p1"
    assert results[0].chunk_id in {"c1", "c2", "c8", "c9"}
    assert results[0].score_breakdown["semantic"] > 0.0
    assert results[0].explanation == "semantic match on introduction"


def test_baseline_bm25(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "bayesian statistics",
        RetrievalMode.baseline_bm25,
        top_k=2,
    )

    assert results[0].paper_id == "p6"
    assert results[0].chunk_id == "c7"
    assert "bm25" in results[0].score_breakdown
    assert results[0].explanation == "keyword match on primer"


def test_baseline_tfidf(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "bayesian statistics",
        RetrievalMode.baseline_tfidf,
        top_k=2,
    )

    assert results[0].paper_id == "p6"
    assert results[0].chunk_id == "c7"
    assert "tfidf" in results[0].score_breakdown


def test_baseline_tfidf_missing_index_raises(world: RetrievalWorld) -> None:
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        tfidf=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    with pytest.raises(ComponentUnavailable, match="TF-IDF baseline index"):
        retriever.retrieve("bayesian statistics", RetrievalMode.baseline_tfidf, top_k=2)


def test_baseline_dense_general(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "bayesian statistics",
        RetrievalMode.baseline_dense_general,
        top_k=2,
    )

    assert results[0].paper_id == "p6"
    assert results[0].chunk_id is None
    assert "general_dense" in results[0].score_breakdown


def test_baseline_dense_general_empty_index_raises(world: RetrievalWorld) -> None:
    manager = IndexManager(dim=len(TERMS), initial_capacity=1, ef_search=20)
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=manager,
        general_embedder=world.embedder,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    with pytest.raises(ComponentUnavailable, match="General dense baseline index"):
        retriever.retrieve("bayesian statistics", RetrievalMode.baseline_dense_general, top_k=2)


def test_citation_only_returns_only_graph_connected_papers(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.citation_only,
        top_k=3,
        max_hops=2,
    )

    assert {item.paper_id for item in results} == {"p2", "p3", "p5"}
    assert all(item.chunk_id is None for item in results)
    assert all(set(item.score_breakdown) == {"graph"} for item in results)
    assert all(
        item.explanation and item.explanation.startswith("expanded via citation")
        for item in results
    )


def test_graph_expanded_adds_cited_paper_and_respects_hops(world: RetrievalWorld) -> None:
    hop1 = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.graph_expanded,
        top_k=6,
        max_hops=1,
    )
    hop2 = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.graph_expanded,
        top_k=6,
        max_hops=2,
    )

    hop1_ids = {item.paper_id for item in hop1}
    hop2_ids = {item.paper_id for item in hop2}
    assert "p2" in hop1_ids
    assert "p5" in hop1_ids
    assert "p5" in hop2_ids


def test_graph_ranking_uses_citation_context_scores(world: RetrievalWorld) -> None:
    scores = world.retriever._citation_context_scores("citation graph expansion", ["p2", "p5"])

    assert scores["p2"] > 0.9
    assert "p5" not in scores


def test_graph_expanded_walks_citation_chains_to_max_hops() -> None:
    papers: dict[str, dict[str, object]] = {
        "a": {"title": "Modern Neural Retrieval", "year": 2024, "abstract": "seed paper"},
        "b": {"title": "Intermediate Citation", "year": 2023, "abstract": "middle paper"},
        "c": {"title": "Second Hop Citation", "year": 2022, "abstract": "target paper"},
    }
    chunks: dict[str, dict[str, object]] = {
        "ca": {
            "paper_id": "a",
            "section_name": "abstract",
            "text": "modern neural retrieval",
        }
    }
    embedder = KeywordEmbedder()
    manager = IndexManager(dim=len(TERMS), initial_capacity=3, ef_search=20)
    manager.add_chunks(["ca"], embedder.embed_texts(["modern neural retrieval"]))
    graph = NetworkXKnowledgeGraph()
    for paper_id, metadata in papers.items():
        graph.add_paper_node(paper_id, citation_count=0, **metadata)
    graph.add_citation_edge("a", "b")
    graph.add_citation_edge("b", "c")
    retriever = Retriever(
        embedder=embedder,
        index_manager=manager,
        graph=graph,
        metadata_lookup=papers.get,
        chunk_lookup=chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    hop1_ids = {
        item.paper_id
        for item in retriever.retrieve(
            "modern neural retrieval",
            RetrievalMode.graph_expanded,
            top_k=3,
            max_hops=1,
        )
    }
    hop2_ids = {
        item.paper_id
        for item in retriever.retrieve(
            "modern neural retrieval",
            RetrievalMode.graph_expanded,
            top_k=3,
            max_hops=2,
        )
    }

    assert "c" not in hop1_ids
    assert "c" in hop2_ids


def test_graph_expanded_includes_bridge_paper(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "modern citation graph",
        RetrievalMode.graph_expanded,
        top_k=5,
        max_hops=2,
    )

    bridge = next(item for item in results if item.paper_id == "p3")
    assert bridge.chunk_id is None
    assert bridge.explanation == "bridge paper"


def test_hybrid_fusion_weights_and_missing_bm25_renormalization(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.hybrid,
        top_k=4,
    )
    assert any({"semantic", "bm25"} <= set(item.score_breakdown) for item in results)

    no_bm25 = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        bm25=None,
        graph=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    ).retrieve("modern neural retrieval", RetrievalMode.hybrid, top_k=4)

    assert all("bm25" not in item.score_breakdown for item in no_bm25)
    assert no_bm25[0].score == pytest.approx(1.0)
    assert fuse(
        {"semantic": 1.0, "graph": 0.0},
        {"semantic": 0.5, "bm25": 0.2, "graph": 0.3},
    ) == pytest.approx(0.625)
    assert fuse(
        {"semantic": 1.0, "graph": 0.0},
        {"semantic": 0.5, "graph": 0.5},
    ) == pytest.approx(0.5)


def test_ablation_modes_differ_from_hybrid_as_specified(world: RetrievalWorld) -> None:
    reranked = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        bm25=world.retriever.bm25,
        graph=world.graph,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        reranker=CrossEncoderReranker("fake", scorer=_token_overlap_scores),
        overfetch_factor=1,
        max_per_paper=2,
        current_year=2026,
    )

    hybrid = reranked.retrieve("modern neural retrieval", RetrievalMode.hybrid, top_k=4)
    no_graph = reranked.retrieve(
        "modern neural retrieval",
        RetrievalMode.ablation_no_graph,
        top_k=4,
    )
    no_reranker = reranked.retrieve(
        "modern neural retrieval",
        RetrievalMode.ablation_no_reranker,
        top_k=4,
    )

    assert all("cross_encoder" in item.score_breakdown for item in hybrid)
    assert all("graph" not in item.score_breakdown for item in no_graph)
    assert all("cross_encoder" not in item.score_breakdown for item in no_reranker)
    assert any("graph" in item.score_breakdown for item in no_reranker)


def test_filters_drop_out_of_range_years(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "old neural retrieval",
        RetrievalMode.semantic_only,
        top_k=5,
        filters={"year_min": 2021},
    )

    assert results
    assert "p4" not in {item.paper_id for item in results}
    assert all(int(world.papers[item.paper_id]["year"]) >= 2021 for item in results)


def test_fake_reranker_changes_order_and_sets_cross_encoder_score() -> None:
    reranker = CrossEncoderReranker("fake", scorer=_token_overlap_scores)
    items = [
        RetrievedItem(paper_id="p1", text="unrelated text", score=10.0),
        RetrievedItem(paper_id="p2", text="neural retrieval methods", score=1.0),
    ]

    results = reranker.rerank("neural retrieval", items, top_k=2)

    assert [item.paper_id for item in results] == ["p2", "p1"]
    assert results[0].score_breakdown["cross_encoder"] == pytest.approx(2.0)


def test_diversify_caps_per_paper_chunks() -> None:
    items = [
        RetrievedItem(paper_id="p1", chunk_id="c1", text="a", score=5.0),
        RetrievedItem(paper_id="p1", chunk_id="c2", text="b", score=4.0),
        RetrievedItem(paper_id="p1", chunk_id="c3", text="c", score=3.0),
        RetrievedItem(paper_id="p2", chunk_id="c4", text="d", score=2.0),
    ]

    assert [item.chunk_id for item in diversify(items, max_per_paper=2)] == ["c1", "c2", "c4"]


def test_normalize_scores_edge_cases() -> None:
    assert normalize_scores([]) == []
    assert normalize_scores([0.0, 0.0]) == [0.0, 0.0]
    assert normalize_scores([3.0, 3.0]) == [1.0, 1.0]
    assert normalize_scores([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]


def test_merge_items_does_not_mutate_inputs(world: RetrievalWorld) -> None:
    item = RetrievedItem(
        paper_id="p1",
        chunk_id="c1",
        text="modern neural retrieval",
        score=0.0,
        score_breakdown={"semantic": 0.0},
    )

    world.retriever._merge_items([item], {"semantic": 1.0})  # noqa: SLF001

    assert item.score_breakdown == {"semantic": 0.0}


def _token_overlap_scores(_query: str, texts: list[str]) -> list[float]:
    query_tokens = set(TOKEN_RE.findall(_query.lower()))
    return [float(len(query_tokens & set(TOKEN_RE.findall(text.lower())))) for text in texts]
