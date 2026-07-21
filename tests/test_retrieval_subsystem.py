from __future__ import annotations

import hashlib
import re
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from sciquery.api.container import AppState
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.errors import ComponentUnavailable
from sciquery.graph import NetworkXKnowledgeGraph
from sciquery.index.bm25 import Bm25Index
from sciquery.index.manager import IndexManager
from sciquery.index.tfidf import TfidfKeywordIndex
from sciquery.models import Base, SearchRun
from sciquery.retrieval import (
    CrossEncoderReranker,
    RetrievalMode,
    RetrievedItem,
    Retriever,
    diversify,
    fuse,
    normalize_scores,
)
from sciquery.retrieval.base import (
    DEEP_POLICY,
    FAST_POLICY,
    ModePolicy,
    OperatingMode,
    RetrievalReport,
    policy_for,
)
from sciquery.retrieval.fusion import (
    aggregate_paper_score,
    best_source_ranks,
    rank_channels,
    reciprocal_rank_fusion,
)
from sciquery.retrieval.service import RetrievalCancelled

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


@pytest.mark.parametrize(
    "mode",
    [RetrievalMode.semantic_only, RetrievalMode.baseline_bm25, RetrievalMode.hybrid],
)
def test_paper_id_filter_scopes_every_retrieval_channel(
    world: RetrievalWorld,
    mode: RetrievalMode,
) -> None:
    results = world.retriever.retrieve(
        "citation graph expansion",
        mode,
        top_k=4,
        filters={"paper_id": "p2"},
    )

    assert results
    assert {item.paper_id for item in results} == {"p2"}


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


def test_hybrid_uses_rrf_fusion_and_handles_missing_bm25(world: RetrievalWorld) -> None:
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
    # Only the semantic channel contributes; the top item is rank 1 there, so its
    # RRF score is weight_semantic / (k + 1) = 0.5 / 61.
    assert no_bm25[0].score == pytest.approx(0.5 / 61)


def test_hybrid_expands_semantic_edges_with_discounted_graph_score() -> None:
    papers: dict[str, dict[str, object]] = {
        "seed": {"title": "Modern Neural Retrieval", "year": 2024},
        "citation": {"title": "Citation Neighbor", "year": 2023},
        "semantic": {"title": "Semantic Neighbor", "year": 2023},
    }
    chunks = {
        "seed-chunk": {
            "paper_id": "seed",
            "section_name": "abstract",
            "text": "modern neural retrieval",
        }
    }
    embedder = KeywordEmbedder()
    manager = IndexManager(dim=len(TERMS), initial_capacity=3, ef_search=20)
    manager.add_chunks(["seed-chunk"], embedder.embed_texts(["modern neural retrieval"]))
    graph = NetworkXKnowledgeGraph()
    for paper_id, metadata in papers.items():
        graph.add_paper_node(paper_id, citation_count=0, **metadata)
    graph.add_citation_edge("seed", "citation")
    graph.add_semantic_edge("seed", "semantic", weight=0.9)
    retriever = Retriever(
        embedder=embedder,
        index_manager=manager,
        graph=graph,
        metadata_lookup=papers.get,
        chunk_lookup=chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    results = retriever.retrieve(
        "modern neural retrieval", RetrievalMode.hybrid, top_k=3, max_hops=1
    )
    by_paper = {item.paper_id: item for item in results}

    assert {"citation", "semantic"} <= set(by_paper)
    assert by_paper["semantic"].score_breakdown["graph"] == pytest.approx(
        by_paper["citation"].score_breakdown["graph"] * 0.7
    )


def test_legacy_weighted_sum_fuse_still_available() -> None:
    assert fuse(
        {"semantic": 1.0, "graph": 0.0},
        {"semantic": 0.5, "bm25": 0.2, "graph": 0.3},
    ) == pytest.approx(0.625)
    assert fuse(
        {"semantic": 1.0, "graph": 0.0},
        {"semantic": 0.5, "graph": 0.5},
    ) == pytest.approx(0.5)


def test_reciprocal_rank_fusion_known_order_and_weights() -> None:
    rankings = {
        "semantic": ["a", "b", "c"],
        "bm25": ["b", "a", "d"],
    }
    fused = reciprocal_rank_fusion(rankings, {"semantic": 1.0, "bm25": 1.0}, k=60)

    # a: 1/61 + 1/62, b: 1/62 + 1/61 -> tie; c: 1/63; d: 1/63.
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert "d" in fused and fused["d"] == pytest.approx(1 / 63)

    weighted = reciprocal_rank_fusion(rankings, {"semantic": 2.0, "bm25": 0.0}, k=60)
    assert weighted["a"] == pytest.approx(2 / 61)
    assert "d" not in weighted  # bm25-only candidate contributes nothing at weight 0


def test_rank_channels_tie_break_is_deterministic() -> None:
    breakdowns = {
        ("p2", None): {"semantic": 0.5},
        ("p1", None): {"semantic": 0.5},
        ("p3", None): {"semantic": 0.9},
    }
    rankings = rank_channels(breakdowns)
    # Equal scores break on the (paper_id, chunk_id) key ascending.
    assert rankings["semantic"] == [("p3", None), ("p1", None), ("p2", None)]

    best = best_source_ranks(rankings)
    assert best[("p3", None)] == 1
    assert best[("p1", None)] == 2


def test_aggregate_paper_score_caps_long_paper_influence() -> None:
    # A paper with one strong chunk beats a paper with many mediocre chunks.
    strong = aggregate_paper_score([0.9])
    many_weak = aggregate_paper_score([0.4, 0.4, 0.4, 0.4, 0.4, 0.4])
    assert strong > many_weak
    # Only the top-N feed the mean, so extra weak chunks do not inflate the score.
    assert aggregate_paper_score([0.8, 0.2, 0.2]) == aggregate_paper_score([0.8, 0.2, 0.2, 0.1])
    assert aggregate_paper_score([]) == 0.0


def test_aggregate_paper_score_stays_within_unit_range() -> None:
    # Feeds GraphRankingSignals.semantic_scores, which clamps to 1.0; an
    # unbounded max+mean would saturate strong papers.
    assert aggregate_paper_score([1.0]) == pytest.approx(1.0)
    assert aggregate_paper_score([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert aggregate_paper_score([0.9]) == pytest.approx(0.9)
    for scores in ([0.5], [0.7, 0.3], [1.0, 0.6, 0.6, 0.6]):
        assert 0.0 <= aggregate_paper_score(scores) <= 1.0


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


def test_rerank_cap_keeps_full_top_k_and_flags_degradation(world: RetrievalWorld) -> None:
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
    # rerank_cap=1 but top_k=4: overflow past the cap must survive, not be dropped.
    capped = ModePolicy(
        name="capped",
        candidate_k=None,
        rerank_cap=1,
        graph_depth=1,
        graph_fan_out=None,
        graph_node_budget=None,
        graph_time_budget_s=None,
    )

    items, report = reranked.retrieve_with_diagnostics(
        "modern neural retrieval", RetrievalMode.hybrid, top_k=4, policy=capped
    )

    assert len(items) > 1  # would collapse to 1 if overflow were dropped
    assert report.candidate_counts["reranked"] == 1
    assert "rerank_cap_exceeded" in report.degradations


def test_filters_drop_out_of_range_years(world: RetrievalWorld) -> None:
    results = world.retriever.retrieve(
        "old neural retrieval",
        RetrievalMode.semantic_only,
        top_k=5,
        filters={"year_min": 2021},
    )

    assert results
    assert "p4" not in {item.paper_id for item in results}
    years = [world.papers[item.paper_id]["year"] for item in results]
    assert all(isinstance(year, int) and year >= 2021 for year in years)


def test_ann_filter_predicates_use_precomputed_allowed_ids(world: RetrievalWorld) -> None:
    paper_calls: list[dict[str, object]] = []
    chunk_calls: list[dict[str, object]] = []
    world.retriever.allowed_paper_ids_lookup = lambda filters: paper_calls.append(filters) or {"p1"}
    world.retriever.allowed_chunk_ids_lookup = lambda filters: chunk_calls.append(filters) or {"c1"}

    paper_predicate = world.retriever._paper_predicate({"year_min": 2024})  # noqa: SLF001
    chunk_predicate = world.retriever._chunk_predicate({"year_min": 2024})  # noqa: SLF001

    assert paper_predicate is not None and paper_predicate("p1")
    assert not paper_predicate("p2")
    assert chunk_predicate is not None and chunk_predicate("c1")
    assert not chunk_predicate("c2")
    assert len(paper_calls) == 1
    assert len(chunk_calls) == 1


def test_paper_only_filter_skips_metadata_lookup(world: RetrievalWorld) -> None:
    looked_up: list[str] = []
    world.retriever.metadata_lookup = lambda paper_id: looked_up.append(paper_id) or {}

    assert world.retriever._matches_filters("p1", {"paper_id": "p1"})  # noqa: SLF001
    assert not world.retriever._matches_filters("p2", {"paper_id": "p1"})  # noqa: SLF001
    assert looked_up == []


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


def test_reranker_top_k_non_positive_or_empty_items_returns_empty() -> None:
    reranker = CrossEncoderReranker("fake", scorer=_token_overlap_scores)
    item = RetrievedItem(paper_id="p1", text="neural retrieval", score=1.0)

    assert reranker.rerank("q", [item], top_k=0) == []
    assert reranker.rerank("q", [], top_k=5) == []


def test_reranker_model_is_constructed_once_across_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed = 0
    devices: list[str | None] = []

    class Model:
        def __init__(self, _name: str, *, device: str | None = None) -> None:
            nonlocal constructed
            devices.append(device)
            constructed += 1
            time.sleep(0.02)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=Model),
    )
    reranker = CrossEncoderReranker("fake-model", device="mps")

    with ThreadPoolExecutor(max_workers=8) as executor:
        models = list(executor.map(lambda _index: reranker._load_model(), range(8)))

    assert constructed == 1
    assert devices == ["mps"]
    assert all(model is models[0] for model in models)


def test_reranker_without_scorer_uses_stubbed_model() -> None:
    class FakeCrossEncoderModel:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [float(len(set(query.split()) & set(text.split()))) for query, text in pairs]

    reranker = CrossEncoderReranker("fake-model")
    reranker._model = FakeCrossEncoderModel()  # avoid loading a real model
    items = [
        RetrievedItem(paper_id="p1", text="unrelated text", score=10.0),
        RetrievedItem(paper_id="p2", text="neural retrieval methods", score=1.0),
    ]

    results = reranker.rerank("neural retrieval", items, top_k=2)

    assert [item.paper_id for item in results] == ["p2", "p1"]


def test_rank_channels_handles_mixed_tuple_and_scalar_keys() -> None:
    breakdowns = {
        ("p1", "c1"): {"semantic": 0.5},
        "p2": {"semantic": 0.5},
    }
    rankings = rank_channels(breakdowns)
    assert set(rankings["semantic"]) == {("p1", "c1"), "p2"}


def test_fuse_returns_zero_when_no_weight_overlaps_breakdown() -> None:
    assert fuse({"bm25": 1.0}, {"semantic": 1.0}) == 0.0
    assert fuse({"semantic": 1.0}, {"semantic": 0.0}) == 0.0


def test_diversify_non_positive_cap_returns_empty() -> None:
    items = [RetrievedItem(paper_id="p1", text="a", score=1.0)]
    assert diversify(items, max_per_paper=0) == []


def _chain_retriever() -> Retriever:
    papers: dict[str, dict[str, object]] = {
        "a": {"title": "Modern Neural Retrieval", "year": 2024, "abstract": "seed paper"},
        "b": {"title": "Intermediate Citation", "year": 2023, "abstract": "middle paper"},
        "c": {"title": "Second Hop Citation", "year": 2022, "abstract": "target paper"},
    }
    chunks = {
        "ca": {"paper_id": "a", "section_name": "abstract", "text": "modern neural retrieval"}
    }
    embedder = KeywordEmbedder()
    manager = IndexManager(dim=len(TERMS), initial_capacity=3, ef_search=20)
    manager.add_chunks(["ca"], embedder.embed_texts(["modern neural retrieval"]))
    manager.add_papers(
        list(papers),
        embedder.embed_texts([f"{p['title']} {p['abstract']}" for p in papers.values()]),
    )
    graph = NetworkXKnowledgeGraph()
    for paper_id, metadata in papers.items():
        graph.add_paper_node(paper_id, citation_count=0, **metadata)
    graph.add_citation_edge("a", "b")
    graph.add_citation_edge("b", "c")
    return Retriever(
        embedder=embedder,
        index_manager=manager,
        graph=graph,
        metadata_lookup=papers.get,
        chunk_lookup=chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )


def test_operating_mode_depth_budget_controls_graph_reach() -> None:
    retriever = _chain_retriever()
    fast = retriever.retrieve(
        "modern neural retrieval", RetrievalMode.graph_expanded, top_k=3, policy=FAST_POLICY
    )
    deep = retriever.retrieve(
        "modern neural retrieval", RetrievalMode.graph_expanded, top_k=3, policy=DEEP_POLICY
    )

    assert "c" not in {item.paper_id for item in fast}
    assert "c" in {item.paper_id for item in deep}


def test_policy_lookup_maps_operating_modes() -> None:
    assert policy_for(OperatingMode.balanced).name == "balanced"
    assert policy_for("fast") is FAST_POLICY
    assert FAST_POLICY.graph_depth == 1
    assert DEEP_POLICY.graph_depth == 2
    assert FAST_POLICY.rerank_cap is not None
    assert DEEP_POLICY.rerank_cap is not None
    assert FAST_POLICY.rerank_cap < DEEP_POLICY.rerank_cap
    assert FAST_POLICY.candidate_k is not None
    assert DEEP_POLICY.candidate_k is not None
    assert FAST_POLICY.candidate_k < DEEP_POLICY.candidate_k


def test_neighbors_fan_out_and_node_budget_are_enforced() -> None:
    graph = NetworkXKnowledgeGraph()
    for node in ["center", "n1", "n2", "n3", "n4"]:
        graph.add_paper_node(node)
    for node in ["n1", "n2", "n3", "n4"]:
        graph.add_citation_edge("center", node, confidence=1.0)

    assert len(graph.neighbors("center", depth=1, fan_out=2)) == 2

    report: dict[str, bool] = {}
    bounded = graph.neighbors("center", depth=1, node_budget=1, budget_report=report)
    assert len(bounded) == 1
    assert report.get("node_budget_reached")


def test_neighbors_min_edge_confidence_filters_low_confidence_edges() -> None:
    graph = NetworkXKnowledgeGraph()
    for node in ["a", "strong", "weak"]:
        graph.add_paper_node(node)
    graph.add_citation_edge("a", "strong", confidence=0.9)
    graph.add_citation_edge("a", "weak", confidence=0.1)

    assert graph.neighbors("a", depth=1, min_edge_confidence=0.5) == ["strong"]


def test_neighbors_time_budget_short_circuits() -> None:
    graph = NetworkXKnowledgeGraph()
    graph.add_paper_node("a")
    graph.add_paper_node("b")
    graph.add_citation_edge("a", "b")

    report: dict[str, bool] = {}
    result = graph.neighbors("a", depth=1, time_budget_s=0.0, budget_report=report)
    assert result == []
    assert report.get("time_budget_exceeded")


class _RecordingGraph(NetworkXKnowledgeGraph):
    """Fake graph capturing the budgets each neighbors() call receives."""

    def __init__(self, *, delay: float = 0.0, fan: int = 2) -> None:
        super().__init__()
        self.calls: list[tuple[int | None, float | None]] = []
        self.delay = delay
        self.fan = fan

    def neighbors(
        self,
        paper_id: str,
        edge_types: Sequence[str] | None = None,
        depth: int = 1,
        *,
        fan_out: int | None = None,
        node_budget: int | None = None,
        time_budget_s: float | None = None,
        min_edge_confidence: float = 0.0,
        budget_report: dict[str, bool] | None = None,
    ) -> list[str]:
        del edge_types, depth, fan_out, min_edge_confidence, budget_report
        self.calls.append((node_budget, time_budget_s))
        if self.delay:
            time.sleep(self.delay)
        return [f"{paper_id}_n{i}" for i in range(self.fan)]


def _graph_budget_retriever(graph: _RecordingGraph) -> Retriever:
    embedder = KeywordEmbedder()
    manager = IndexManager(dim=len(TERMS), initial_capacity=1, ef_search=20)
    return Retriever(
        embedder=embedder,
        index_manager=manager,
        graph=graph,
        overfetch_factor=1,
        current_year=2026,
    )


def test_citation_candidates_share_node_budget_across_seeds() -> None:
    graph = _RecordingGraph(fan=2)
    retriever = _graph_budget_retriever(graph)
    policy = ModePolicy(
        name="shared-nodes",
        candidate_k=None,
        rerank_cap=None,
        graph_depth=1,
        graph_fan_out=None,
        graph_node_budget=3,
        graph_time_budget_s=None,
    )
    report = RetrievalReport()

    retriever._citation_candidates(  # noqa: SLF001
        ["s1", "s2", "s3"], policy, report, max_hops=1
    )

    # One shared budget of 3: first call sees 3, consumes 2, second sees 1, then
    # the loop stops (budget exhausted) rather than giving every seed a fresh 3.
    assert [node_budget for node_budget, _ in graph.calls] == [3, 1]
    assert "graph_node_budget_reached" in report.degradations


def test_citation_candidates_stop_at_query_deadline() -> None:
    graph = _RecordingGraph(delay=0.05)
    retriever = _graph_budget_retriever(graph)
    policy = ModePolicy(
        name="shared-time",
        candidate_k=None,
        rerank_cap=None,
        graph_depth=1,
        graph_fan_out=None,
        graph_node_budget=None,
        graph_time_budget_s=0.07,
    )
    report = RetrievalReport()

    retriever._citation_candidates(  # noqa: SLF001
        ["s1", "s2", "s3", "s4"], policy, report, max_hops=1
    )

    # A single 0.07s deadline is shared: the loop stops well before all 4 seeds,
    # and each call receives the (shrinking) remaining time, not a fresh budget.
    assert 1 <= len(graph.calls) < 4
    budgets = [time_budget for _, time_budget in graph.calls]
    present_budgets: list[float] = []
    for budget in budgets:
        assert budget is not None
        assert budget <= 0.07
        present_budgets.append(budget)
    assert present_budgets == sorted(present_budgets, reverse=True)
    assert "graph_time_budget_exceeded" in report.degradations


def test_graph_only_candidates_require_minimum_textual_relevance(world: RetrievalWorld) -> None:
    # p2 ("citation graph expansion") is graph-only and irrelevant to the query;
    # p5 has independent semantic evidence and must bypass the gate.
    gated = ModePolicy(
        name="gated",
        candidate_k=None,
        rerank_cap=None,
        graph_depth=1,
        graph_fan_out=None,
        graph_node_budget=None,
        graph_time_budget_s=None,
        min_textual_relevance=0.1,
    )
    semantic_scores = {"p5": 0.5}

    kept = world.retriever._gate_graph_only(  # noqa: SLF001
        "modern neural retrieval", ["p2", "p5"], semantic_scores, gated
    )
    assert kept == ["p5"]

    ungated = policy_for("fast")  # min_textual_relevance defaults to 0.0
    assert world.retriever._gate_graph_only(  # noqa: SLF001
        "modern neural retrieval", ["p2", "p5"], semantic_scores, ungated
    ) == ["p2", "p5"]


def test_retrieve_with_diagnostics_reports_timings_and_degradations(world: RetrievalWorld) -> None:
    items, report = world.retriever.retrieve_with_diagnostics(
        "modern neural retrieval",
        RetrievalMode.hybrid,
        top_k=4,
        policy=policy_for("balanced"),
    )

    assert items
    assert "semantic" in report.stage_timings_ms
    assert "fusion" in report.stage_timings_ms
    assert report.candidate_counts["semantic"] > 0
    # The world fixture has no reranker configured.
    assert "reranker_unavailable" in report.degradations


def test_search_run_table_persists_timings_and_diagnostics() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)  # fresh DB gets the search_runs table
    factory = sessionmaker(bind=engine)

    run = SearchRun(
        query_hash="deadbeef",
        operating_mode="balanced",
        retrieval_mode="hybrid",
        top_k=5,
        result_count=3,
        stage_timings_ms={"semantic": 1.5, "fusion": 0.3},
        diagnostics={"degradations": ["reranker_unavailable"]},
        embedding_model="keyword-test-embedder",
        index_revision="rev-1",
    )
    with factory() as session:
        session.add(run)
        session.commit()
        run_id = run.search_run_id

    with factory() as session:
        fetched = session.scalars(select(SearchRun)).one()
        assert fetched.search_run_id == run_id
        assert fetched.stage_timings_ms is not None
        assert fetched.stage_timings_ms["semantic"] == 1.5
        assert fetched.diagnostics is not None
        assert fetched.diagnostics["degradations"] == ["reranker_unavailable"]
        assert fetched.embedding_model == "keyword-test-embedder"


def test_persist_search_run_helper_hashes_query() -> None:
    from sciquery.api.routes.search import _persist_search_run
    from sciquery.retrieval.base import RetrievalReport
    from sciquery.schemas import SearchRevisions

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    state = AppState(
        settings=Settings(db_url="sqlite://", llm_provider="mock"),
        session_factory=sessionmaker(bind=engine),
    )

    report = RetrievalReport(
        stage_timings_ms={"semantic": 2.0},
        candidate_counts={"semantic": 4},
        degradations=["reranker_unavailable"],
    )
    run_id = _persist_search_run(
        state,
        query="modern neural retrieval",
        operating_mode="balanced",
        retrieval_mode="hybrid",
        top_k=5,
        report=report,
        result_count=2,
        revisions=SearchRevisions(embedding_model="m", index_revision="rev1"),
    )

    assert run_id
    expected_hash = hashlib.sha256(b"modern neural retrieval").hexdigest()
    with sessionmaker(bind=engine)() as session:
        row = session.scalars(select(SearchRun)).one()
        assert row.query_hash == expected_hash
        assert row.stage_timings_ms is not None
        assert row.stage_timings_ms["semantic"] == 2.0
        assert row.diagnostics is not None
        assert row.diagnostics["candidate_counts"] == {"semantic": 4}
        assert row.index_revision == "rev1"


def test_search_request_validates_query_length_and_defaults_mode() -> None:
    from pydantic import ValidationError

    from sciquery.api.routes.search import QUERY_MAX_LENGTH, SearchApiRequest

    with pytest.raises(ValidationError):
        SearchApiRequest(query="ab")
    with pytest.raises(ValidationError):
        SearchApiRequest(query="   ")  # whitespace-only fails the stripped-length check
    with pytest.raises(ValidationError):
        SearchApiRequest(query="x" * (QUERY_MAX_LENGTH + 1))

    ok = SearchApiRequest(query="neural retrieval")
    assert ok.mode == OperatingMode.balanced


class _FixedVectorEmbedder(BaseEmbedder):
    """Returns a fixed query vector so tests control ANN geometry directly."""

    model_name = "fixed-vector"

    def __init__(self, query_vector: np.ndarray) -> None:
        self._query = np.asarray(query_vector, dtype=np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self._query


class _BoomEmbedder(BaseEmbedder):
    model_name = "boom"

    def embed_texts(self, texts: list[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        msg = "embedder unavailable"
        raise RuntimeError(msg)


def _year_filtered_paper_retriever(
    n_recent: int, dim: int = 6, seed: int = 5
) -> tuple[Retriever, np.ndarray, set[str]]:
    rng = np.random.default_rng(seed)
    n_old = 120
    # Old papers cluster on the query axis; recent papers are near-orthogonal, so
    # every recent match sits outside the unfiltered top-k (the recall-bug case).
    old = np.zeros((n_old, dim), dtype=np.float32)
    old[:, 0] = 1.0
    old[:, 1:] = 0.02 * rng.standard_normal((n_old, dim - 1)).astype(np.float32)
    old /= np.linalg.norm(old, axis=1, keepdims=True)
    query = np.array([1.0, *([0.0] * (dim - 1))], dtype=np.float32)
    recent = np.zeros((n_recent, dim), dtype=np.float32)
    recent[:, 0] = 0.2
    recent[:, 1:] = rng.standard_normal((n_recent, dim - 1)).astype(np.float32)
    recent /= np.linalg.norm(recent, axis=1, keepdims=True)

    papers: dict[str, dict[str, object]] = {
        **{f"old-{i}": {"title": f"old {i}", "year": 2000} for i in range(n_old)},
        **{f"recent-{j}": {"title": f"recent {j}", "year": 2025} for j in range(n_recent)},
    }
    manager = IndexManager(dim=dim, metadata_lookup=papers.get, initial_capacity=8, ef_search=32)
    manager.add_papers([f"old-{i}" for i in range(n_old)], old)
    manager.add_papers([f"recent-{j}" for j in range(n_recent)], recent)
    retriever = Retriever(
        embedder=_FixedVectorEmbedder(query),
        index_manager=manager,
        metadata_lookup=papers.get,
        overfetch_factor=4,
        current_year=2026,
    )
    recent_ids = {f"recent-{j}" for j in range(n_recent)}
    return retriever, query, recent_ids


def test_filtered_dense_query_full_recall_with_few_matches() -> None:
    retriever, _query, recent_ids = _year_filtered_paper_retriever(n_recent=15)

    unfiltered = {
        item.paper_id for item in retriever.retrieve("q", RetrievalMode.semantic_only, top_k=10)
    }
    assert unfiltered.isdisjoint(recent_ids)  # matches buried outside unfiltered top-k

    items, report = retriever.retrieve_with_diagnostics(
        "q", RetrievalMode.semantic_only, top_k=10, filters={"year_min": 2024}
    )
    assert len(items) == 10  # full k despite selectivity
    assert all(item.paper_id in recent_ids for item in items)
    assert "filtered_results_incomplete" not in report.degradations


def test_filtered_dense_query_flags_incomplete_when_matches_below_k() -> None:
    retriever, _query, recent_ids = _year_filtered_paper_retriever(n_recent=3)

    items, report = retriever.retrieve_with_diagnostics(
        "q", RetrievalMode.semantic_only, top_k=10, filters={"year_min": 2024}
    )
    assert {item.paper_id for item in items} == recent_ids  # only the 3 that match
    assert len(items) < 10
    assert "filtered_results_incomplete" in report.degradations


def test_graph_expanded_candidates_respect_filters(world: RetrievalWorld) -> None:
    # Seed p1 (2024) expands to p2 (2022), p3 (2023), p5 (2025). A year filter
    # must gate the expanded candidates, not just the seeds.
    results = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.graph_expanded,
        top_k=6,
        max_hops=2,
        filters={"year_min": 2024},
    )
    ids = {item.paper_id for item in results}
    assert "p2" not in ids
    assert "p3" not in ids
    years = [world.papers[item.paper_id]["year"] for item in results]
    assert all(isinstance(year, int) and year >= 2024 for year in years)


def test_concurrent_channels_match_sequential(world: RetrievalWorld) -> None:
    sequential = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        bm25=world.retriever.bm25,
        graph=world.graph,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        citation_context_lookup=world.retriever.citation_context_lookup,
        overfetch_factor=1,
        max_per_paper=2,
        current_year=2026,
        parallel_channels=False,
    )
    parallel = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        bm25=world.retriever.bm25,
        graph=world.graph,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        citation_context_lookup=world.retriever.citation_context_lookup,
        overfetch_factor=1,
        max_per_paper=2,
        current_year=2026,
        parallel_channels=True,
    )

    seq = sequential.retrieve("modern neural retrieval", RetrievalMode.hybrid, top_k=5)
    par = parallel.retrieve("modern neural retrieval", RetrievalMode.hybrid, top_k=5)

    assert [(i.paper_id, i.chunk_id, i.score) for i in par] == [
        (i.paper_id, i.chunk_id, i.score) for i in seq
    ]


def test_cancellation_after_channels_skips_reranking(
    world: RetrievalWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancel_event = Event()
    original = world.embedder.embed_query
    reranker_calls: list[str] = []

    def cancelling_embed(query: str) -> np.ndarray:
        vector = original(query)
        cancel_event.set()
        return vector

    def score(query: str, texts: list[str]) -> list[float]:
        reranker_calls.append(query)
        return [1.0] * len(texts)

    monkeypatch.setattr(world.embedder, "embed_query", cancelling_embed)
    world.retriever.reranker = CrossEncoderReranker("test", scorer=score)

    with pytest.raises(RetrievalCancelled):
        world.retriever.retrieve(
            "modern neural retrieval",
            RetrievalMode.hybrid,
            top_k=4,
            cancel_event=cancel_event,
        )

    assert reranker_calls == []


def test_concurrent_channels_record_timings_for_both(world: RetrievalWorld) -> None:
    _items, report = world.retriever.retrieve_with_diagnostics(
        "modern neural retrieval", RetrievalMode.hybrid, top_k=4
    )
    assert "semantic" in report.stage_timings_ms
    assert "sparse" in report.stage_timings_ms


def test_hybrid_reuses_query_embedding_for_graph_scoring(
    world: RetrievalWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    original = world.embedder.embed_query

    def counting_embed(query: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(query)

    monkeypatch.setattr(world.embedder, "embed_query", counting_embed)

    results = world.retriever.retrieve(
        "modern neural retrieval",
        RetrievalMode.ablation_no_reranker,
        top_k=3,
        max_hops=1,
    )

    assert results
    assert calls == 1


def test_hybrid_uses_batch_candidate_lookups(world: RetrievalWorld) -> None:
    batch_calls: list[tuple[str, ...]] = []

    def fail_single(_item_id: str) -> dict[str, object] | None:
        raise AssertionError("hybrid retrieval should use the batch lookup")

    def chunks_batch(item_ids: Sequence[str]) -> dict[str, dict[str, object]]:
        batch_calls.append(tuple(item_ids))
        return {item_id: world.chunks[item_id] for item_id in item_ids if item_id in world.chunks}

    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        bm25=world.retriever.bm25,
        graph=None,
        metadata_lookup=fail_single,
        chunk_lookup=fail_single,
        metadata_batch_lookup=lambda ids: {
            item_id: world.papers[item_id] for item_id in ids if item_id in world.papers
        },
        chunk_batch_lookup=chunks_batch,
        overfetch_factor=1,
        current_year=2026,
    )

    results = retriever.retrieve(
        "modern neural retrieval", RetrievalMode.ablation_no_reranker, top_k=3
    )

    assert results
    assert len(batch_calls) == 2  # one bulk hydration per retrieval channel


def test_channel_failure_degrades_instead_of_failing(world: RetrievalWorld) -> None:
    retriever = Retriever(
        embedder=_BoomEmbedder(),
        index_manager=world.retriever.index_manager,
        bm25=world.retriever.bm25,
        graph=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    items, report = retriever.retrieve_with_diagnostics(
        "bayesian statistics", RetrievalMode.hybrid, top_k=3
    )

    assert items  # sparse channel still produced results
    assert all("bm25" in item.score_breakdown for item in items)
    assert "semantic_channel_failed" in report.degradations


def test_sequential_channel_failure_degrades_instead_of_failing(world: RetrievalWorld) -> None:
    retriever = Retriever(
        embedder=_BoomEmbedder(),
        index_manager=world.retriever.index_manager,
        bm25=world.retriever.bm25,
        graph=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
        parallel_channels=False,
    )

    items, report = retriever.retrieve_with_diagnostics(
        "bayesian statistics", RetrievalMode.hybrid, top_k=3
    )

    assert items
    assert all("bm25" in item.score_breakdown for item in items)
    assert "semantic_channel_failed" in report.degradations


def test_retrieve_with_diagnostics_non_positive_top_k_returns_empty(
    world: RetrievalWorld,
) -> None:
    items, report = world.retriever.retrieve_with_diagnostics(
        "modern neural retrieval", RetrievalMode.hybrid, top_k=0
    )
    assert items == []
    assert report.stage_timings_ms == {}


def test_baseline_tfidf_empty_index_raises(world: RetrievalWorld) -> None:
    empty_tfidf = TfidfKeywordIndex()
    empty_tfidf.build([], [])
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        tfidf=empty_tfidf,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    with pytest.raises(ComponentUnavailable, match="TF-IDF baseline index is empty"):
        retriever.retrieve("bayesian statistics", RetrievalMode.baseline_tfidf, top_k=2)


def test_baseline_dense_general_missing_embedder_raises(world: RetrievalWorld) -> None:
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        general_embedder=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    with pytest.raises(ComponentUnavailable, match="General dense baseline embedder"):
        retriever.retrieve("bayesian statistics", RetrievalMode.baseline_dense_general, top_k=2)


def test_citation_only_without_graph_degrades_to_empty(world: RetrievalWorld) -> None:
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        graph=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    items, report = retriever.retrieve_with_diagnostics(
        "modern neural retrieval", RetrievalMode.citation_only, top_k=3
    )

    assert items == []
    assert "graph_unavailable" in report.degradations


def test_graph_expanded_without_graph_returns_semantic_seeds_only(
    world: RetrievalWorld,
) -> None:
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        graph=None,
        metadata_lookup=world.papers.get,
        chunk_lookup=world.chunks.get,
        overfetch_factor=1,
        current_year=2026,
    )

    items, report = retriever.retrieve_with_diagnostics(
        "modern neural retrieval", RetrievalMode.graph_expanded, top_k=3
    )

    assert items
    assert all("graph" not in item.score_breakdown for item in items)
    assert "graph_unavailable" in report.degradations


def test_dedupe_keeps_highest_scoring_duplicate(world: RetrievalWorld) -> None:
    items = [
        RetrievedItem(paper_id="p1", chunk_id="c1", text="a", score=0.4),
        RetrievedItem(paper_id="p1", chunk_id="c1", text="a", score=0.9),
    ]

    deduped = world.retriever._dedupe(items)  # noqa: SLF001

    assert len(deduped) == 1
    assert deduped[0].score == pytest.approx(0.9)


def test_dedupe_keeps_capped_rerank_results_ahead_of_overflow(
    world: RetrievalWorld,
) -> None:
    reranked = RetrievedItem(
        paper_id="p1",
        text="reranked",
        score=-2.0,
        score_breakdown={"cross_encoder": -2.0},
    )
    overflow = RetrievedItem(paper_id="p2", text="overflow", score=0.5)

    assert world.retriever._dedupe([reranked, overflow]) == [reranked, overflow]  # noqa: SLF001


def test_keyword_item_falls_back_to_paper_metadata_when_not_a_chunk(
    world: RetrievalWorld,
) -> None:
    item = world.retriever._keyword_item("p1", 0.7, "bm25")  # noqa: SLF001

    assert item.chunk_id is None
    assert item.paper_id == "p1"
    assert item.explanation == "keyword match on metadata"


def test_semantic_only_filters_by_year_max_venue_source_and_categories() -> None:
    papers: dict[str, dict[str, object]] = {
        "p1": {
            "title": "A",
            "year": 2024,
            "venue": "SIGIR",
            "source": "arxiv",
            "abstract": "modern neural retrieval",
        },
        "p2": {
            "title": "B",
            "year": 2018,
            "venue": "KDD",
            "source": "crossref",
            "abstract": "modern neural retrieval",
            "field_of_study": "Biology",
        },
    }
    embedder = KeywordEmbedder()
    manager = IndexManager(dim=len(TERMS), initial_capacity=2, ef_search=20)
    manager.add_papers(
        list(papers),
        embedder.embed_texts([f"{p['title']} {p['abstract']}" for p in papers.values()]),
    )
    retriever = Retriever(
        embedder=embedder,
        index_manager=manager,
        metadata_lookup=papers.get,
        overfetch_factor=1,
        current_year=2026,
    )

    def ids_for(filters: dict) -> set[str]:
        return {
            item.paper_id
            for item in retriever.retrieve(
                "modern neural retrieval",
                RetrievalMode.semantic_only,
                top_k=5,
                filters=filters,
            )
        }

    assert ids_for({"year_max": 2020}) == {"p2"}
    assert ids_for({"venue": "KDD"}) == {"p2"}
    assert ids_for({"source": "arxiv"}) == {"p1"}
    assert ids_for({"categories": ["biology"]}) == {"p2"}


def test_first_connected_seed_without_graph_returns_none(world: RetrievalWorld) -> None:
    retriever = Retriever(
        embedder=world.embedder,
        index_manager=world.retriever.index_manager,
        graph=None,
        metadata_lookup=world.papers.get,
        overfetch_factor=1,
        current_year=2026,
    )
    assert retriever._first_connected_seed("p1", ["p2"]) is None  # noqa: SLF001


def test_paper_title_handles_missing_paper_id(world: RetrievalWorld) -> None:
    assert world.retriever._paper_title(None) == "seed paper"  # noqa: SLF001


def test_citation_explanation_falls_back_when_no_seeds() -> None:
    retriever = _chain_retriever()
    assert retriever._citation_explanation("c", []) == "citation expansion"  # noqa: SLF001


def test_citation_context_scores_empty_candidates_returns_empty(world: RetrievalWorld) -> None:
    assert world.retriever._citation_context_scores("q", []) == {}  # noqa: SLF001


def test_citation_context_scores_swallows_embedding_dimension_mismatch() -> None:
    manager = IndexManager(dim=4, initial_capacity=2, ef_search=20)
    manager.add_contexts(["x1"], np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    retriever = Retriever(
        embedder=_FixedVectorEmbedder(np.zeros(6, dtype=np.float32)),
        index_manager=manager,
        overfetch_factor=1,
        current_year=2026,
    )
    assert retriever._citation_context_scores("q", ["p1"]) == {}  # noqa: SLF001


def test_textual_relevance_empty_paper_ids_returns_empty(world: RetrievalWorld) -> None:
    assert world.retriever._textual_relevance("q", []) == {}  # noqa: SLF001


def test_textual_relevance_swallows_embedding_dimension_mismatch() -> None:
    manager = IndexManager(dim=4, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1"], np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    retriever = Retriever(
        embedder=_FixedVectorEmbedder(np.zeros(6, dtype=np.float32)),
        index_manager=manager,
        overfetch_factor=1,
        current_year=2026,
    )
    assert retriever._textual_relevance("q", ["p1"]) == {}  # noqa: SLF001


def test_citation_candidates_zero_max_hops_returns_empty(world: RetrievalWorld) -> None:
    report = RetrievalReport()
    result = world.retriever._citation_candidates(  # noqa: SLF001
        ["p1"], policy_for("fast"), report, max_hops=0
    )
    assert result == []


def test_graph_expansion_without_seeds_returns_empty(world: RetrievalWorld) -> None:
    report = RetrievalReport()
    assert (
        world.retriever._graph_expansion(  # noqa: SLF001
            [], policy_for("fast"), report, max_hops=2
        )
        == []
    )


def test_graph_expansion_skips_bridges_past_deadline() -> None:
    graph = _RecordingGraph(delay=0.05, fan=1)
    retriever = _graph_budget_retriever(graph)
    policy = ModePolicy(
        name="tight-time",
        candidate_k=None,
        rerank_cap=None,
        graph_depth=2,
        graph_fan_out=None,
        graph_node_budget=None,
        graph_time_budget_s=0.01,
    )
    report = RetrievalReport()

    result = retriever._graph_expansion(  # noqa: SLF001
        ["s1"], policy, report, max_hops=2
    )

    assert result  # neighbours from the completed citation_candidates call survive
    assert "graph_bridge_skipped_deadline" in report.degradations


def _token_overlap_scores(_query: str, texts: list[str]) -> list[float]:
    query_tokens = set(TOKEN_RE.findall(_query.lower()))
    return [float(len(query_tokens & set(TOKEN_RE.findall(text.lower())))) for text in texts]
