from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from sciquery.graph import (
    CITES,
    SEMANTICALLY_SIMILAR_TO,
    GraphRankingSignals,
    NetworkXKnowledgeGraph,
    add_semantic_edges,
    build_graph,
    persist_edges,
)
from sciquery.graph.queries import (
    citation_contexts_for,
    co_citing_papers,
    find_bridges,
    influential_papers,
    similar_but_uncited,
)
from sciquery.models import Base, Citation, GraphEdge, Paper


@pytest.fixture
def graph() -> NetworkXKnowledgeGraph:
    kg = NetworkXKnowledgeGraph()
    papers = {
        "p1": {"title": "Seed", "year": 2024, "venue": "V1", "citation_count": 1},
        "p2": {"title": "Middle", "year": 2022, "venue": "V1", "citation_count": 2},
        "p3": {"title": "Sink", "year": 2020, "venue": "V2", "citation_count": 2},
        "p4": {"title": "Branch", "year": 2023, "venue": "V2", "citation_count": 0},
        "p5": {"title": "Citer", "year": 2019, "venue": "V3", "citation_count": 0},
        "p6": {"title": "Similar", "year": 2025, "venue": "V3", "citation_count": 0},
        "p7": {"title": "Isolated", "year": 2018, "venue": "V4", "citation_count": 0},
    }
    for paper_id, attrs in papers.items():
        kg.add_paper_node(paper_id, **attrs)

    kg.add_citation_edge("p1", "p2", context_sentence="p1 cites p2.", intent="background")
    kg.add_citation_edge("p2", "p3", context_sentence="p2 uses p3.", intent="method")
    kg.add_citation_edge("p4", "p3")
    kg.add_citation_edge("p4", "p2")
    kg.add_citation_edge("p5", "p2")
    kg.add_semantic_edge("p1", "p6", 0.91)
    kg.add_semantic_edge("p1", "p2", 0.88)
    kg.add_semantic_edge("p2", "p4", 0.86)
    return kg


def test_cites_and_cited_by(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.cites("p2") == ["p3"]
    assert graph.cited_by("p2") == ["p1", "p4", "p5"]
    assert citation_contexts_for(graph, "p1", "p2") == ["p1 cites p2."]


def test_neighbors_depth_and_edge_type_restriction(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.neighbors("p1", depth=2) == ["p2", "p3", "p4", "p5", "p6"]
    assert graph.neighbors("p1", edge_types=[SEMANTICALLY_SIMILAR_TO], depth=1) == [
        "p2",
        "p6",
    ]
    assert graph.neighbors("p1", edge_types=[CITES], depth=2) == ["p2", "p3", "p4", "p5"]


def test_bridge_detection(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.bridge_papers(["p1", "p3"]) == ["p2"]
    assert find_bridges(graph, ["p1", "p3"]) == ["p2"]


def test_directed_co_citing_query(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.co_citing_papers(["p2", "p3"]) == ["p4"]
    assert co_citing_papers(graph, ["p2", "p3"]) == ["p4"]


def test_citation_path_directed_undirected_and_empty(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.citation_path("p1", "p3") == ["p1", "p2", "p3"]
    assert graph.citation_path("p3", "p1") == ["p3", "p2", "p1"]
    assert graph.citation_path("p1", "p7") == []


def test_save_load_roundtrip_preserves_graph(tmp_path: Path, graph: NetworkXKnowledgeGraph) -> None:
    path = tmp_path / "graph.json"
    graph.save(path)

    loaded = NetworkXKnowledgeGraph()
    loaded.load(path)

    assert loaded.graph.nodes["p1"]["title"] == "Seed"
    assert loaded.graph.nodes["p3"]["citation_count"] == 2
    assert loaded.cites("p1") == ["p2"]
    assert loaded.neighbors("p6", edge_types=[SEMANTICALLY_SIMILAR_TO]) == ["p1"]
    assert loaded.graph["p1"]["p2"][CITES]["context_sentence"] == "p1 cites p2."


def test_builder_threshold_semantic_edges_and_persistence() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        session.add_all(
            [
                Paper(
                    paper_id="a",
                    title="A",
                    authors=["Ann"],
                    venue="V",
                    year=2024,
                    doi="10.1/a",
                    keywords=["rag"],
                ),
                Paper(paper_id="b", title="B", authors=["Bo"], venue="V", year=2020),
                Paper(paper_id="c", title="C", authors=["Cy"], venue="W", year=2019),
            ]
        )
        session.add_all(
            [
                Citation(
                    citing_paper_id="a",
                    cited_paper_id="b",
                    context_sentence="A cites B.",
                    intent="background",
                    resolution_confidence=0.95,
                ),
                Citation(
                    citing_paper_id="c",
                    cited_paper_id="b",
                    context_sentence="C weakly cites B.",
                    extraction_confidence=0.4,
                ),
                Citation(citing_paper_id="a", cited_paper_id="c"),
            ]
        )
        session.commit()

        kg = build_graph(session, confidence_threshold=0.7)
        assert kg.cites("a") == ["b", "c"]
        assert kg.cited_by("b") == ["a"]
        assert kg.graph.nodes["b"]["citation_count"] == 2
        assert kg.graph.nodes["a"]["authors"] == ["Ann"]
        assert kg.graph.nodes["a"]["doi"] == "10.1/a"
        assert kg.graph.nodes["a"]["keywords"] == ["rag"]
        assert citation_contexts_for(kg, "a", "b") == ["A cites B."]

        add_semantic_edges(kg, [("a", "b", 0.79), ("b", "c", 0.81)], threshold=0.8)
        assert kg.neighbors("b", edge_types=[SEMANTICALLY_SIMILAR_TO]) == ["c"]

        persist_edges(session, kg)
        edges = session.scalars(select(GraphEdge)).all()
        assert {(edge.source_node_id, edge.target_node_id, edge.edge_type) for edge in edges} == {
            ("a", "b", CITES),
            ("a", "c", CITES),
            ("b", "c", SEMANTICALLY_SIMILAR_TO),
        }


def test_query_helpers(graph: NetworkXKnowledgeGraph) -> None:
    assert influential_papers(graph, ["p1", "p2"], top_n=1) == ["p3"]
    assert similar_but_uncited(graph, "p1") == ["p6"]


def test_ranking_signal_ranges_weights_and_breakdown(graph: NetworkXKnowledgeGraph) -> None:
    signals = GraphRankingSignals(
        candidate_paper_ids=["p2", "p3", "p6", "p7"],
        seed_paper_ids=["p1"],
        graph=graph,
        semantic_scores={"p2": 0.2, "p3": 0.4, "p6": 0.95},
        citation_context_scores={"p3": 0.7},
        source_quality_scores={"p2": 0.8},
        current_year=2026,
    )

    assert set(signals.breakdown) == {"p2", "p3", "p6", "p7"}
    for breakdown in signals.breakdown.values():
        assert set(breakdown) == {
            "semantic_similarity_score",
            "citation_count_score",
            "recency_score",
            "graph_distance_score",
            "citation_context_relevance_score",
            "source_quality_score",
        }
        assert all(0.0 <= value <= 1.0 for value in breakdown.values())

    semantic_only = signals.combine({"semantic_similarity_score": 1.0})
    assert semantic_only["p6"] == 0.95
    assert semantic_only["p7"] == 0.0

    weighted = signals.combine(
        {
            "semantic_similarity_score": 0.5,
            "source_quality_score": 0.5,
        }
    )
    assert weighted["p2"] == pytest.approx(0.5)
