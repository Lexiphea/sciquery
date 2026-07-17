from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from sciquery.api.routes.ingest import _resolve_reference, _store_citations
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
from sciquery.parsing.base import ParsedPaper, RawReference
from sciquery.parsing.resolve import (
    CONFIDENCE_ARXIV,
    CONFIDENCE_DOI,
    HEURISTIC_MAX,
    HEURISTIC_MIN,
    RESOLVER_ARXIV,
    RESOLVER_DOI,
    RESOLVER_HEURISTIC,
)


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
                    citation_marker="[1]",
                    resolution_confidence=0.95,
                    resolution_method="doi",
                ),
                Citation(
                    citing_paper_id="c",
                    cited_paper_id="b",
                    context_sentence="C weakly cites B.",
                    extraction_confidence=0.4,
                ),
                # Unknown confidence must default conservatively (below the
                # threshold), not to maximum confidence.
                Citation(citing_paper_id="a", cited_paper_id="c"),
            ]
        )
        session.commit()

        kg = build_graph(session, confidence_threshold=0.7)
        assert kg.cites("a") == ["b"]
        assert kg.cited_by("b") == ["a"]
        assert kg.graph.nodes["b"]["citation_count"] == 2
        assert kg.graph.nodes["a"]["authors"] == ["Ann"]
        assert kg.graph.nodes["a"]["doi"] == "10.1/a"
        assert kg.graph.nodes["a"]["keywords"] == ["rag"]
        assert citation_contexts_for(kg, "a", "b") == ["A cites B."]

        # Lowering the threshold admits the unknown-confidence edge.
        permissive = build_graph(session, confidence_threshold=0.4)
        assert permissive.cites("a") == ["b", "c"]

        add_semantic_edges(kg, [("a", "b", 0.79), ("b", "c", 0.81)], threshold=0.8)
        assert kg.neighbors("b", edge_types=[SEMANTICALLY_SIMILAR_TO]) == ["c"]

        persist_edges(session, kg)
        edges = session.scalars(select(GraphEdge)).all()
        assert {(edge.source_node_id, edge.target_node_id, edge.edge_type) for edge in edges} == {
            ("a", "b", CITES),
            ("b", "c", SEMANTICALLY_SIMILAR_TO),
        }
        cites_edge = next(edge for edge in edges if edge.edge_type == CITES)
        assert cites_edge.evidence["resolver_method"] == "doi"
        assert cites_edge.evidence["source_marker"] == "[1]"
        assert cites_edge.evidence["parser_revision"]


def test_builder_legacy_rows_get_unknown_resolver_method() -> None:
    # A legacy row predates the resolution_method column: NULL method, and its
    # confidences must never be decoded back into a fabricated method.
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="a", title="A", year=2024),
                Paper(paper_id="b", title="B", year=2020),
            ]
        )
        session.add(
            Citation(
                citing_paper_id="a",
                cited_paper_id="b",
                context_sentence="A cites B.",
                resolution_confidence=1.0,
                extraction_confidence=1.0,
                resolution_method=None,
            )
        )
        session.commit()

        kg = build_graph(session, confidence_threshold=0.7)
        persist_edges(session, kg)
        cites_edge = next(
            edge for edge in session.scalars(select(GraphEdge)) if edge.edge_type == CITES
        )
        assert cites_edge.evidence["resolver_method"] == "unknown"


@pytest.fixture
def corpus_session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.add_all(
        [
            Paper(paper_id="citing", title="Citing", year=2024),
            Paper(paper_id="doi_target", title="DOI Target", year=2019, doi="10.1234/target"),
            Paper(
                paper_id="arxiv_target",
                title="ArXiv Target",
                year=2017,
                arxiv_id="1706.03762v5",
            ),
            Paper(
                paper_id="heur_target",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani", "Noam Shazeer"],
                year=2017,
            ),
            # Two near-identical papers create an ambiguous heuristic match.
            Paper(
                paper_id="dup_a",
                title="Deep Residual Learning for Image Recognition",
                authors=["Kaiming He"],
                year=2016,
            ),
            Paper(
                paper_id="dup_b",
                title="Deep Residual Learning for Image Recognition",
                authors=["Kaiming He"],
                year=2016,
            ),
        ]
    )
    session.commit()
    return session


def test_resolver_exact_doi_and_arxiv(corpus_session: Session) -> None:
    doi_ref = RawReference(raw_text="x", title="Whatever", doi="https://doi.org/10.1234/target")
    assert _resolve_reference(corpus_session, "citing", doi_ref) == (
        "doi_target",
        CONFIDENCE_DOI,
        RESOLVER_DOI,
    )

    # Reference carries the base ID; corpus paper carries a version suffix.
    arxiv_ref = RawReference(raw_text="x", title="Whatever", arxiv_id="1706.03762")
    assert _resolve_reference(corpus_session, "citing", arxiv_ref) == (
        "arxiv_target",
        CONFIDENCE_ARXIV,
        RESOLVER_ARXIV,
    )


def test_resolver_heuristic_title_author_year(corpus_session: Session) -> None:
    ref = RawReference(
        raw_text="x",
        title="Attention Is All You Need",
        authors=["Vaswani, A.", "Shazeer, N."],
        year=2017,
    )
    paper_id, confidence, method = _resolve_reference(corpus_session, "citing", ref)
    assert paper_id == "heur_target"
    assert confidence is not None
    assert HEURISTIC_MIN <= confidence <= HEURISTIC_MAX
    assert method == RESOLVER_HEURISTIC


def test_resolver_leaves_ambiguous_unresolved(corpus_session: Session) -> None:
    ref = RawReference(
        raw_text="x",
        title="Deep Residual Learning for Image Recognition",
        authors=["He, K."],
        year=2016,
    )
    assert _resolve_reference(corpus_session, "citing", ref) == (None, None, None)


def test_resolver_no_match_returns_unresolved(corpus_session: Session) -> None:
    ref = RawReference(
        raw_text="x", title="An Entirely Unrelated Manuscript", authors=["Nobody"], year=2001
    )
    assert _resolve_reference(corpus_session, "citing", ref) == (None, None, None)


def test_store_citations_persists_resolution_method(corpus_session: Session) -> None:
    parsed = ParsedPaper(
        references=[
            RawReference(
                raw_text="x", title="Whatever", doi="https://doi.org/10.1234/target"
            ),
            RawReference(
                raw_text="y",
                title="Attention Is All You Need",
                authors=["Vaswani, A."],
                year=2017,
            ),
            RawReference(raw_text="z", title="Nothing Matches This", year=1999),
        ]
    )
    _store_citations(corpus_session, "citing", parsed)
    corpus_session.commit()

    methods = {
        citation.cited_paper_id: citation.resolution_method
        for citation in corpus_session.scalars(select(Citation))
    }
    assert methods["doi_target"] == RESOLVER_DOI
    assert methods["heur_target"] == RESOLVER_HEURISTIC
    assert methods[None] is None  # unresolved reference stores no method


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


# ---------------------------------------------------------------------------
# /graph/explore traversal helpers (pure graph functions)
# ---------------------------------------------------------------------------


def test_explore_overview_ranks_by_degree(graph: NetworkXKnowledgeGraph) -> None:
    from sciquery.api.routes.graph import _overview_nodes

    both = {CITES, SEMANTICALLY_SIMILAR_TO}
    node_ids, truncated = _overview_nodes(graph, both, 0.0, 100)
    # p2 is the busiest node; the isolated p7 never appears.
    assert node_ids[0] == "p2"
    assert "p7" not in node_ids
    assert truncated is False

    capped, capped_trunc = _overview_nodes(graph, both, 0.0, 3)
    assert capped == ["p2", "p1", "p4"]
    assert capped_trunc is True

    citation_only, _ = _overview_nodes(graph, {CITES}, 0.0, 100)
    assert citation_only[0] == "p2"
    assert "p6" not in citation_only  # p6 is only semantically linked


def test_explore_ego_nodes_bounded(graph: NetworkXKnowledgeGraph) -> None:
    from sciquery.api.routes.graph import _ego_nodes

    both = {CITES, SEMANTICALLY_SIMILAR_TO}
    depth1, truncated = _ego_nodes(graph, "p1", both, 1, 0.0, 100)
    assert set(depth1) == {"p1", "p2", "p6"}
    assert depth1[0] == "p1"
    assert truncated is False

    depth2, _ = _ego_nodes(graph, "p1", both, 2, 0.0, 100)
    assert {"p3", "p4", "p5"} <= set(depth2)

    # Node cap forces truncation and keeps only the seed.
    capped, capped_trunc = _ego_nodes(graph, "p1", both, 1, 0.0, 1)
    assert capped == ["p1"]
    assert capped_trunc is True


def test_explore_ego_min_confidence_prunes_edges(graph: NetworkXKnowledgeGraph) -> None:
    from sciquery.api.routes.graph import _ego_nodes

    # Semantic edges: p1-p6 (0.91) survives a 0.9 floor; p1-p2 (0.88) does not.
    node_ids, _ = _ego_nodes(graph, "p1", {SEMANTICALLY_SIMILAR_TO}, 1, 0.9, 100)
    assert set(node_ids) == {"p1", "p6"}


def test_explore_collect_edges_directionality(graph: NetworkXKnowledgeGraph) -> None:
    from sciquery.api.routes.graph import _collect_edges

    both = {CITES, SEMANTICALLY_SIMILAR_TO}
    edges = _collect_edges(graph, ["p1", "p2", "p6"], both, 0.0)
    by_type: dict[str, list[dict[str, object]]] = {"citation": [], "semantic": []}
    for edge in edges:
        by_type[str(edge["type"])].append(edge)

    assert len(by_type["citation"]) == 1
    cite = by_type["citation"][0]
    assert cite["source"] == "p1" and cite["target"] == "p2"
    assert cite["direction"] == "cites"

    assert len(by_type["semantic"]) == 2
    assert all("direction" not in edge for edge in by_type["semantic"])
