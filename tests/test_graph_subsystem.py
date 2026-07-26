from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

import sciquery.graph.knowledge_graph as knowledge_graph_module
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
from sciquery.graph.knowledge_graph import _node_link_edges_kwargs
from sciquery.graph.queries import (
    citation_contexts_for,
    co_citing_papers,
    expand_cited,
    expand_citing,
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


def test_citation_path_honours_max_hops(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.citation_path("p1", "p3", max_hops=2) == ["p1", "p2", "p3"]
    assert graph.citation_path("p1", "p3", max_hops=1) == []
    # The reverse-direction candidate is bounded the same way.
    assert graph.citation_path("p3", "p1", max_hops=2) == ["p3", "p2", "p1"]
    assert graph.citation_path("p3", "p1", max_hops=1) == []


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
        assert isinstance(cites_edge.evidence, dict)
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
        assert isinstance(cites_edge.evidence, dict)
        assert cites_edge.evidence["resolver_method"] == "unknown"


@pytest.fixture
def corpus_session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.add_all(
        [
            Paper(paper_id="citing", title="Citing", year=2024),
            Paper(
                paper_id="doi_target",
                title="DOI Target",
                year=2019,
                doi="10.1234/target",
                doi_key="10.1234/target",
            ),
            Paper(
                paper_id="arxiv_target",
                title="ArXiv Target",
                year=2017,
                arxiv_id="1706.03762v5",
                arxiv_id_key="1706.03762",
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


def test_resolver_heuristic_matches_despite_diacritics() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(
            Paper(
                paper_id="diacritic_target",
                title="Über die Grundlagen der Quantenmechanik",
                authors=["Erwin Schrodinger"],
                year=1926,
            )
        )
        session.commit()

        # The reference's transliterated (accent-stripped) title still
        # resolves: normalize_title lowercases and strips punctuation but
        # never folds diacritics, so the match relies on token/ratio overlap
        # staying above threshold despite the differing bytes.
        ref = RawReference(
            raw_text="x",
            title="Uber die Grundlagen der Quantenmechanik",
            authors=["Schrodinger, E."],
            year=1926,
        )
        paper_id, _, method = _resolve_reference(session, "citing", ref)
        assert paper_id == "diacritic_target"
        assert method == RESOLVER_HEURISTIC


def test_resolver_heuristic_matches_with_missing_reference_year() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(
            Paper(
                paper_id="no_year_target",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                year=2017,
            )
        )
        session.commit()

        # No year on the reference: the year-tolerance check is skipped
        # entirely rather than rejecting the candidate.
        ref = RawReference(
            raw_text="x", title="Attention Is All You Need", authors=["Vaswani, A."], year=None
        )
        paper_id, _, method = _resolve_reference(session, "citing", ref)
        assert paper_id == "no_year_target"
        assert method == RESOLVER_HEURISTIC


def test_resolver_near_duplicate_titles_disambiguated_by_score_margin() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Paper(
                    paper_id="v1",
                    title="Deep Residual Learning for Image Classification",
                    authors=["Kaiming He"],
                    year=2015,
                ),
                # Similar enough to be a candidate too (title overlap clears
                # TITLE_MATCH_MIN, year within tolerance), but scores lower on
                # both title-exactness and year-exactness.
                Paper(
                    paper_id="v2",
                    title="Deep Residual Learning for Image Classification Tasks",
                    authors=["Kaiming He"],
                    year=2016,
                ),
            ]
        )
        session.commit()

        ref = RawReference(
            raw_text="x",
            title="Deep Residual Learning for Image Classification",
            authors=["He, K."],
            year=2015,
        )
        paper_id, _, method = _resolve_reference(session, "citing", ref)
        assert paper_id == "v1"
        assert method == RESOLVER_HEURISTIC


def test_author_overlap_matches_surname_first_comma_format() -> None:
    from sciquery.parsing.resolve import author_overlap

    assert author_overlap(["Vaswani, A."], ["Ashish Vaswani"]) == 1.0


def test_store_citations_persists_resolution_method(corpus_session: Session) -> None:
    parsed = ParsedPaper(
        references=[
            RawReference(raw_text="x", title="Whatever", doi="https://doi.org/10.1234/target"),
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


def test_influential_papers_and_similar_but_uncited(graph: NetworkXKnowledgeGraph) -> None:
    assert influential_papers(graph, ["p1", "p2"], top_n=1) == ["p3"]
    assert similar_but_uncited(graph, "p1") == ["p6"]


def test_graph_distances_use_nearest_seed(graph: NetworkXKnowledgeGraph) -> None:
    signals = GraphRankingSignals(
        candidate_paper_ids=["p1", "p2", "p3", "p7"],
        seed_paper_ids=["p1", "p3"],
        graph=graph,
        semantic_scores={},
        current_year=2026,
    )

    assert signals.breakdown["p1"]["graph_distance_score"] == 1.0
    assert signals.breakdown["p2"]["graph_distance_score"] == 0.5
    assert signals.breakdown["p3"]["graph_distance_score"] == 1.0
    assert signals.breakdown["p7"]["graph_distance_score"] == 0.0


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


# ---------------------------------------------------------------------------
# knowledge_graph.py: unknown nodes, empty inputs, cycles, traversal caps
# ---------------------------------------------------------------------------


def test_lookups_on_unknown_paper_ids_return_empty(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.cited_by("ghost") == []
    assert graph.cites("ghost") == []
    assert graph.neighbors("ghost", depth=2) == []
    assert graph.neighbors("p1", depth=0) == []
    assert graph.citation_path("ghost", "p1") == []
    assert graph.citation_path("p1", "ghost") == []


def test_bridge_and_co_citing_reject_degenerate_inputs(graph: NetworkXKnowledgeGraph) -> None:
    assert graph.bridge_papers([]) == []
    assert graph.bridge_papers(["p1"]) == []
    assert graph.co_citing_papers([]) == []


def test_self_citation_and_repeated_context_sentences_accumulate() -> None:
    kg = NetworkXKnowledgeGraph()
    kg.add_paper_node("s1", title="Self Citer")
    kg.add_citation_edge("s1", "s1", context_sentence="We extend our own prior result.")

    assert kg.cites("s1") == ["s1"]
    assert kg.cited_by("s1") == ["s1"]

    kg.add_citation_edge("s1", "s1", context_sentence="Elsewhere, we again build on it.")
    kg.add_citation_edge("s1", "s1", context_sentence="Elsewhere, we again build on it.")

    contexts = citation_contexts_for(kg, "s1", "s1")
    assert contexts == [
        "We extend our own prior result.",
        "Elsewhere, we again build on it.",
    ]

    # A later citation event to the same pair with no context sentence of its
    # own is a no-op merge: the accumulated sentences are left untouched.
    kg.add_citation_edge("s1", "s1")
    assert citation_contexts_for(kg, "s1", "s1") == [
        "We extend our own prior result.",
        "Elsewhere, we again build on it.",
    ]


def test_neighbors_follows_cycle_without_looping_forever() -> None:
    kg = NetworkXKnowledgeGraph()
    for paper_id in ("p1", "p2", "p3", "p4"):
        kg.add_paper_node(paper_id)
    kg.add_citation_edge("p1", "p2")
    kg.add_citation_edge("p2", "p3")
    kg.add_citation_edge("p3", "p1")
    kg.add_citation_edge("p3", "p4")

    assert kg.neighbors("p1", depth=5) == ["p2", "p3", "p4"]


def test_neighbors_fan_out_and_node_budget_and_min_confidence_caps() -> None:
    kg = NetworkXKnowledgeGraph()
    kg.add_paper_node("h")
    for paper_id, confidence in (("n1", 0.9), ("n2", 0.8), ("n3", 0.7), ("n4", 0.6)):
        kg.add_paper_node(paper_id)
        kg.add_citation_edge("h", paper_id, confidence=confidence)

    assert kg.neighbors("h", depth=1, fan_out=2) == ["n1", "n2"]
    assert kg.neighbors("h", depth=1, min_edge_confidence=0.75) == ["n1", "n2"]

    report: dict[str, bool] = {}
    capped = kg.neighbors("h", depth=1, node_budget=2, budget_report=report)
    assert capped == ["n1", "n2"]
    assert report == {"node_budget_reached": True}


def test_neighbors_time_budget_exceeded_marks_report_and_stops(monkeypatch) -> None:
    kg = NetworkXKnowledgeGraph()
    kg.add_paper_node("a")
    kg.add_paper_node("b")
    kg.add_citation_edge("a", "b")

    clock = iter([0.0, 100.0, 200.0])
    monkeypatch.setattr(knowledge_graph_module.time, "monotonic", lambda: next(clock))

    report: dict[str, bool] = {}
    result = kg.neighbors("a", depth=1, time_budget_s=1.0, budget_report=report)
    assert result == []
    assert report == {"time_budget_exceeded": True}


def test_citation_projection_node_filter_excludes_edges_outside_subset() -> None:
    kg = NetworkXKnowledgeGraph()
    for paper_id in ("p1", "p2", "p3"):
        kg.add_paper_node(paper_id)
    kg.add_citation_edge("p1", "p2")
    kg.add_citation_edge("p2", "p3")

    projected = kg.citation_projection({"p1", "p2"})
    assert sorted(projected.nodes) == ["p1", "p2"]
    assert list(projected.edges) == [("p1", "p2")]


def test_undirected_projection_edge_type_filter() -> None:
    kg = NetworkXKnowledgeGraph()
    for paper_id in ("a", "b", "c"):
        kg.add_paper_node(paper_id)
    kg.add_citation_edge("a", "b")
    kg.add_semantic_edge("b", "c", 0.9)

    cites_only = kg.undirected_projection(edge_types=[CITES])
    assert list(cites_only.edges) == [("a", "b")]


def test_edge_confidence_defaults_to_full_when_unset() -> None:
    # An edge added directly to the underlying graph (bypassing the helper
    # methods, e.g. a legacy load) carries no confidence/weight/score and
    # must not be silently treated as untrustworthy.
    kg = NetworkXKnowledgeGraph()
    kg.add_paper_node("x")
    kg.add_paper_node("y")
    kg.graph.add_edge("x", "y", key=CITES, edge_type=CITES)

    assert kg.neighbors("x", min_edge_confidence=0.99) == ["y"]


def test_node_link_edges_kwargs_falls_back_to_legacy_link_param() -> None:
    def legacy_signature(graph, source=None, target=None, link="links"):
        return None

    assert _node_link_edges_kwargs(legacy_signature, "links") == {"link": "links"}


# ---------------------------------------------------------------------------
# queries.py: expand helpers, empty/degenerate influential_papers, pagerank
# fallback, and multi-event context accumulation
# ---------------------------------------------------------------------------


def test_expand_cited_and_expand_citing(graph: NetworkXKnowledgeGraph) -> None:
    assert expand_cited(graph, ["p1", "p4"]) == ["p2", "p3"]
    assert expand_citing(graph, ["p2"]) == ["p1", "p4", "p5"]
    assert expand_cited(graph, ["p7"]) == []
    assert expand_citing(graph, []) == []


def test_influential_papers_empty_candidate_set_returns_empty(
    graph: NetworkXKnowledgeGraph,
) -> None:
    assert influential_papers(graph, []) == []


def test_influential_papers_falls_back_to_degree_centrality_on_pagerank_failure(
    monkeypatch, graph: NetworkXKnowledgeGraph
) -> None:
    from sciquery.graph import queries as queries_module

    def failing_pagerank(_citations):
        raise nx.PowerIterationFailedConvergence("did not converge")

    monkeypatch.setattr(queries_module.nx, "pagerank", failing_pagerank)

    result = influential_papers(graph, ["p1", "p2"], top_n=2)
    assert result == ["p2", "p3"]


# ---------------------------------------------------------------------------
# ranking.py: degenerate graphs (isolated nodes, missing attrs, uniform
# zero degrees, seeds/candidates absent from the graph)
# ---------------------------------------------------------------------------


def test_ranking_signals_on_degenerate_graph() -> None:
    kg = NetworkXKnowledgeGraph()
    kg.add_paper_node("seed", year=2020, citation_count=0)
    kg.add_paper_node("no_year", citation_count=0)
    kg.add_paper_node("no_citation_count", year=2020)
    kg.add_paper_node("isolated", year=2020, citation_count=0)
    kg.add_citation_edge("seed", "no_year")

    signals = GraphRankingSignals(
        candidate_paper_ids=["no_year", "no_citation_count", "isolated", "never_added"],
        seed_paper_ids=["seed", "missing_seed"],
        graph=kg,
        semantic_scores={},
        current_year=2026,
    )

    # No candidate has a nonzero citation count, so the log-normalized score
    # is uniformly zero rather than dividing by a zero max.
    assert all(breakdown["citation_count_score"] == 0.0 for breakdown in signals.breakdown.values())
    # Missing year and missing/absent nodes degrade gracefully to zero, not
    # an exception.
    assert signals.breakdown["no_year"]["recency_score"] == 0.0
    assert signals.breakdown["never_added"]["recency_score"] == 0.0
    assert signals.breakdown["never_added"]["graph_distance_score"] == 0.0
    # A candidate present but with no path to any (valid) seed also scores
    # zero graph distance, while an unreachable seed id is simply skipped.
    assert signals.breakdown["isolated"]["graph_distance_score"] == 0.0
    # A candidate one hop from the seed scores above zero.
    assert signals.breakdown["no_year"]["graph_distance_score"] == pytest.approx(0.5)
