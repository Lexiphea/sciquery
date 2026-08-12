from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scripts.run_graph_ablation_eval import _mark_graph_outcomes, _masked_retriever

from sciquery.embedding.base import BaseEmbedder
from sciquery.graph.knowledge_graph import CITES, NetworkXKnowledgeGraph
from sciquery.index.manager import IndexManager
from sciquery.retrieval.service import Retriever


def test_masked_retriever_removes_held_out_edge_and_context() -> None:
    graph = NetworkXKnowledgeGraph()
    graph.add_citation_edge("citing", "target")
    graph.add_citation_edge("citing", "other")
    graph.add_citation_edge("citing-2", "target-2")
    contexts = {
        "held-out": {"cited_paper_id": "target"},
        "same-relation": {"cited_paper_id": "target"},
        "other": {"x": 1},
        "held-out-2": {"cited_paper_id": "target-2"},
    }
    retriever = SimpleNamespace(
        graph=graph,
        embedder=SimpleNamespace(embed_query=lambda query: [query]),
        index_manager=SimpleNamespace(
            search_contexts=lambda vector, k, allow_ids: [
                result
                for result in [
                    ("held-out", 1.0),
                    ("same-relation", 0.9),
                    ("other", 0.8),
                ]
                if allow_ids(result[0])
            ][:k]
        ),
        citation_context_lookup=contexts.get,
        citation_context_batch_lookup=lambda ids: {
            context_id: contexts[context_id] for context_id in ids if context_id in contexts
        },
    )

    masked = _masked_retriever(
        retriever,
        [
            {
                "query_id": "held-out",
                "citing_paper_id": "citing",
                "relevant_paper_ids": ["target"],
                "held_out_context_ids": ["held-out", "same-relation"],
            },
            {
                "query_id": "held-out-2",
                "citing_paper_id": "citing-2",
                "relevant_paper_ids": ["target-2"],
                "held_out_context_ids": ["held-out-2"],
            },
        ],
    )

    assert not masked.graph.graph.has_edge("citing", "target", key=CITES)
    assert masked.graph.graph.has_edge("citing", "other", key=CITES)
    assert not masked.graph.graph.has_edge("citing-2", "target-2", key=CITES)
    assert masked.citation_context_lookup("held-out") is None
    assert masked.citation_context_lookup("same-relation") is None
    assert masked.citation_context_lookup("held-out-2") is None
    assert masked.citation_context_batch_lookup(["held-out", "same-relation", "other"]) == {
        "other": {"x": 1}
    }
    assert masked.index_manager.search_contexts(object(), 1) == [("other", 0.8)]
    assert masked.embedder.embed_query("query") is masked.embedder.embed_query("query")
    assert graph.graph.has_edge("citing", "target", key=CITES)


def test_trace_graph_path_records_hops_edges_and_directions() -> None:
    graph = NetworkXKnowledgeGraph()
    graph.add_citation_edge("seed", "middle")
    graph.add_citation_edge("middle", "target")
    class Embedder(BaseEmbedder):
        model_name = "test"

        def embed_texts(self, texts: list[str]) -> np.ndarray:
            return np.zeros((len(texts), 1))

        def embed_query(self, text: str) -> np.ndarray:
            return np.zeros(1)

    retriever = Retriever(embedder=Embedder(), index_manager=IndexManager(dim=1), graph=graph)

    trace = retriever._trace_graph_path("seed", "target", edge_types=(CITES,), max_hops=2)

    assert trace is not None
    assert trace.paper_ids == ("seed", "middle", "target")
    assert trace.edge_types == (CITES, CITES)
    assert trace.directions == ("out", "out")
    assert trace.hop_count == 2


def test_graph_outcomes_mark_first_find_and_metric_regression() -> None:
    query_rows: list[dict[str, object]] = [
        {
            "query_id": "q1",
            "configuration": "dense_bm25",
            "hit_at_10": 0.0,
            "ndcg_at_10": 0.4,
            "relevant_graph_introduced": False,
        },
        {
            "query_id": "q1",
            "configuration": "dense_bm25_graph",
            "hit_at_10": 1.0,
            "ndcg_at_10": 0.5,
            "relevant_graph_introduced": True,
        },
        {
            "query_id": "q1",
            "configuration": "dense_bm25_graph_rerank",
            "hit_at_10": 0.0,
            "ndcg_at_10": 0.2,
            "relevant_graph_introduced": False,
        },
    ]
    ranked_rows: list[dict[str, object]] = [
        {
            "query_id": "q1",
            "configuration": "dense_bm25_graph_rerank",
            "graph_introduced": True,
        }
    ]

    _mark_graph_outcomes(query_rows, ranked_rows)

    assert query_rows[1]["graph_found_first_relevant"] is True
    assert query_rows[2]["topic_drift_failure"] is True
    assert ranked_rows[0]["topic_drift_failure"] is True
