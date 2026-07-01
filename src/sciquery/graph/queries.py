from __future__ import annotations

from collections.abc import Sequence

import networkx as nx

from sciquery.graph.knowledge_graph import (
    SEMANTICALLY_SIMILAR_TO,
    NetworkXKnowledgeGraph,
)


def expand_cited(graph: NetworkXKnowledgeGraph, paper_ids: Sequence[str]) -> list[str]:
    cited = set()
    for paper_id in paper_ids:
        cited.update(graph.cites(paper_id))
    return sorted(cited)


def expand_citing(graph: NetworkXKnowledgeGraph, paper_ids: Sequence[str]) -> list[str]:
    citing = set()
    for paper_id in paper_ids:
        citing.update(graph.cited_by(paper_id))
    return sorted(citing)


def find_bridges(graph: NetworkXKnowledgeGraph, paper_ids: Sequence[str]) -> list[str]:
    return graph.bridge_papers(paper_ids)


def co_citing_papers(graph: NetworkXKnowledgeGraph, paper_ids: Sequence[str]) -> list[str]:
    return graph.co_citing_papers(paper_ids)


def influential_papers(
    graph: NetworkXKnowledgeGraph, paper_ids: Sequence[str], top_n: int = 10
) -> list[str]:
    induced = set(paper_ids)
    for paper_id in paper_ids:
        induced.update(graph.neighbors(paper_id, depth=1))

    citations = graph.citation_projection(induced)
    if citations.number_of_nodes() == 0:
        return []

    try:
        scores = nx.pagerank(citations)
    except nx.PowerIterationFailedConvergence:
        scores = nx.degree_centrality(citations.to_undirected())

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [paper_id for paper_id, _ in ranked[:top_n]]


def similar_but_uncited(graph: NetworkXKnowledgeGraph, paper_id: str) -> list[str]:
    semantic = graph.neighbors(paper_id, edge_types=[SEMANTICALLY_SIMILAR_TO], depth=1)
    cited = set(graph.cites(paper_id))
    citing = set(graph.cited_by(paper_id))
    return sorted(node for node in semantic if node not in cited and node not in citing)


def citation_contexts_for(
    graph: NetworkXKnowledgeGraph, citing_id: str, cited_id: str
) -> list[str]:
    contexts: list[str] = []
    for attrs in graph.citation_edge_attrs(citing_id, cited_id):
        sentences = attrs.get("context_sentences")
        if isinstance(sentences, list):
            contexts.extend(sentence for sentence in sentences if isinstance(sentence, str))
        sentence = attrs.get("context_sentence")
        if isinstance(sentence, str) and sentence not in contexts:
            contexts.append(sentence)
    return contexts
