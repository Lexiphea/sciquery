from __future__ import annotations

import inspect
import json
from collections import deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from sciquery.graph.base import BaseKnowledgeGraph

CITES = "CITES"
SEMANTICALLY_SIMILAR_TO = "SEMANTICALLY_SIMILAR_TO"


class NetworkXKnowledgeGraph(BaseKnowledgeGraph):
    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

    def add_paper_node(self, paper_id: str, **attrs: object) -> None:
        self.graph.add_node(paper_id, **attrs)

    def add_citation_edge(self, citing_id: str, cited_id: str, **attrs: object) -> None:
        edge_attrs = {"edge_type": CITES, "weight": 1.0, **attrs}
        self._merge_edge_attrs(citing_id, cited_id, CITES, edge_attrs)

    def add_semantic_edge(self, a_id: str, b_id: str, weight: float, **attrs: object) -> None:
        source, target = sorted((a_id, b_id))
        edge_attrs = {
            "edge_type": SEMANTICALLY_SIMILAR_TO,
            "weight": weight,
            "score": weight,
            **attrs,
        }
        self._merge_edge_attrs(source, target, SEMANTICALLY_SIMILAR_TO, edge_attrs)

    def cited_by(self, paper_id: str) -> list[str]:
        if paper_id not in self.graph:
            return []
        return sorted(
            source for source, _, key in self.graph.in_edges(paper_id, keys=True) if key == CITES
        )

    def cites(self, paper_id: str) -> list[str]:
        if paper_id not in self.graph:
            return []
        return sorted(
            target for _, target, key in self.graph.out_edges(paper_id, keys=True) if key == CITES
        )

    def neighbors(
        self,
        paper_id: str,
        edge_types: Sequence[str] | None = None,
        depth: int = 1,
    ) -> list[str]:
        if paper_id not in self.graph or depth < 1:
            return []

        allowed = set(edge_types) if edge_types is not None else None
        seen = {paper_id}
        found: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(paper_id, 0)])

        while queue:
            node, distance = queue.popleft()
            if distance == depth:
                continue
            for neighbor in self._adjacent_nodes(node, allowed):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                found.add(neighbor)
                queue.append((neighbor, distance + 1))

        return sorted(found)

    def bridge_papers(self, paper_ids: Sequence[str]) -> list[str]:
        inputs = set(paper_ids)
        if len(inputs) < 2:
            return []

        bridges = []
        for node in self.graph.nodes:
            if node in inputs:
                continue
            connected_inputs = self._adjacent_nodes(node, None) & inputs
            if len(connected_inputs) >= 2:
                bridges.append(node)
        return sorted(bridges)

    def co_citing_papers(self, paper_ids: Sequence[str]) -> list[str]:
        inputs = set(paper_ids)
        if not inputs:
            return []

        matches = []
        for node in self.graph.nodes:
            if node in inputs:
                continue
            cited = set(self.cites(node))
            if inputs <= cited:
                matches.append(node)
        return sorted(matches)

    def citation_path(self, a: str, b: str) -> list[str]:
        if a not in self.graph or b not in self.graph:
            return []

        directed = self.citation_projection()
        try:
            return list(nx.shortest_path(directed, a, b))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            pass

        undirected = directed.to_undirected()
        try:
            return list(nx.shortest_path(undirected, a, b))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def save(self, path: Path) -> None:
        kwargs = _node_link_edges_kwargs(json_graph.node_link_data, "links")
        data = json_graph.node_link_data(self.graph, **kwargs)
        path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        edge_field = "links" if "links" in data else "edges"
        kwargs = _node_link_edges_kwargs(json_graph.node_link_graph, edge_field)
        graph = json_graph.node_link_graph(data, directed=True, multigraph=True, **kwargs)
        self.graph = nx.MultiDiGraph(graph)

    def citation_edge_attrs(self, citing_id: str, cited_id: str) -> list[dict[str, object]]:
        data = self.graph.get_edge_data(citing_id, cited_id, default={})
        return [dict(attrs) for key, attrs in data.items() if key == CITES]

    def citation_projection(self, nodes: Iterable[str] | None = None) -> nx.DiGraph:
        selected = set(nodes) if nodes is not None else None
        graph = nx.DiGraph()
        if selected is None:
            graph.add_nodes_from(self.graph.nodes)
        else:
            graph.add_nodes_from(node for node in selected if node in self.graph)

        for source, target, key, attrs in self.graph.edges(keys=True, data=True):
            if key != CITES:
                continue
            if selected is not None and (source not in selected or target not in selected):
                continue
            graph.add_edge(source, target, **attrs)
        return graph

    def undirected_projection(self, edge_types: Sequence[str] | None = None) -> nx.Graph:
        allowed = set(edge_types) if edge_types is not None else None
        graph = nx.Graph()
        graph.add_nodes_from(self.graph.nodes)
        for source, target, key, attrs in self.graph.edges(keys=True, data=True):
            if allowed is not None and key not in allowed:
                continue
            graph.add_edge(source, target, **attrs)
        return graph

    def _merge_edge_attrs(
        self, source: str, target: str, edge_type: str, attrs: dict[str, object]
    ) -> None:
        existing = self.graph.get_edge_data(source, target, key=edge_type)
        if existing is not None:
            attrs = {**existing, **_merge_context_sentences(existing, attrs), **attrs}
        self.graph.add_edge(source, target, key=edge_type, **attrs)

    def _adjacent_nodes(self, node: str, edge_types: set[str] | None) -> set[str]:
        neighbors: set[str] = set()
        for _, target, key in self.graph.out_edges(node, keys=True):
            if edge_types is None or key in edge_types:
                neighbors.add(target)
        for source, _, key in self.graph.in_edges(node, keys=True):
            if edge_types is None or key in edge_types:
                neighbors.add(source)
        return neighbors


def _merge_context_sentences(
    existing: dict[str, object], attrs: dict[str, object]
) -> dict[str, object]:
    sentence = attrs.get("context_sentence")
    if not sentence:
        return {}

    sentences = existing.get("context_sentences")
    if isinstance(sentences, list):
        merged = [*sentences]
    else:
        previous = existing.get("context_sentence")
        merged = [previous] if isinstance(previous, str) and previous else []

    if sentence not in merged:
        merged.append(sentence)
    return {"context_sentences": merged}


def _node_link_edges_kwargs(func: Any, field: str) -> dict[str, str]:
    signature = inspect.signature(func)
    if "edges" in signature.parameters:
        return {"edges": field}
    return {"link": field}
