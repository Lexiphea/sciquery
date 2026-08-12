from __future__ import annotations

import inspect
import json
import time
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
        self._undirected: nx.Graph | None = None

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
        *,
        fan_out: int | None = None,
        node_budget: int | None = None,
        time_budget_s: float | None = None,
        min_edge_confidence: float = 0.0,
        budget_report: dict[str, bool] | None = None,
    ) -> list[str]:
        """Bounded breadth-first expansion.

        Beyond ``depth``, traversal is capped by ``fan_out`` (max neighbours
        expanded per node, chosen by descending edge confidence then id),
        ``node_budget`` (max total discovered nodes), ``time_budget_s`` (wall
        clock), and ``min_edge_confidence`` (edges below the threshold are not
        followed). When a limit truncates the walk, ``budget_report`` records it.
        """
        if paper_id not in self.graph or depth < 1:
            return []

        allowed = set(edge_types) if edge_types is not None else None
        deadline = time.monotonic() + time_budget_s if time_budget_s is not None else None
        seen = {paper_id}
        found: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(paper_id, 0)])

        while queue:
            if deadline is not None and time.monotonic() >= deadline:
                _mark(budget_report, "time_budget_exceeded")
                break
            node, distance = queue.popleft()
            if distance == depth:
                continue
            for neighbor, _confidence in self._ranked_neighbors(
                node, allowed, min_edge_confidence, fan_out
            ):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                found.add(neighbor)
                if node_budget is not None and len(found) >= node_budget:
                    _mark(budget_report, "node_budget_reached")
                    return sorted(found)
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

    def citation_path(self, a: str, b: str, *, max_hops: int | None = None) -> list[str]:
        """Shortest walk from ``a`` to ``b`` over citation edges only.

        Preference order: a directed ``a -> b`` chain, then a directed
        ``b -> a`` chain (returned ``a``-first so the node order always matches
        the arguments), then an undirected walk that may mix hop directions.
        ``max_hops`` bounds the number of edges; a candidate longer than the
        bound is skipped in favour of the next one.
        """
        if a not in self.graph or b not in self.graph:
            return []

        directed = self.citation_projection()
        path = _shortest_path(directed, a, b)
        if not _within_hops(path, max_hops):
            path = list(reversed(_shortest_path(directed, b, a)))
        if not _within_hops(path, max_hops):
            path = _shortest_path(directed.to_undirected(), a, b)
        return path if _within_hops(path, max_hops) else []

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
        self._undirected = None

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
        if edge_types is None and self._undirected is not None:
            return self._undirected
        allowed = set(edge_types) if edge_types is not None else None
        graph = nx.Graph()
        graph.add_nodes_from(self.graph.nodes)
        for source, target, key, attrs in self.graph.edges(keys=True, data=True):
            if allowed is None or key in allowed:
                graph.add_edge(source, target, **attrs)
        if edge_types is None:
            self._undirected = graph
        return graph

    def _merge_edge_attrs(
        self, source: str, target: str, edge_type: str, attrs: dict[str, object]
    ) -> None:
        existing = self.graph.get_edge_data(source, target, key=edge_type)
        if existing is not None:
            attrs = {**existing, **_merge_context_sentences(existing, attrs), **attrs}
        self.graph.add_edge(source, target, key=edge_type, **attrs)
        self._undirected = None

    def _adjacent_nodes(self, node: str, edge_types: set[str] | None) -> set[str]:
        neighbors: set[str] = set()
        for _, target, key in self.graph.out_edges(node, keys=True):
            if edge_types is None or key in edge_types:
                neighbors.add(target)
        for source, _, key in self.graph.in_edges(node, keys=True):
            if edge_types is None or key in edge_types:
                neighbors.add(source)
        return neighbors

    def _ranked_neighbors(
        self,
        node: str,
        edge_types: set[str] | None,
        min_edge_confidence: float,
        fan_out: int | None,
    ) -> list[tuple[str, float]]:
        confidences: dict[str, float] = {}
        for _, target, key, attrs in self.graph.out_edges(node, keys=True, data=True):
            self._collect_confidence(confidences, target, key, attrs, edge_types)
        for source, _, key, attrs in self.graph.in_edges(node, keys=True, data=True):
            self._collect_confidence(confidences, source, key, attrs, edge_types)
        ranked = [
            (neighbor, confidence)
            for neighbor, confidence in confidences.items()
            if confidence >= min_edge_confidence
        ]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        if fan_out is not None:
            ranked = ranked[:fan_out]
        return ranked

    @staticmethod
    def _collect_confidence(
        confidences: dict[str, float],
        neighbor: str,
        key: str,
        attrs: dict[str, object],
        edge_types: set[str] | None,
    ) -> None:
        if edge_types is not None and key not in edge_types:
            return
        confidence = _edge_confidence(attrs)
        if neighbor not in confidences or confidence > confidences[neighbor]:
            confidences[neighbor] = confidence


def _shortest_path(graph: nx.Graph, a: str, b: str) -> list[str]:
    try:
        return list(nx.shortest_path(graph, a, b))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def _within_hops(path: list[str], max_hops: int | None) -> bool:
    return bool(path) and (max_hops is None or len(path) - 1 <= max_hops)


def _edge_confidence(attrs: dict[str, object]) -> float:
    for key in ("confidence", "weight", "score"):
        value = attrs.get(key)
        if isinstance(value, int | float):
            return float(value)
    return 1.0


def _mark(report: dict[str, bool] | None, reason: str) -> None:
    if report is not None:
        report[reason] = True


def _merge_context_sentences(
    existing: dict[str, object], attrs: dict[str, object]
) -> dict[str, object]:
    sentence = attrs.get("context_sentence")
    if not isinstance(sentence, str) or not sentence:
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
