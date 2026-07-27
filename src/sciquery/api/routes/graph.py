from __future__ import annotations

import re
from collections import Counter
from typing import Annotated

import networkx as nx
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import and_, or_, select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.graph.knowledge_graph import (
    CITES,
    SEMANTICALLY_SIMILAR_TO,
    NetworkXKnowledgeGraph,
)
from sciquery.models import Citation, Paper
from sciquery.schemas import ClaimHopOut, ClaimPaperOut, ClaimPathOut, PathDirection

router = APIRouter(prefix="/graph", tags=["graph"])
StateDep = Annotated[AppState, Depends(get_state)]

# Public edge-type selectors map to the internal MultiDiGraph edge keys.
_EDGE_KEYS: dict[str, set[str]] = {
    "citation": {CITES},
    "semantic": {SEMANTICALLY_SIMILAR_TO},
    "both": {CITES, SEMANTICALLY_SIMILAR_TO},
}
_EDGE_LABEL: dict[str, str] = {CITES: "citation", SEMANTICALLY_SIMILAR_TO: "semantic"}

# Per-node fan-out bound for ego expansion; keeps a hub from flooding the view
# before the node cap applies.
_EGO_FAN_OUT = 40

# Claim chains stay short to stay legible: beyond a few hops the provenance
# story is no longer one a reader can follow.
_DEFAULT_MAX_HOPS = 6
_MAX_HOPS_CAP = 10

_TITLE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "based",
    "by",
    "for",
    "from",
    "in",
    "is",
    "learning",
    "model",
    "of",
    "on",
    "or",
    "the",
    "to",
    "towards",
    "using",
    "via",
    "with",
}


@router.post("/rebuild")
def rebuild_graph(state: StateDep) -> dict[str, int]:
    graph = state.rebuild_graph()
    return {
        "nodes": graph.graph.number_of_nodes(),
        "edges": graph.graph.number_of_edges(),
    }


@router.get("/co-citing")
def co_citing(
    *,
    papers: Annotated[str, Query(min_length=1)],
    state: StateDep,
) -> list[dict[str, object]]:
    paper_ids = [paper_id.strip() for paper_id in papers.split(",") if paper_id.strip()]
    graph = state.active_graph
    if graph is None:
        return []
    return [
        {
            "paper_id": paper_id,
            "metadata": state.metadata_lookup(paper_id),
        }
        for paper_id in graph.co_citing_papers(paper_ids)
    ]


@router.get("/explore")
def explore_graph(
    *,
    state: StateDep,
    seed: str | None = None,
    depth: Annotated[int, Query(ge=1, le=2)] = 1,
    edge_types: str = "both",
    min_confidence: Annotated[float, Query(ge=0.0, le=1.0)] = 0.0,
    limit: Annotated[int, Query(ge=1, le=300)] = 100,
) -> dict[str, object]:
    """Bounded, filterable slice of the citation/semantic graph for exploration.

    With a ``seed`` this is an ego network: a budgeted breadth-first expansion
    (reusing the graph's fan-out/node-cap traversal). Without a seed it is an
    overview: the most-connected papers by degree over the filtered edge set, so
    the view has content before any paper is picked.
    """
    keys = _EDGE_KEYS.get(edge_types)
    if keys is None:
        raise HTTPException(
            status_code=422, detail="edge_types must be one of: citation, semantic, both"
        )
    if seed is not None:
        _require_paper(state, seed)

    graph = state.active_graph
    if graph is None:
        node_ids = [seed] if seed is not None else []
        nodes = _hydrate_nodes(state, node_ids, None)
        return {
            "nodes": nodes,
            "edges": [],
            "clusters": _cluster_nodes(nodes, []),
            "truncated": False,
        }

    if seed is not None:
        node_ids, truncated = _ego_nodes(graph, seed, keys, depth, min_confidence, limit)
    else:
        node_ids, truncated = _overview_nodes(graph, keys, min_confidence, limit)

    edges = _collect_edges(graph, node_ids, keys, min_confidence)
    nodes = _hydrate_nodes(state, node_ids, graph)
    return {
        "nodes": nodes,
        "edges": edges,
        "clusters": _cluster_nodes(nodes, edges),
        "truncated": truncated,
    }


@router.get("/path")
def claim_path(
    *,
    state: StateDep,
    from_paper: Annotated[str, Query(alias="from", min_length=1)],
    to_paper: Annotated[str, Query(alias="to", min_length=1)],
    max_hops: Annotated[int, Query(ge=1, le=_MAX_HOPS_CAP)] = _DEFAULT_MAX_HOPS,
) -> ClaimPathOut:
    """Claim chain: the citation path between two papers.

    Every hop names the citing and cited paper and quotes the sentence that did
    the citing, so a claim can be traced back through the literature to its
    source. Citation edges only -- a chain of "semantically similar" hops is not
    provenance. A pair with no chain is a 200 with ``reachable: false``; the
    absence of a path is an answer, not an error.
    """
    if from_paper == to_paper:
        # A paper is not its own provenance, and an empty chain reported as
        # reachable would say that it is.
        raise HTTPException(status_code=422, detail="from and to must name different papers")
    _require_paper(state, from_paper)
    _require_paper(state, to_paper)

    graph = state.active_graph
    path = graph.citation_path(from_paper, to_paper, max_hops=max_hops) if graph else []
    hops = _claim_hops(state, graph, path) if graph and path else []
    return ClaimPathOut(
        from_paper_id=from_paper,
        to_paper_id=to_paper,
        reachable=bool(path),
        direction=_path_direction(hops),
        hop_count=len(hops),
        max_hops=max_hops,
        path=path,
        hops=hops,
    )


def _claim_hops(
    state: AppState,
    graph: NetworkXKnowledgeGraph,
    path: list[str],
) -> list[ClaimHopOut]:
    # Orient each step by the real citation edge: the walk may run against it
    # when the only chain between the two papers points the other way.
    oriented = [
        (step, next_step) if graph.graph.has_edge(step, next_step, key=CITES) else (next_step, step)
        for step, next_step in zip(path, path[1:], strict=False)
    ]
    papers = _claim_papers(state, path)
    evidence = _citation_evidence(state, oriented)

    hops: list[ClaimHopOut] = []
    for (citing, cited), step in zip(oriented, path[:-1], strict=True):
        row, others = evidence.get((citing, cited), (None, 0))
        hops.append(
            ClaimHopOut(
                citing=papers[citing],
                cited=papers[cited],
                direction="forward" if citing == step else "reverse",
                citation_id=row.citation_id if row else None,
                context_sentence=row.context_sentence if row else None,
                section_name=row.section_name if row else None,
                intent=row.intent if row else None,
                resolution_confidence=row.resolution_confidence if row else None,
                other_citations=others,
            )
        )
    return hops


def _claim_papers(state: AppState, paper_ids: list[str]) -> dict[str, ClaimPaperOut]:
    with state.session_factory() as session:
        rows = session.execute(
            select(Paper.paper_id, Paper.title, Paper.year).where(Paper.paper_id.in_(paper_ids))
        ).all()
    found = {
        row.paper_id: ClaimPaperOut(paper_id=row.paper_id, title=row.title, year=row.year)
        for row in rows
    }
    # Graph-only nodes have no `Paper` row; they still belong on the chain.
    return {
        paper_id: found.get(paper_id, ClaimPaperOut(paper_id=paper_id)) for paper_id in paper_ids
    }


def _citation_evidence(
    state: AppState,
    pairs: list[tuple[str, str]],
) -> dict[tuple[str, str], tuple[Citation, int]]:
    """Best citation row per (citing, cited) pair, with the count of the rest."""
    if not pairs:
        return {}
    with state.session_factory() as session:
        rows = (
            session.execute(
                select(Citation).where(
                    or_(
                        *(
                            and_(
                                Citation.citing_paper_id == citing,
                                Citation.cited_paper_id == cited,
                            )
                            for citing, cited in pairs
                        )
                    )
                )
            )
            .scalars()
            .all()
        )

    grouped: dict[tuple[str, str], list[Citation]] = {}
    for row in rows:
        if row.cited_paper_id is not None:
            grouped.setdefault((row.citing_paper_id, row.cited_paper_id), []).append(row)
    best: dict[tuple[str, str], tuple[Citation, int]] = {}
    for pair, group in grouped.items():
        group.sort(key=lambda row: (-(row.resolution_confidence or 0.0), row.citation_id))
        best[pair] = (group[0], len(group) - 1)
    return best


def _path_direction(hops: list[ClaimHopOut]) -> PathDirection | None:
    directions = {hop.direction for hop in hops}
    if not directions:
        return None
    if directions == {"forward"}:
        return "forward"
    return "reverse" if directions == {"reverse"} else "mixed"


def _require_paper(state: AppState, paper_id: str) -> None:
    with state.session_factory() as session:
        if session.get(Paper, paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")


def _ego_nodes(
    graph: NetworkXKnowledgeGraph,
    seed: str,
    keys: set[str],
    depth: int,
    min_confidence: float,
    limit: int,
) -> tuple[list[str], bool]:
    if seed not in graph.graph:
        return [seed], False
    report: dict[str, bool] = {}
    neighbors = graph.neighbors(
        seed,
        edge_types=list(keys),
        depth=depth,
        fan_out=_EGO_FAN_OUT,
        node_budget=max(limit - 1, 0),
        min_edge_confidence=min_confidence,
        budget_report=report,
    )
    node_ids = [seed, *neighbors][:limit]
    truncated = bool(report) or len(neighbors) > limit - 1
    return node_ids, truncated


def _overview_nodes(
    graph: NetworkXKnowledgeGraph,
    keys: set[str],
    min_confidence: float,
    limit: int,
) -> tuple[list[str], bool]:
    degree: dict[str, int] = {}
    for source, target, key, attrs in graph.graph.edges(keys=True, data=True):
        if key not in keys or _edge_confidence(attrs) < min_confidence:
            continue
        degree[source] = degree.get(source, 0) + 1
        degree[target] = degree.get(target, 0) + 1
    ranked = sorted(degree.items(), key=lambda item: (-item[1], item[0]))
    truncated = len(ranked) > limit
    return [node for node, _ in ranked[:limit]], truncated


def _collect_edges(
    graph: NetworkXKnowledgeGraph,
    node_ids: list[str],
    keys: set[str],
    min_confidence: float,
) -> list[dict[str, object]]:
    node_set = set(node_ids)
    edges: list[dict[str, object]] = []
    for source, target, key, attrs in graph.graph.edges(keys=True, data=True):
        if key not in keys or source not in node_set or target not in node_set:
            continue
        confidence = _edge_confidence(attrs)
        if confidence < min_confidence:
            continue
        edge: dict[str, object] = {
            "source": source,
            "target": target,
            "type": _EDGE_LABEL[key],
            "confidence": round(confidence, 4),
        }
        if key == CITES:
            # Citation edges are directed: ``source`` cites ``target``.
            edge["direction"] = "cites"
        edges.append(edge)
    return edges


def _hydrate_nodes(
    state: AppState,
    node_ids: list[str],
    graph: NetworkXKnowledgeGraph | None,
) -> list[dict[str, object]]:
    if not node_ids:
        return []
    with state.session_factory() as session:
        rows = session.execute(
            select(
                Paper.paper_id,
                Paper.title,
                Paper.year,
                Paper.field_of_study,
                Paper.arxiv_id,
                Paper.doi,
            ).where(Paper.paper_id.in_(node_ids))
        ).all()
    meta = {row.paper_id: row for row in rows}
    nodes: list[dict[str, object]] = []
    for paper_id in node_ids:
        row = meta.get(paper_id)
        nodes.append(
            {
                "paper_id": paper_id,
                "title": row.title if row else None,
                "year": row.year if row else None,
                "field_of_study": row.field_of_study if row else None,
                "arxiv_id": row.arxiv_id if row else None,
                "doi": row.doi if row else None,
                "in_citations": len(graph.cited_by(paper_id)) if graph is not None else 0,
                "out_citations": len(graph.cites(paper_id)) if graph is not None else 0,
            }
        )
    return nodes


def _edge_confidence(attrs: dict[str, object]) -> float:
    for key in ("confidence", "weight", "score"):
        value = attrs.get(key)
        if isinstance(value, int | float):
            return float(value)
    return 1.0


def _cluster_nodes(
    nodes: list[dict[str, object]],
    edges: list[dict[str, object]],
) -> list[dict[str, object]]:
    community_graph = nx.Graph()
    community_graph.add_nodes_from(sorted(str(node["paper_id"]) for node in nodes))
    for edge in sorted(
        edges,
        key=lambda item: (str(item["source"]), str(item["target"]), str(item["type"])),
    ):
        community_graph.add_edge(
            str(edge["source"]),
            str(edge["target"]),
            weight=_edge_confidence(edge),
        )

    connected = [node for node, degree in community_graph.degree if degree > 0]
    communities = (
        list(
            nx.algorithms.community.greedy_modularity_communities(
                community_graph.subgraph(connected),
                weight="weight",
            )
        )
        if connected
        else []
    )
    communities.extend(frozenset({node}) for node in nx.isolates(community_graph))
    communities.sort(key=lambda members: (-len(members), tuple(sorted(members))))

    node_by_id = {str(node["paper_id"]): node for node in nodes}
    clusters: list[dict[str, object]] = []
    for cluster_id, members in enumerate(communities):
        member_ids = sorted(members)
        for paper_id in member_ids:
            node_by_id[paper_id]["cluster"] = cluster_id
        clusters.append(
            {
                "id": cluster_id,
                "size": len(member_ids),
                "label": _cluster_label([node_by_id[paper_id] for paper_id in member_ids]),
            }
        )
    return clusters


def _cluster_label(nodes: list[dict[str, object]]) -> str:
    counts: Counter[str] = Counter()
    for node in nodes:
        title = node.get("title")
        if isinstance(title, str):
            counts.update(
                word
                for word in re.findall(r"[a-z0-9]+", title.lower())
                if word not in _TITLE_STOPWORDS and len(word) > 1
            )
    words = sorted(counts, key=lambda word: (-counts[word], word))[:3]
    return " · ".join(words) if words else "uncategorized"
