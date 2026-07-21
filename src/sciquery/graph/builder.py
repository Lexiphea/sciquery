from __future__ import annotations

from collections.abc import Iterable
from typing import SupportsFloat

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from sciquery.config import get_settings
from sciquery.graph.knowledge_graph import (
    CITES,
    SEMANTICALLY_SIMILAR_TO,
    NetworkXKnowledgeGraph,
)
from sciquery.models import Citation, GraphEdge, Paper
from sciquery.parsing.resolve import (
    PARSER_REVISION,
    UNKNOWN_CITATION_CONFIDENCE,
)

# Resolver method recorded on legacy citation rows that predate the
# resolution_method column. Never inferred from confidence bands.
_UNKNOWN_RESOLVER_METHOD = "unknown"


def build_graph(
    session: Session, confidence_threshold: float | None = None
) -> NetworkXKnowledgeGraph:
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else get_settings().citation_confidence_threshold
    )
    graph = NetworkXKnowledgeGraph()
    citation_counts = _citation_counts(session)

    for paper in session.scalars(select(Paper)):
        graph.add_paper_node(
            paper.paper_id,
            title=paper.title,
            year=paper.year,
            venue=paper.venue,
            doi=paper.doi,
            keywords=paper.keywords or [],
            authors=paper.authors,
            citation_count=citation_counts.get(paper.paper_id, 0),
        )

    citations = session.scalars(select(Citation).where(Citation.cited_paper_id.is_not(None)))
    for citation in citations:
        cited_id = citation.cited_paper_id
        if cited_id is None:
            continue
        confidence = _citation_confidence(citation)
        if confidence < threshold:
            continue
        graph.add_citation_edge(
            citation.citing_paper_id,
            cited_id,
            context_sentence=citation.context_sentence,
            intent=citation.intent,
            confidence=confidence,
            resolver_method=citation.resolution_method or _UNKNOWN_RESOLVER_METHOD,
            source_marker=citation.citation_marker,
            parser_revision=PARSER_REVISION,
        )

    return graph


def add_semantic_edges(
    graph: NetworkXKnowledgeGraph,
    similarity_pairs: Iterable[tuple[str, str, float]],
    threshold: float | None = None,
) -> None:
    cutoff = threshold if threshold is not None else get_settings().semantic_edge_threshold
    for a_id, b_id, score in similarity_pairs:
        if score >= cutoff:
            graph.add_semantic_edge(a_id, b_id, score)


def persist_edges(session: Session, graph: NetworkXKnowledgeGraph) -> None:
    session.execute(delete(GraphEdge))
    for source, target, key, attrs in graph.graph.edges(keys=True, data=True):
        session.add(
            GraphEdge(
                source_node_id=source,
                target_node_id=target,
                edge_type=attrs.get("edge_type", key),
                weight=_as_float(attrs.get("weight")),
                confidence=_as_float(attrs.get("confidence")),
                evidence=_edge_evidence(attrs),
            )
        )
    session.flush()


def _citation_counts(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(Citation.cited_paper_id, func.count())
        .where(Citation.cited_paper_id.is_not(None))
        .group_by(Citation.cited_paper_id)
    )
    return {paper_id: count for paper_id, count in rows if paper_id is not None}


def _citation_confidence(citation: Citation) -> float:
    if citation.resolution_confidence is not None:
        return float(citation.resolution_confidence)
    if citation.extraction_confidence is not None:
        return float(citation.extraction_confidence)
    # Unknown confidence must not become maximum confidence (ADR-009).
    return UNKNOWN_CITATION_CONFIDENCE


def _as_float(value: object) -> float | None:
    if not isinstance(value, str | bytes | SupportsFloat):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _edge_evidence(attrs: dict[str, object]) -> dict[str, object] | None:
    evidence = {
        "context_sentence": attrs.get("context_sentence"),
        "context_sentences": attrs.get("context_sentences"),
        "intent": attrs.get("intent"),
        "resolver_method": attrs.get("resolver_method"),
        "source_marker": attrs.get("source_marker"),
        "parser_revision": attrs.get("parser_revision"),
    }
    compact = {key: value for key, value in evidence.items() if value is not None}
    if attrs.get("edge_type") == SEMANTICALLY_SIMILAR_TO:
        compact["score"] = attrs.get("score", attrs.get("weight"))
    if attrs.get("edge_type") == CITES and attrs.get("confidence") is not None:
        compact["confidence"] = attrs["confidence"]
    return compact or None
