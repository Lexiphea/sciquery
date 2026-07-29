"""Reference-following corpus expansion (ADR-004).

The seed corpus has little internal citation overlap, so most extracted
references resolve to nothing and the citation graph is empty. This module
discovers the papers the corpus *cites* (from unresolved ``Citation`` rows),
ingests the arXiv-identified ones through the normal ingestion job runner, and
then re-resolves the previously-unresolved citations against the now-expanded
corpus so real ``CITES`` edges appear.

Depth is fixed at 1 (no transitive expansion). arXiv id-list metadata fetching
is done by composing an ``id:`` OR-query and calling the existing
``ArxivAdapter.search`` interface -- no changes to ``arxiv.py`` are required and
the process-wide arXiv rate limiter still applies because the fetch flows
through the job runner's throttled ``_retry`` path. DOI-only candidates (no
extractable arXiv id) are reported but deferred: fetching them would require a
Crossref/OpenAlex by-DOI path that is out of scope here.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sciquery.graph.knowledge_graph import CITES, SEMANTICALLY_SIMILAR_TO
from sciquery.identifiers import normalize_arxiv, normalize_doi
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import Citation, GraphEdge, Paper
from sciquery.parsing.base import RawReference
from sciquery.parsing.references import extract_arxiv_id, extract_doi
from sciquery.schemas import PaperMetadata

if TYPE_CHECKING:
    from sciquery.api.container import AppState

EXPANSION_SOURCE = "expand"

MetadataFetcher = Callable[[list[str]], list[PaperMetadata]]


def _normalize_arxiv(value: str) -> str | None:
    return normalize_arxiv(value)


def corpus_graph_stats(session: Session) -> dict[str, int | float | None]:
    """Return operator-facing corpus, resolution, and persisted graph counts.

    The resolved-reference rate is based on stored ``Citation`` rows, while
    edge counts describe the latest persisted graph projection. Keeping both
    views in one report makes a missing/stale graph rebuild immediately visible.
    """
    papers = int(session.scalar(select(func.count()).select_from(Paper)) or 0)
    citations = int(session.scalar(select(func.count()).select_from(Citation)) or 0)
    resolved = int(
        session.scalar(
            select(func.count()).select_from(Citation).where(Citation.cited_paper_id.is_not(None))
        )
        or 0
    )
    graph_edges = int(session.scalar(select(func.count()).select_from(GraphEdge)) or 0)
    cites_edges = int(
        session.scalar(
            select(func.count()).select_from(GraphEdge).where(GraphEdge.edge_type == CITES)
        )
        or 0
    )
    semantic_edges = int(
        session.scalar(
            select(func.count())
            .select_from(GraphEdge)
            .where(GraphEdge.edge_type == SEMANTICALLY_SIMILAR_TO)
        )
        or 0
    )
    edge_rows = session.execute(
        select(
            GraphEdge.source_node_id,
            GraphEdge.target_node_id,
            GraphEdge.edge_type,
            GraphEdge.confidence,
        )
    ).all()
    projection = nx.Graph()
    projection.add_nodes_from(session.scalars(select(Paper.paper_id)))
    projection.add_edges_from((row.source_node_id, row.target_node_id) for row in edge_rows)
    components = list(nx.connected_components(projection))
    isolated_nodes = nx.number_of_isolates(projection)
    citation_confidences = [
        float(row.confidence)
        for row in edge_rows
        if row.edge_type == CITES and row.confidence is not None
    ]
    citing_papers = int(
        session.scalar(
            select(func.count(func.distinct(Citation.citing_paper_id))).where(
                Citation.cited_paper_id.is_not(None)
            )
        )
        or 0
    )
    cited_papers = int(
        session.scalar(
            select(func.count(func.distinct(Citation.cited_paper_id))).where(
                Citation.cited_paper_id.is_not(None)
            )
        )
        or 0
    )
    return {
        "papers": papers,
        "citations": citations,
        "resolved_citations": resolved,
        "unresolved_citations": citations - resolved,
        "resolved_reference_rate": round(resolved / citations, 6) if citations else 0.0,
        "citing_papers_with_resolved_references": citing_papers,
        "cited_papers": cited_papers,
        "graph_edges": graph_edges,
        "cites_edges": cites_edges,
        "semantic_edges": semantic_edges,
        "connected_components": len(components),
        "largest_connected_component": max(map(len, components), default=0),
        "isolated_nodes": isolated_nodes,
        "isolated_node_rate": round(isolated_nodes / papers, 6) if papers else 0.0,
        "citation_confidence_min": (
            round(min(citation_confidences), 6) if citation_confidences else None
        ),
        "citation_confidence_mean": (
            round(sum(citation_confidences) / len(citation_confidences), 6)
            if citation_confidences
            else None
        ),
        "citation_confidence_max": (
            round(max(citation_confidences), 6) if citation_confidences else None
        ),
    }


@dataclass(frozen=True)
class ExpansionCandidate:
    """A paper the corpus cites but does not yet contain.

    ``citation_count`` is the number of distinct corpus papers that cite it
    (higher = ingesting it wires up more edges). Exactly one of ``arxiv_id`` /
    ``doi`` drives fetching: arXiv-identified candidates are ingestible now;
    ``doi``-only candidates are reported but deferred.
    """

    arxiv_id: str | None
    doi: str | None
    citation_count: int
    sample_title: str | None

    @property
    def is_arxiv(self) -> bool:
        return self.arxiv_id is not None


def _corpus_identifiers(session: Session) -> tuple[set[str], set[str]]:
    """Return ``(arxiv_bases, dois)`` already present in the corpus."""
    arxiv_bases: set[str] = set()
    dois: set[str] = set()
    for paper in session.scalars(select(Paper)):
        for value in (paper.arxiv_id_key, *(paper.external_ids or {}).values()):
            if value and _looks_like_arxiv(str(value)):
                key = _normalize_arxiv(str(value))
                if key is not None:
                    arxiv_bases.add(key)
        if paper.doi_key:
            dois.add(paper.doi_key)
    return arxiv_bases, dois


_ARXIV_KEYISH_RE = re.compile(
    r"^(?:\d{4}\.\d{4,5}|[a-z][a-z-]*(?:\.[a-z]{2})?/\d{7})", re.IGNORECASE
)


def _looks_like_arxiv(value: str) -> bool:
    return bool(_ARXIV_KEYISH_RE.match(value.strip()))


def discover_expansion_candidates(
    session: Session,
    *,
    min_citation_count: int = 1,
) -> list[ExpansionCandidate]:
    """Rank the papers the corpus cites but does not contain.

    Scans ``Citation`` rows with ``cited_paper_id IS NULL``, extracts an arXiv
    id (from ``raw_reference``) or DOI (column or ``raw_reference``), dedups
    against the corpus and collapses duplicate citing papers, then ranks by the
    number of distinct corpus papers citing each candidate (descending).
    """
    existing_arxiv, existing_doi = _corpus_identifiers(session)

    # identifier -> set of distinct citing paper ids (dedups repeats within a
    # paper and counts reach across the corpus).
    arxiv_citers: dict[str, set[str]] = {}
    doi_citers: dict[str, set[str]] = {}
    arxiv_titles: dict[str, str] = {}
    doi_titles: dict[str, str] = {}

    rows = session.scalars(select(Citation).where(Citation.cited_paper_id.is_(None)))
    for citation in rows:
        raw = citation.raw_reference or ""
        arxiv_id = extract_arxiv_id(raw)
        if arxiv_id is not None:
            key = _normalize_arxiv(arxiv_id)
            if key is None:
                continue
            if key in existing_arxiv:
                continue
            arxiv_citers.setdefault(key, set()).add(citation.citing_paper_id)
            arxiv_titles.setdefault(key, citation.normalized_title or arxiv_id)
            continue
        doi = citation.doi or extract_doi(raw)
        if doi is not None:
            key = normalize_doi(doi)
            if key is None:
                continue
            if key in existing_doi:
                continue
            doi_citers.setdefault(key, set()).add(citation.citing_paper_id)
            doi_titles.setdefault(key, citation.normalized_title or doi)

    candidates: list[ExpansionCandidate] = []
    for key, citers in arxiv_citers.items():
        if len(citers) >= min_citation_count:
            candidates.append(ExpansionCandidate(key, None, len(citers), arxiv_titles.get(key)))
    for key, citers in doi_citers.items():
        if len(citers) >= min_citation_count:
            candidates.append(ExpansionCandidate(None, key, len(citers), doi_titles.get(key)))

    # Descending by reach, then a stable key so ties are deterministic.
    candidates.sort(key=lambda c: (-c.citation_count, c.arxiv_id or c.doi or ""))
    return candidates


def fetch_arxiv_metadata_by_ids(
    arxiv_ids: list[str],
    arxiv_adapter: BaseSourceAdapter,
) -> list[PaperMetadata]:
    """Fetch metadata for specific arXiv ids via the existing search interface.

    Composes an ``id:`` OR-query so the adapter's Atom-API ``search`` returns the
    targeted records. Results are filtered/ordered to the requested ids so a
    fuzzy match cannot smuggle in an unrelated paper.
    """
    if not arxiv_ids:
        return []
    query = " OR ".join(f"id:{arxiv_id}" for arxiv_id in arxiv_ids)
    fetched = arxiv_adapter.search(query, len(arxiv_ids))
    by_id = {
        key: meta
        for meta in fetched
        if meta.arxiv_id and (key := _normalize_arxiv(meta.arxiv_id)) is not None
    }
    ordered: list[PaperMetadata] = []
    for arxiv_id in arxiv_ids:
        key = _normalize_arxiv(arxiv_id)
        if key is None:
            continue
        meta = by_id.get(key)
        if meta is not None:
            ordered.append(meta)
    return ordered


class ExpansionAdapter(BaseSourceAdapter):
    """Adapter that feeds a fixed set of cited arXiv ids into the job runner.

    Wiring an adapter into the existing runner buys throttle compliance, the
    resume cursor, failure taxonomy and PDF validation for free. ``search``
    ignores the runner's free-text query and instead fetches metadata for the
    pre-selected ids; ``fetch_pdf`` delegates to the underlying arXiv adapter.
    """

    source_name = EXPANSION_SOURCE
    supports_pagination = False

    def __init__(
        self,
        arxiv_ids: list[str],
        arxiv_adapter: BaseSourceAdapter,
        *,
        metadata_fetcher: MetadataFetcher | None = None,
    ) -> None:
        self.arxiv_ids = arxiv_ids
        self._arxiv_adapter = arxiv_adapter
        self._metadata_fetcher = metadata_fetcher or (
            lambda ids: fetch_arxiv_metadata_by_ids(ids, arxiv_adapter)
        )

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        return self._metadata_fetcher(self.arxiv_ids[:max_results])

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        return self._arxiv_adapter.fetch_pdf(meta, dest_dir)


def _reference_from_citation(citation: Citation) -> RawReference:
    """Reconstruct a resolver input from a stored citation row."""
    raw = citation.raw_reference or ""
    return RawReference(
        raw_text=raw,
        title=citation.normalized_title,
        authors=citation.normalized_authors or [],
        venue=citation.venue,
        year=citation.year,
        doi=extract_doi(raw) or citation.doi,
        arxiv_id=extract_arxiv_id(raw),
        marker=citation.citation_marker,
        extraction_confidence=citation.extraction_confidence,
    )


def reresolve_unresolved_citations(
    session_factory: Callable[[], Session],
    *,
    batch_size: int = 200,
) -> int:
    """Re-resolve ``cited_paper_id IS NULL`` citations against the whole corpus.

    New corpus members do not retroactively link the citations of *older*
    papers, so after expansion we re-run resolution over the still-unresolved
    rows. Returns the number of newly-resolved citations. Idempotent.
    """
    from sciquery.api.routes.ingest import _build_resolver_corpus

    resolved = 0
    with session_factory() as session:
        citations = session.scalars(select(Citation).where(Citation.cited_paper_id.is_(None))).all()
        corpus_cache: dict[str, object] = {}
        pending = 0
        for citation in citations:
            corpus = corpus_cache.get(citation.citing_paper_id)
            if corpus is None:
                corpus = _build_resolver_corpus(session, citation.citing_paper_id)
                corpus_cache[citation.citing_paper_id] = corpus
            cited_paper_id, confidence, method = corpus.resolve(  # type: ignore[attr-defined]
                _reference_from_citation(citation)
            )
            if cited_paper_id is None:
                continue
            citation.cited_paper_id = cited_paper_id
            citation.resolution_confidence = confidence
            citation.resolution_method = method
            resolved += 1
            pending += 1
            if pending >= batch_size:
                session.commit()
                pending = 0
        if pending:
            session.commit()
    return resolved


def estimate_expansion(
    session: Session,
    *,
    max_papers: int,
    min_citation_count: int,
) -> dict[str, object]:
    """Dry-run report: the ranked candidate list and counts, no writes."""
    candidates = discover_expansion_candidates(session, min_citation_count=min_citation_count)
    arxiv_candidates = [c for c in candidates if c.is_arxiv]
    doi_only = [c for c in candidates if not c.is_arxiv]
    selected = arxiv_candidates[:max_papers]
    return {
        "dry_run": True,
        "candidate_count": len(candidates),
        "arxiv_candidate_count": len(arxiv_candidates),
        "doi_only_candidate_count": len(doi_only),
        "estimated_ingest": len(selected),
        "max_papers": max_papers,
        "min_citation_count": min_citation_count,
        "candidates": [
            {
                "arxiv_id": c.arxiv_id,
                "doi": c.doi,
                "citation_count": c.citation_count,
                "sample_title": c.sample_title,
            }
            for c in candidates
        ],
    }


def run_expansion_job(state: AppState, adapter: ExpansionAdapter, job_id: str) -> int:
    """Run an expansion job to completion and return citations newly resolved.

    Ingests the cited papers through the shared runner (metadata + PDFs +
    counters + throttle), re-resolves the older papers' dangling citations
    against the expanded corpus, then rebuilds indexes and the graph so the new
    ``CITES`` edges are picked up.
    """
    from sciquery.ingestion.pipeline import (
        process_paper_callback,
        rebuild_ingestion_indexes,
    )

    state.job_runner.reprocess_failed(
        job_id,
        adapter,
        state.session_factory,
        Path(state.settings.data_dir),
        # Expansion already performs a corpus-local re-resolution after the
        # selected papers are present. Avoid one Crossref/OpenAlex lookup per
        # extracted reference while parsing the downloaded PDFs.
        process_paper=process_paper_callback(state, resolve_references=False),
    )
    resolved = reresolve_unresolved_citations(state.session_factory)
    rebuild_ingestion_indexes(state)
    return resolved
