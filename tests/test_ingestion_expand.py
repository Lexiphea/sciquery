from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.graph import build_graph
from sciquery.ingestion import IngestionJobRunner
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.expand import (
    ExpansionAdapter,
    _normalize_arxiv,
    corpus_graph_stats,
    discover_expansion_candidates,
    estimate_expansion,
    fetch_arxiv_metadata_by_ids,
    reresolve_unresolved_citations,
)
from sciquery.ingestion.jobs import SharedRateLimiter
from sciquery.models import Base, Citation, GraphEdge, Paper
from sciquery.schemas import PaperMetadata


def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


class FakeArxivAdapter(BaseSourceAdapter):
    """Fake arXiv adapter: resolves ``id:`` OR-queries from a canned map."""

    source_name = "arxiv"

    def __init__(self, metadata: list[PaperMetadata]) -> None:
        self.by_id = {_normalize_arxiv(m.arxiv_id): m for m in metadata if m.arxiv_id}
        self.queries: list[str] = []
        self.pdf_calls = 0

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        self.queries.append(query)
        ids = re.findall(r"id:(\S+)", query)
        found = [self.by_id[_normalize_arxiv(i)] for i in ids if _normalize_arxiv(i) in self.by_id]
        return found[:max_results]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        self.pdf_calls += 1
        return None


class SpyLimiter(SharedRateLimiter):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def acquire(self, *args: object, **kwargs: object) -> None:
        self.calls += 1
        super().acquire(*args, **kwargs)  # type: ignore[arg-type]


def _seed_citation(
    session: Session,
    citing_paper_id: str,
    raw: str,
    *,
    title: str | None = None,
    doi: str | None = None,
) -> None:
    session.add(
        Citation(
            citing_paper_id=citing_paper_id,
            cited_paper_id=None,
            raw_reference=raw,
            normalized_title=title,
            doi=doi,
        )
    )


def test_discover_ranks_and_dedups() -> None:
    factory = session_factory()
    with factory() as session:
        p1 = Paper(title="Citing One")
        p2 = Paper(title="Citing Two")
        # Already in the corpus: a candidate referencing it must be skipped.
        existing = Paper(
            title="Already Here",
            arxiv_id="2001.11111",
            arxiv_id_key="2001.11111",
        )
        session.add_all([p1, p2, existing])
        session.flush()
        # 2301.00001 is cited by two distinct papers -> highest rank.
        _seed_citation(session, p1.paper_id, "Foo. arXiv:2301.00001.", title="Foo")
        _seed_citation(session, p2.paper_id, "Foo again. arXiv:2301.00001v2.")
        # 2302.00002 cited by one paper.
        _seed_citation(session, p1.paper_id, "Bar. arXiv:2302.00002.")
        # Already-in-corpus arXiv id must be deduped out.
        _seed_citation(session, p2.paper_id, "Dup. arXiv:2001.11111.")
        # DOI-only candidate.
        _seed_citation(session, p1.paper_id, "Baz et al. doi:10.1000/xyz", doi="10.1000/xyz")
        session.commit()

        candidates = discover_expansion_candidates(session, min_citation_count=1)

    arxiv = [c for c in candidates if c.is_arxiv]
    assert [c.arxiv_id for c in arxiv] == ["2301.00001", "2302.00002"]
    assert arxiv[0].citation_count == 2
    assert arxiv[1].citation_count == 1
    assert all(c.arxiv_id != "2001.11111" for c in candidates)
    doi_only = [c for c in candidates if not c.is_arxiv]
    assert len(doi_only) == 1
    assert doi_only[0].doi == "10.1000/xyz"


def test_min_citation_count_filters_low_reach() -> None:
    factory = session_factory()
    with factory() as session:
        p1 = Paper(title="Citing One")
        session.add(p1)
        session.flush()
        _seed_citation(session, p1.paper_id, "Once. arXiv:2305.00005.")
        session.commit()
        assert discover_expansion_candidates(session, min_citation_count=2) == []
        assert len(discover_expansion_candidates(session, min_citation_count=1)) == 1


def test_estimate_expansion_reports_without_writes() -> None:
    factory = session_factory()
    with factory() as session:
        p1 = Paper(title="Citing One")
        session.add(p1)
        session.flush()
        _seed_citation(session, p1.paper_id, "A. arXiv:2301.00001.")
        _seed_citation(session, p1.paper_id, "B. doi:10.1/only", doi="10.1/only")
        session.commit()
        report = estimate_expansion(session, max_papers=50, min_citation_count=1)

    assert report["dry_run"] is True
    assert report["candidate_count"] == 2
    assert report["arxiv_candidate_count"] == 1
    assert report["doi_only_candidate_count"] == 1
    assert report["estimated_ingest"] == 1
    candidates = report["candidates"]
    assert isinstance(candidates, list)
    assert len(candidates) == 2

    # No papers were created by the dry run (only the seed remains).
    with factory() as session:
        assert session.scalar(select(Paper).where(Paper.arxiv_id == "2301.00001")) is None


def test_corpus_graph_stats_reports_resolution_and_projection_counts() -> None:
    factory = session_factory()
    with factory() as session:
        citing = Paper(title="Citing")
        cited = Paper(title="Cited", arxiv_id="2301.00001")
        session.add_all([citing, cited])
        session.flush()
        _seed_citation(session, citing.paper_id, "Unresolved. arXiv:2302.00002.")
        session.add(
            Citation(
                citing_paper_id=citing.paper_id,
                cited_paper_id=cited.paper_id,
                raw_reference="Resolved. arXiv:2301.00001.",
            )
        )
        session.add_all(
            [
                GraphEdge(
                    source_node_id=citing.paper_id,
                    target_node_id=cited.paper_id,
                    edge_type="CITES",
                ),
                GraphEdge(
                    source_node_id=citing.paper_id,
                    target_node_id=cited.paper_id,
                    edge_type="SEMANTICALLY_SIMILAR_TO",
                ),
            ]
        )
        session.commit()

        stats = corpus_graph_stats(session)

    assert stats == {
        "papers": 2,
        "citations": 2,
        "resolved_citations": 1,
        "unresolved_citations": 1,
        "resolved_reference_rate": 0.5,
        "citing_papers_with_resolved_references": 1,
        "cited_papers": 1,
        "graph_edges": 2,
        "cites_edges": 1,
        "semantic_edges": 1,
        "connected_components": 1,
        "largest_connected_component": 2,
        "isolated_nodes": 0,
        "isolated_node_rate": 0.0,
        "citation_confidence_min": None,
        "citation_confidence_mean": None,
        "citation_confidence_max": None,
    }


def test_fetch_arxiv_metadata_by_ids_composes_id_query() -> None:
    adapter = FakeArxivAdapter(
        [
            PaperMetadata(title="One", arxiv_id="2301.00001", source="arxiv"),
            PaperMetadata(title="Two", arxiv_id="2302.00002", source="arxiv"),
        ]
    )
    result = fetch_arxiv_metadata_by_ids(["2302.00002", "2301.00001", "9999.99999"], adapter)

    assert adapter.queries == ["id:2302.00002 OR id:2301.00001 OR id:9999.99999"]
    # Ordered to the request and filtered to real matches (no phantom paper).
    assert [m.arxiv_id for m in result] == ["2302.00002", "2301.00001"]
    assert fetch_arxiv_metadata_by_ids([], adapter) == []


def test_expansion_adapter_caps_to_max_results() -> None:
    seen: list[list[str]] = []

    def fetcher(ids: list[str]) -> list[PaperMetadata]:
        seen.append(ids)
        return [PaperMetadata(title=i, arxiv_id=i, source="arxiv") for i in ids]

    adapter = ExpansionAdapter(
        ["2301.00001", "2302.00002", "2303.00003"],
        FakeArxivAdapter([]),
        metadata_fetcher=fetcher,
    )
    adapter.search("ignored", 2)
    assert seen == [["2301.00001", "2302.00002"]]


def test_expansion_ingests_and_resolves_dangling_citations(tmp_path: Path) -> None:
    factory = session_factory()
    with factory() as session:
        citing = Paper(title="Citing Paper")
        session.add(citing)
        session.flush()
        citing_id = citing.paper_id
        _seed_citation(session, citing_id, "Target work. arXiv:2301.00001.", title="Target Work")
        session.commit()

    arxiv = FakeArxivAdapter(
        [PaperMetadata(title="Target Work", arxiv_id="2301.00001", source="arxiv")]
    )
    adapter = ExpansionAdapter(["2301.00001"], arxiv)
    limiter = SpyLimiter()
    runner = IngestionJobRunner(
        min_request_interval_seconds=0.0, sleep=lambda _: None, rate_limiter=limiter
    )

    # 1) Ingest the cited paper (metadata stored by the runner itself).
    job = runner.run_job(adapter, "", 1, factory, tmp_path)
    assert job.status == "completed"
    assert job.papers_processed == 1
    assert limiter.calls >= 1

    with factory() as session:
        target = session.scalar(select(Paper).where(Paper.arxiv_id == "2301.00001"))
        assert target is not None
        target_id = target.paper_id
        citation = session.scalar(select(Citation).where(Citation.citing_paper_id == citing_id))
        assert citation is not None
        assert citation.cited_paper_id is None

    # 2) Re-resolve the older paper's dangling citation against the new corpus.
    resolved = reresolve_unresolved_citations(factory)
    assert resolved == 1
    # Idempotent: nothing left to resolve.
    assert reresolve_unresolved_citations(factory) == 0

    with factory() as session:
        citation = session.scalar(select(Citation).where(Citation.citing_paper_id == citing_id))
        assert citation is not None
        assert citation.cited_paper_id == target_id
        assert citation.resolution_method == "arxiv"

        # 3) The resolved citation now produces a real CITES edge.
        graph = build_graph(session)
    assert graph.graph.has_edge(citing_id, target_id)
