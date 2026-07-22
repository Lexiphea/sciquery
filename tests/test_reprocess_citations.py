from __future__ import annotations

import pytest
import scripts.reprocess_citations as reprocess_citations_module
from scripts.reprocess_citations import build_settings, main, reprocess_citations
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.config import Settings
from sciquery.models import Base, Citation, Paper
from sciquery.parsing.resolve import RESOLVER_ARXIV, RESOLVER_DOI, RESOLVER_HEURISTIC


def _engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine


def _seed(engine) -> dict[str, str]:
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with session_factory() as session:
        doi_paper = Paper(
            title="Attention Is All You Need",
            authors=["Vaswani", "Shazeer"],
            year=2017,
            doi="10.1234/attn",
            doi_key="10.1234/attn",
        )
        arxiv_paper = Paper(
            title="Deep Residual Learning for Image Recognition",
            authors=["He", "Zhang"],
            year=2015,
            arxiv_id="1512.03385",
            arxiv_id_key="1512.03385",
        )
        heuristic_paper = Paper(
            title="A Distinctive Study of Quantum Entanglement Networks",
            authors=["Smith", "Jones"],
            year=2020,
        )
        citing_paper = Paper(title="Citing Paper", authors=["Author"], year=2023)
        session.add_all([doi_paper, arxiv_paper, heuristic_paper, citing_paper])
        session.flush()

        citations = [
            Citation(
                citing_paper_id=citing_paper.paper_id,
                cited_paper_id=None,
                raw_reference=(
                    "Vaswani, A., Shazeer, N. Attention Is All You Need. 2017. doi:10.1234/attn."
                ),
                normalized_title="Attention Is All You Need",
                normalized_authors=["Vaswani", "Shazeer"],
                year=2017,
                doi=None,
            ),
            Citation(
                citing_paper_id=citing_paper.paper_id,
                cited_paper_id=None,
                raw_reference=(
                    "He, K., Zhang, X. Deep Residual Learning for Image "
                    "Recognition. arXiv:1512.03385, 2015."
                ),
                normalized_title="Deep Residual Learning for Image Recognition",
                normalized_authors=["He", "Zhang"],
                year=2015,
                doi=None,
            ),
            Citation(
                citing_paper_id=citing_paper.paper_id,
                cited_paper_id=None,
                raw_reference=(
                    "Smith, J., Jones, K. A Distinctive Study of Quantum "
                    "Entanglement Networks. 2020."
                ),
                normalized_title="A Distinctive Study of Quantum Entanglement Networks",
                normalized_authors=["Smith", "Jones"],
                year=2020,
                doi=None,
            ),
            Citation(
                citing_paper_id=citing_paper.paper_id,
                cited_paper_id=None,
                raw_reference="Anonymous. Some completely unrelated reference. 1999.",
                normalized_title="Some completely unrelated reference",
                normalized_authors=[],
                year=1999,
                doi=None,
            ),
        ]
        session.add_all(citations)
        session.commit()

        return {
            "citing": citing_paper.paper_id,
            "doi_paper": doi_paper.paper_id,
            "arxiv_paper": arxiv_paper.paper_id,
            "heuristic_paper": heuristic_paper.paper_id,
        }


def _fetch_citations(engine) -> list[Citation]:
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with session_factory() as session:
        return list(session.scalars(select(Citation).order_by(Citation.citation_id)).all())


def test_reprocess_resolves_doi_arxiv_and_heuristic_leaves_ambiguous_unresolved() -> None:
    engine = _engine()
    ids = _seed(engine)

    result = reprocess_citations(engine)

    assert result["examined"] == 4
    assert result["resolved_by_method"] == {
        RESOLVER_DOI: 1,
        RESOLVER_ARXIV: 1,
        RESOLVER_HEURISTIC: 1,
    }
    assert result["unresolved"] == 1

    citations = _fetch_citations(engine)
    by_title = {citation.normalized_title: citation for citation in citations}

    doi_citation = by_title["Attention Is All You Need"]
    assert doi_citation.cited_paper_id == ids["doi_paper"]
    assert doi_citation.resolution_method == RESOLVER_DOI
    assert doi_citation.resolution_confidence is not None

    arxiv_citation = by_title["Deep Residual Learning for Image Recognition"]
    assert arxiv_citation.cited_paper_id == ids["arxiv_paper"]
    assert arxiv_citation.resolution_method == RESOLVER_ARXIV

    heuristic_citation = by_title["A Distinctive Study of Quantum Entanglement Networks"]
    assert heuristic_citation.cited_paper_id == ids["heuristic_paper"]
    assert heuristic_citation.resolution_method == RESOLVER_HEURISTIC

    ambiguous_citation = by_title["Some completely unrelated reference"]
    assert ambiguous_citation.cited_paper_id is None
    assert ambiguous_citation.resolution_method is None


def test_dry_run_writes_nothing() -> None:
    engine = _engine()
    _seed(engine)

    result = reprocess_citations(engine, dry_run=True)

    assert result["resolved_by_method"] == {
        RESOLVER_DOI: 1,
        RESOLVER_ARXIV: 1,
        RESOLVER_HEURISTIC: 1,
    }
    citations = _fetch_citations(engine)
    assert all(citation.cited_paper_id is None for citation in citations)
    assert all(citation.resolution_method is None for citation in citations)


def test_second_run_is_idempotent() -> None:
    engine = _engine()
    _seed(engine)

    first = reprocess_citations(engine)
    second = reprocess_citations(engine)

    # Default scope only re-examines unresolved rows; a second run finds
    # nothing left to touch and leaves prior resolutions untouched.
    assert second["examined"] == 1
    assert second["resolved_by_method"] == {}
    assert second["unresolved"] == 1

    citations_after_first = {c.citation_id: c.cited_paper_id for c in _fetch_citations(engine)}
    reprocess_citations(engine, resolve_all=True)
    citations_after_rerun = {c.citation_id: c.cited_paper_id for c in _fetch_citations(engine)}
    assert citations_after_first == citations_after_rerun
    assert first["resolved_by_method"] == {
        RESOLVER_DOI: 1,
        RESOLVER_ARXIV: 1,
        RESOLVER_HEURISTIC: 1,
    }


def test_all_flag_recomputes_already_resolved_rows_without_change() -> None:
    engine = _engine()
    ids = _seed(engine)
    reprocess_citations(engine)

    result = reprocess_citations(engine, resolve_all=True)

    assert result["examined"] == 4
    assert result["resolved_by_method"] == {
        RESOLVER_DOI: 1,
        RESOLVER_ARXIV: 1,
        RESOLVER_HEURISTIC: 1,
    }
    citations = _fetch_citations(engine)
    by_title = {citation.normalized_title: citation for citation in citations}
    assert by_title["Attention Is All You Need"].cited_paper_id == ids["doi_paper"]


def test_main_dry_run_exits_zero_and_writes_nothing(tmp_path, capsys) -> None:
    db_path = tmp_path / "citations.db"
    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    _seed(engine)
    engine.dispose()

    exit_code = main(["--db-url", db_url, "--dry-run"])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "resolved via doi: 1" in out

    verify_engine = create_engine(db_url)
    with Session(verify_engine) as session:
        citations = session.scalars(select(Citation)).all()
        assert all(citation.cited_paper_id is None for citation in citations)


def test_main_writes_and_reminds_about_graph_rebuild(tmp_path, capsys) -> None:
    db_path = tmp_path / "citations.db"
    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    _seed(engine)
    engine.dispose()

    exit_code = main(["--db-url", db_url])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "/graph/rebuild" in out

    verify_engine = create_engine(db_url)
    with Session(verify_engine) as session:
        resolved = session.scalars(
            select(Citation).where(Citation.cited_paper_id.is_not(None))
        ).all()
        assert len(resolved) == 3


def test_build_settings_uses_explicit_db_url_override() -> None:
    settings = build_settings("sqlite:///explicit.db")
    assert settings.db_url == "sqlite:///explicit.db"


def test_build_settings_falls_back_to_configured_defaults_when_no_override() -> None:
    settings = build_settings(None)
    assert isinstance(settings, Settings)


def test_main_exits_nonzero_when_database_connection_fails(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def _raise_init_db(settings: Settings) -> None:
        del settings
        raise RuntimeError("connection refused")

    monkeypatch.setattr(reprocess_citations_module, "init_db", _raise_init_db)

    exit_code = main(["--db-url", "sqlite:///:memory:"])

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Failed to connect to database" in err
    assert "connection refused" in err


def test_main_exits_nonzero_when_reprocessing_raises(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    db_path = tmp_path / "citations.db"
    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    engine.dispose()

    def _raise_reprocess(engine, **kwargs) -> dict:
        del engine, kwargs
        raise RuntimeError("resolver corpus build failed")

    monkeypatch.setattr(reprocess_citations_module, "reprocess_citations", _raise_reprocess)

    exit_code = main(["--db-url", db_url])

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Citation reprocessing failed" in err
    assert "resolver corpus build failed" in err


def test_main_threads_batch_size_and_all_flag_through_to_reprocess(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    db_path = tmp_path / "citations.db"
    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    engine.dispose()

    captured: dict[str, object] = {}

    def _spy(engine, **kwargs) -> dict:
        del engine
        captured.update(kwargs)
        return {"examined": 0, "resolved_by_method": {}, "unresolved": 0}

    monkeypatch.setattr(reprocess_citations_module, "reprocess_citations", _spy)

    exit_code = main(["--db-url", db_url, "--all", "--batch-size", "7"])

    assert exit_code == 0
    assert captured == {"resolve_all": True, "dry_run": False, "batch_size": 7}
