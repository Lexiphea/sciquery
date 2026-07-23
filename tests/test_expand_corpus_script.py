from __future__ import annotations

import pytest
from scripts.expand_corpus import run_expansion
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from sciquery.config import Settings
from sciquery.models import Base, Citation, Paper


def test_run_expansion_dry_run_is_read_only(tmp_path) -> None:
    db_path = tmp_path / "corpus.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        citing = Paper(title="Citing paper")
        session.add(citing)
        session.flush()
        session.add(
            Citation(
                citing_paper_id=citing.paper_id,
                raw_reference="Target work. arXiv:2301.00001.",
                normalized_title="Target work",
            )
        )
        session.commit()
    settings = Settings(
        db_url=f"sqlite:///{db_path}",
        data_dir=str(tmp_path / "data"),
        index_dir=str(tmp_path / "index"),
    )

    report = run_expansion(
        settings,
        max_papers=5,
        min_citation_count=1,
        dry_run=True,
    )

    assert report["dry_run"] is True
    assert report["selected_arxiv_ids"] == ["2301.00001"]
    assert report["before"] == report["after"]
    assert report["newly_resolved_citations"] == 0


@pytest.mark.parametrize(
    ("max_papers", "min_citation_count", "message"),
    [(0, 1, "max_papers"), (1, 0, "min_citation_count")],
)
def test_run_expansion_rejects_non_positive_bounds(
    tmp_path, max_papers, min_citation_count, message
) -> None:
    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'corpus.db'}",
        data_dir=str(tmp_path / "data"),
        index_dir=str(tmp_path / "index"),
    )
    with pytest.raises(ValueError, match=message):
        run_expansion(
            settings,
            max_papers=max_papers,
            min_citation_count=min_citation_count,
            dry_run=True,
        )
