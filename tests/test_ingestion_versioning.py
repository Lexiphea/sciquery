from __future__ import annotations

import hashlib
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.ingestion import upsert_paper
from sciquery.models import Base, PaperVersion
from sciquery.schemas import PaperMetadata


def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_upsert_sets_initial_version_and_pdf_content_hash(tmp_path: Path) -> None:
    factory = session_factory()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"versioned pdf")

    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(title="Versioned", doi="10.1/versioned", source="test"),
            pdf_path=pdf,
        )
        session.commit()

    assert paper.version == "1"
    assert paper.content_hash == hashlib.sha256(b"versioned pdf").hexdigest()


def test_upsert_first_pdf_after_metadata_does_not_increment_version(tmp_path: Path) -> None:
    factory = session_factory()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"first pdf")

    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(title="Source Paper", doi="10.1/source", source="test"),
        )
        session.commit()
        paper = upsert_paper(
            session,
            PaperMetadata(title="Source Paper", doi="10.1/source", source="test"),
            pdf_path=pdf,
        )
        session.commit()
        versions = session.scalars(
            select(PaperVersion).where(PaperVersion.paper_id == paper.paper_id)
        ).all()

    assert paper.version == "1"
    assert paper.content_hash == hashlib.sha256(b"first pdf").hexdigest()
    assert versions == []


def test_upsert_title_change_after_first_pdf_increments_version(tmp_path: Path) -> None:
    factory = session_factory()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"stable pdf")

    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(title="Original", doi="10.1/source-change", source="test"),
        )
        session.commit()
        paper = upsert_paper(
            session,
            PaperMetadata(title="Original", doi="10.1/source-change", source="test"),
            pdf_path=pdf,
        )
        session.commit()
        paper = upsert_paper(
            session,
            PaperMetadata(title="Updated", doi="10.1/source-change", source="test"),
            pdf_path=pdf,
        )
        session.commit()
        versions = session.scalars(
            select(PaperVersion).where(PaperVersion.paper_id == paper.paper_id)
        ).all()

    assert paper.version == "2"
    assert len(versions) == 1
    assert versions[0].changed_fields == ["title"]


def test_upsert_changed_metadata_increments_version_and_records_fields() -> None:
    factory = session_factory()

    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(title="Original", doi="10.1/change", source="test"),
        )
        session.commit()
        paper = upsert_paper(
            session,
            PaperMetadata(title="Updated", doi="10.1/change", source="test"),
        )
        session.commit()
        versions = session.scalars(
            select(PaperVersion).where(PaperVersion.paper_id == paper.paper_id)
        ).all()

    assert paper.version == "2"
    assert len(versions) == 1
    assert versions[0].version == "2"
    assert versions[0].changed_fields == ["title", "content_hash"]


def test_upsert_unchanged_metadata_does_not_increment_version() -> None:
    factory = session_factory()

    with factory() as session:
        first = upsert_paper(
            session,
            PaperMetadata(title="Stable", doi="10.1/stable", source="test"),
        )
        session.commit()
        second = upsert_paper(
            session,
            PaperMetadata(title="Stable", doi="10.1/stable", source="test"),
        )
        session.commit()
        versions = session.scalars(select(PaperVersion)).all()

    assert first.paper_id == second.paper_id
    assert second.version == "1"
    assert versions == []
