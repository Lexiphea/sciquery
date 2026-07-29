from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.ingestion import ArxivAdapter, upsert_paper
from sciquery.models import Base, Paper, PaperVersion, SourceRecord
from sciquery.schemas import PaperMetadata


def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def _arxiv_feed(version: int, updated: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v{version}</id>
        <title>Versioned arXiv Paper</title>
        <summary>Abstract v{version}.</summary>
        <published>2024-01-02T00:00:00Z</published>
        <updated>{updated}</updated>
        <author><name>Ada Lovelace</name></author>
        <link href="http://arxiv.org/pdf/2401.00001v{version}" title="pdf" type="application/pdf" />
        <link rel="license" href="http://creativecommons.org/licenses/by/4.0/" />
      </entry>
    </feed>
    """


def _arxiv_meta(feed: str) -> PaperMetadata:
    adapter = ArxivAdapter(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=feed)))
    )
    return adapter.search("versioned", 1)[0]


def test_upsert_sets_initial_version_and_pdf_content_hash(tmp_path: Path) -> None:
    factory = session_factory()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"versioned pdf")

    with factory() as session:
        paper = upsert_paper(
            session,
            PaperMetadata(title="Versioned", doi="10.1/versioned", source="test"),
            pdf_hash=hashlib.sha256(pdf.read_bytes()).hexdigest(),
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
            pdf_hash=hashlib.sha256(pdf.read_bytes()).hexdigest(),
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
            pdf_hash=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        )
        session.commit()
        paper = upsert_paper(
            session,
            PaperMetadata(title="Updated", doi="10.1/source-change", source="test"),
            pdf_hash=hashlib.sha256(pdf.read_bytes()).hexdigest(),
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


def test_arxiv_v1_then_v2_share_base_paper_and_record_history() -> None:
    factory = session_factory()
    v1 = _arxiv_meta(_arxiv_feed(1, "2024-01-05T00:00:00Z"))
    v2 = _arxiv_meta(_arxiv_feed(2, "2024-02-05T00:00:00Z"))

    with factory() as session:
        first = upsert_paper(session, v1)
        session.commit()
        second = upsert_paper(session, v2)
        session.commit()
        papers = session.scalars(select(Paper)).all()
        paper = session.get(Paper, first.paper_id)

    # Base id separates identity from version: v1 and v2 collapse to one Paper.
    assert first.paper_id == second.paper_id
    assert len(papers) == 1
    assert paper is not None
    assert paper.arxiv_id == "2401.00001"
    assert paper.arxiv_version == "2"
    history = paper.version_history
    assert history is not None
    assert [entry["version"] for entry in history] == ["1", "2"]
    assert history[0]["source_updated_at"].startswith("2024-01-05")
    assert history[1]["source_updated_at"].startswith("2024-02-05")


def test_source_record_persisted_with_license_from_atom() -> None:
    factory = session_factory()
    meta = _arxiv_meta(_arxiv_feed(1, "2024-01-05T00:00:00Z"))

    with factory() as session:
        paper = upsert_paper(session, meta)
        session.commit()
        records = session.scalars(
            select(SourceRecord).where(SourceRecord.paper_id == paper.paper_id)
        ).all()

    assert len(records) == 1
    record = records[0]
    assert record.source == "arxiv"
    assert record.license == "http://creativecommons.org/licenses/by/4.0/"
    assert record.adapter_revision == "arxiv-2026-07-15"
    assert record.raw_payload is not None
    assert record.raw_payload["base_id"] == "2401.00001"
    assert record.source_updated_at is not None


def test_source_record_deduplicated_on_repeated_identical_ingest() -> None:
    factory = session_factory()
    meta = _arxiv_meta(_arxiv_feed(1, "2024-01-05T00:00:00Z"))

    with factory() as session:
        paper = upsert_paper(session, meta)
        session.commit()
        # Re-ingest of the identical response (as the metadata-then-PDF double
        # upsert does) must not create a second audit row.
        upsert_paper(session, meta)
        session.commit()
        records = session.scalars(
            select(SourceRecord).where(SourceRecord.paper_id == paper.paper_id)
        ).all()

    assert len(records) == 1


def test_dedup_still_merges_same_doi_across_sources() -> None:
    factory = session_factory()

    with factory() as session:
        first = upsert_paper(
            session,
            PaperMetadata(title="Shared", doi="10.1/shared", source="crossref"),
        )
        session.commit()
        second = upsert_paper(
            session,
            PaperMetadata(title="Shared", doi="10.1/shared", source="openalex"),
        )
        session.commit()
        papers = session.scalars(select(Paper)).all()

    assert first.paper_id == second.paper_id
    assert len(papers) == 1
