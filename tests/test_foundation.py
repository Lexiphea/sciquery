from __future__ import annotations

import hashlib
import importlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

import sciquery.db as db_module
from sciquery.api.app import create_app
from sciquery.config import Settings, get_settings
from sciquery.models import Citation, Paper
from sciquery.storage import LocalBlobStore

EXPECTED_TABLES = {
    "papers",
    "chunks",
    "citations",
    "graph_edges",
    "ingestion_jobs",
    "evaluation_runs",
}

BASE_MODULES = [
    "sciquery.ingestion.base",
    "sciquery.parsing.base",
    "sciquery.embedding.base",
    "sciquery.index.base",
    "sciquery.graph.base",
    "sciquery.retrieval.base",
    "sciquery.synthesis.base",
    "sciquery.evaluation.base",
]


def test_settings_load() -> None:
    settings = get_settings()
    assert settings.chunk_size_tokens == 450
    assert settings.hnsw_m == 16
    assert settings.llm_provider in {"anthropic", "mock", "openai", "openai_compatible"}
    assert Settings.model_validate({}).semantic_edge_threshold == 0.75


def test_init_db_creates_tables(fresh_db: Settings) -> None:
    engine = db_module.init_db(fresh_db)
    tables = set(inspect(engine).get_table_names())
    assert EXPECTED_TABLES.issubset(tables)


def test_init_db_adds_missing_nullable_columns_to_existing_sqlite_db(
    tmp_path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "old.db"
    legacy_pdf = tmp_path / "pdfs" / "legacy.pdf"
    legacy_pdf.parent.mkdir()
    legacy_content = b"%PDF-1.4\nlegacy\n%%EOF"
    legacy_pdf.write_bytes(legacy_content)
    expected_hash = hashlib.sha256(legacy_content).hexdigest()
    old_engine = create_engine(f"sqlite:///{db_path}")
    with old_engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE papers (
                    paper_id VARCHAR PRIMARY KEY,
                    title TEXT,
                    abstract TEXT,
                    authors JSON,
                    venue VARCHAR,
                    year INTEGER,
                    doi VARCHAR,
                    arxiv_id VARCHAR,
                    source VARCHAR,
                    source_url VARCHAR,
                    pdf_url VARCHAR,
                    external_ids JSON,
                    pdf_path VARCHAR,
                    pdf_hash VARCHAR,
                    language VARCHAR,
                    field_of_study VARCHAR,
                    version VARCHAR,
                    metadata_confidence FLOAT,
                    content_hash VARCHAR,
                    created_at DATETIME,
                    updated_at DATETIME
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE citations (
                    citation_id VARCHAR PRIMARY KEY,
                    citing_paper_id VARCHAR,
                    cited_paper_id VARCHAR,
                    raw_reference TEXT,
                    normalized_title TEXT,
                    normalized_authors JSON,
                    year INTEGER,
                    doi VARCHAR,
                    citation_marker VARCHAR,
                    context_sentence TEXT,
                    context_paragraph TEXT,
                    section_name VARCHAR,
                    intent VARCHAR,
                    extraction_confidence FLOAT,
                    resolution_confidence FLOAT,
                    created_at DATETIME
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO papers (paper_id, title, pdf_path, pdf_hash)
                VALUES
                    ('legacy', 'Legacy PDF', :pdf_path, NULL),
                    ('missing', 'Missing PDF', :missing_path, 'existing-hash')
                """
            ),
            {
                "pdf_path": "pdfs/legacy.pdf",
                "missing_path": str(tmp_path / "pdfs" / "missing.pdf"),
            },
        )

    monkeypatch.chdir(tmp_path)
    settings = Settings(db_url=f"sqlite:///{db_path}", data_dir=str(tmp_path))
    engine = db_module.init_db(settings)

    with engine.connect() as conn:
        paper_columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
        citation_columns = {
            row[1] for row in conn.execute(text("PRAGMA table_info(citations)")).all()
        }
    assert "keywords" in paper_columns
    assert "pdf_path" in paper_columns
    assert "venue" in citation_columns
    assert legacy_pdf.exists()
    assert (tmp_path / "blobs" / f"{expected_hash}.pdf").read_bytes() == legacy_content

    with Session(engine) as session:
        papers = {paper.paper_id: paper for paper in session.scalars(select(Paper)).all()}
        assert papers["legacy"].pdf_hash == expected_hash
        assert papers["missing"].pdf_hash == "existing-hash"
        assert session.scalars(select(Citation)).all() == []

    missing_pdf = tmp_path / "pdfs" / "missing.pdf"
    missing_content = b"%PDF-1.4\nnow available\n%%EOF"
    missing_pdf.write_bytes(missing_content)
    missing_hash = hashlib.sha256(missing_content).hexdigest()
    db_module.init_db(settings)

    with engine.connect() as conn:
        migrated_columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
        migrated_hashes = dict(
            conn.execute(text("SELECT paper_id, pdf_hash FROM papers")).tuples().all()
        )
    assert "pdf_path" not in migrated_columns
    assert migrated_hashes == {"legacy": expected_hash, "missing": missing_hash}
    assert not legacy_pdf.exists()
    assert not missing_pdf.exists()
    assert (tmp_path / "blobs" / f"{missing_hash}.pdf").read_bytes() == missing_content


def test_pdf_path_migration_resolves_prefixed_and_preexisting_blobs(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "runtime" / "data"
    pdf_dir = data_dir / "pdfs"
    pdf_dir.mkdir(parents=True)
    prefixed_source = pdf_dir / "prefixed.pdf"
    prefixed_content = b"%PDF-1.4\nprefixed\n%%EOF"
    prefixed_source.write_bytes(prefixed_content)
    prefixed_hash = hashlib.sha256(prefixed_content).hexdigest()
    copied_source = pdf_dir / "copied.pdf"
    copied_content = b"%PDF-1.4\ncopied before crash\n%%EOF"
    copied_source.write_bytes(copied_content)
    copied_hash = LocalBlobStore(data_dir / "blobs").put(copied_content)

    db_path = tmp_path / "legacy.db"
    old_engine = create_engine(f"sqlite:///{db_path}")
    with old_engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE papers (
                    paper_id VARCHAR PRIMARY KEY,
                    pdf_path VARCHAR,
                    pdf_hash VARCHAR,
                    doi VARCHAR,
                    arxiv_id VARCHAR,
                    content_hash VARCHAR
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO papers (paper_id, pdf_path, pdf_hash)
                VALUES
                    ('prefixed', 'data/pdfs/prefixed.pdf', NULL),
                    ('copied', 'data/pdfs/copied.pdf', NULL)
                """
            )
        )

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    settings = Settings(db_url=f"sqlite:///{db_path}", data_dir=str(data_dir))
    engine = db_module.init_db(settings)
    db_module.init_db(settings)

    with engine.connect() as conn:
        columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)"))}
        hashes = dict(conn.execute(text("SELECT paper_id, pdf_hash FROM papers")).tuples().all())
    assert "pdf_path" not in columns
    assert hashes == {"prefixed": prefixed_hash, "copied": copied_hash}
    assert not prefixed_source.exists()
    assert not copied_source.exists()
    assert (data_dir / "blobs" / f"{prefixed_hash}.pdf").read_bytes() == prefixed_content
    assert (data_dir / "blobs" / f"{copied_hash}.pdf").read_bytes() == copied_content


def test_health_endpoint() -> None:
    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_health_live_and_ready_endpoints() -> None:
    client = TestClient(create_app())
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert "components" not in live.json()

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert "components" in ready.json()


def test_base_modules_import() -> None:
    for name in BASE_MODULES:
        importlib.import_module(name)


def test_file_backed_sqlite_uses_wal(tmp_path) -> None:
    db_module._engine = None
    db_module._SessionLocal = None
    try:
        settings = Settings(
            db_url=f"sqlite:///{tmp_path / 'wal.db'}",
            data_dir=str(tmp_path),
        )
        engine = db_module.init_db(settings)
        with engine.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode")).scalar()
            busy = conn.execute(text("PRAGMA busy_timeout")).scalar()
        assert str(mode).lower() == "wal"
        assert busy is not None
        assert int(busy) == 5000
    finally:
        db_module._engine = None
        db_module._SessionLocal = None


def test_file_backed_sqlite_respects_configured_journal_mode(tmp_path) -> None:
    db_module._engine = None
    db_module._SessionLocal = None
    try:
        settings = Settings(
            db_url=f"sqlite:///{tmp_path / 'delete.db'}",
            sqlite_journal_mode="delete",
            data_dir=str(tmp_path),
        )
        engine = db_module.init_db(settings)
        with engine.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        assert str(mode).lower() == "delete"
    finally:
        db_module._engine = None
        db_module._SessionLocal = None


def test_search_filters_to_filter_dict_only_includes_set_fields() -> None:
    from sciquery.schemas import SearchFilters

    assert SearchFilters().to_filter_dict() == {}
    assert SearchFilters(categories=[]).to_filter_dict() == {}  # falsy list excluded

    full = SearchFilters(
        year_min=2020, year_max=2024, venue="ACL", source="arxiv", categories=["cs.LG"]
    )
    assert full.to_filter_dict() == {
        "year_min": 2020,
        "year_max": 2024,
        "venue": "ACL",
        "source": "arxiv",
        "categories": ["cs.LG"],
    }


def test_code_for_status_maps_known_and_unmapped_statuses() -> None:
    from sciquery.errors import code_for_status

    assert code_for_status(404) == "NOT_FOUND"  # explicitly mapped
    assert code_for_status(418) == "VALIDATION_ERROR"  # unmapped, < 500
    assert code_for_status(599) == "INTERNAL_ERROR"  # unmapped, >= 500


def test_sciquery_error_carries_catalogue_spec_and_defaults_detail_to_title() -> None:
    from sciquery.errors import SciQueryError

    bare = SciQueryError("NOT_FOUND")
    assert bare.code == "NOT_FOUND"
    assert bare.detail is None
    assert str(bare) == "Resource not found"  # falls back to spec.title
    assert bare.spec.status == 404

    detailed = SciQueryError("SOURCE_RATE_LIMITED", "slow down", retry_after_seconds=30)
    assert str(detailed) == "slow down"
    assert detailed.retry_after_seconds == 30


def test_problem_dict_includes_detail_retry_after_and_errors_when_provided() -> None:
    from sciquery.errors import problem_dict

    body = problem_dict(
        "VALIDATION_ERROR",
        status=400,
        correlation_id="corr-1",
        detail="query too short",
        retry_after_seconds=5,
        errors=[{"field": "query", "message": "too short"}],
    )

    assert body["detail"] == "query too short"
    assert body["retry_after_seconds"] == 5
    assert body["errors"] == [{"field": "query", "message": "too short"}]


def test_settings_rejects_invalid_field_type() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings.model_validate({"hnsw_m": "not-an-integer"})


def test_in_memory_sqlite_not_switched_to_wal() -> None:
    db_module._engine = None
    db_module._SessionLocal = None
    try:
        engine = db_module.get_engine(Settings(db_url="sqlite:///:memory:"))
        with engine.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        # In-memory databases must be left untouched by the WAL configuration.
        assert str(mode).lower() != "wal"
    finally:
        db_module._engine = None
        db_module._SessionLocal = None
