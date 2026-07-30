from __future__ import annotations

import logging
import sqlite3
import sqlite3.dbapi2 as sqlite3_dbapi2
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, text

import sciquery.db as db_module
from sciquery.config import Settings


def test_get_engine_creates_and_reuses_singleton(fresh_db: Settings) -> None:
    engine1 = db_module.get_engine(fresh_db)
    engine2 = db_module.get_engine(fresh_db)
    assert engine1 is engine2
    assert str(engine1.url) == fresh_db.db_url


def test_get_engine_swaps_when_settings_url_changes(fresh_db: Settings, tmp_path: Path) -> None:
    first = db_module.get_engine(fresh_db)
    other = Settings(
        db_url=f"sqlite:///{tmp_path / 'other.db'}",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
    )
    second = db_module.get_engine(other)
    assert second is not first
    assert str(second.url) == other.db_url


def test_get_engine_defaults_when_no_settings_given(
    fresh_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db_module, "get_settings", lambda: fresh_db)
    engine = db_module.get_engine()
    assert str(engine.url) == fresh_db.db_url
    # A second call with no settings reuses the already-initialized engine.
    assert db_module.get_engine() is engine


def test_get_sessionmaker_lazily_initializes_engine(fresh_db: Settings) -> None:
    assert db_module._SessionLocal is None
    factory = db_module.get_sessionmaker()
    assert factory is not None
    assert db_module._SessionLocal is factory
    # Calling again returns the same sessionmaker without re-initializing.
    assert db_module.get_sessionmaker() is factory


def test_session_scope_commits_on_success(fresh_db: Settings) -> None:
    db_module.init_db(fresh_db)
    with db_module.session_scope() as session:
        session.execute(text("SELECT 1"))
    # A fresh session sees a clean, usable connection afterwards.
    with db_module.session_scope() as session:
        assert session.execute(text("SELECT 1")).scalar() == 1


def test_session_scope_rolls_back_and_reraises_on_exception(fresh_db: Settings) -> None:
    db_module.init_db(fresh_db)

    class _Boom(Exception):
        pass

    with pytest.raises(_Boom):
        with db_module.session_scope() as session:
            session.execute(text("SELECT 1"))
            raise _Boom("boom")

    # The session used by the failed block is closed; a new scope still works.
    with db_module.session_scope() as session:
        assert session.execute(text("SELECT 1")).scalar() == 1


def test_add_missing_sqlite_columns_skips_non_sqlite_dialect() -> None:
    class _FakeDialect:
        name = "postgresql"

    class _FakeEngine:
        dialect = _FakeDialect()

        def begin(self):  # pragma: no cover - must never be called
            raise AssertionError("begin() should not be called for non-sqlite dialects")

    # Must return without touching the engine at all.
    db_module._add_missing_sqlite_columns(_FakeEngine())  # type: ignore[arg-type]


def test_add_missing_sqlite_columns_adds_column_to_existing_table(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE papers (paper_id VARCHAR PRIMARY KEY)"))

    db_module._add_missing_sqlite_columns(engine)

    with engine.connect() as conn:
        columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
    assert "keywords" in columns
    assert "license" in columns


def test_migrate_identifier_keys_backfills_and_replaces_raw_unique_indexes(
    tmp_path: Path,
) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy-identifiers.db'}", future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE papers (paper_id VARCHAR PRIMARY KEY, source VARCHAR, "
                "doi VARCHAR, arxiv_id VARCHAR, pdf_hash VARCHAR)"
            )
        )
        conn.execute(text("CREATE UNIQUE INDEX ix_papers_doi ON papers (doi)"))
        conn.execute(text("CREATE UNIQUE INDEX ix_papers_arxiv_id ON papers (arxiv_id)"))
        conn.execute(
            text(
                "INSERT INTO papers VALUES "
                "('p1', 'crossref', 'HTTPS://DOI.ORG/10.5555/Mixed', "
                "'Math.GT/0309136V2', NULL), "
                "('legacy-pdf', 'crossref', '10.5555/AdapterValue', "
                "'2501.12345', 'pdf-hash')"
            )
        )

    db_module._add_missing_sqlite_columns(engine)
    db_module._migrate_identifier_keys(engine)

    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT doi_key, arxiv_id_key FROM papers WHERE paper_id = 'p1'")
        ).one()
        legacy_pdf_keys = conn.execute(
            text("SELECT doi_key, arxiv_id_key FROM papers WHERE paper_id = 'legacy-pdf'")
        ).one()
        indexes = {
            item[1]: bool(item[2]) for item in conn.execute(text("PRAGMA index_list(papers)")).all()
        }
        conn.execute(
            text(
                "INSERT INTO papers (paper_id, source, doi, arxiv_id, pdf_hash) "
                "VALUES ('p2', '', 'HTTPS://DOI.ORG/10.5555/Mixed', "
                "'Math.GT/0309136V2', 'other-pdf-hash')"
            )
        )

    db_module._migrate_identifier_keys(engine)
    with engine.connect() as conn:
        untrusted_keys = conn.execute(
            text("SELECT doi_key, arxiv_id_key FROM papers WHERE paper_id = 'p2'")
        ).one()

    assert row == ("10.5555/mixed", "math.gt/0309136")
    assert legacy_pdf_keys == ("10.5555/adaptervalue", "2501.12345")
    assert untrusted_keys == (None, None)
    assert indexes["ix_papers_doi"] is False
    assert indexes["ix_papers_arxiv_id"] is False
    assert indexes["ix_papers_doi_key"] is True
    assert indexes["ix_papers_arxiv_id_key"] is True


def test_migrate_identifier_keys_keeps_first_normalized_collision(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'identifier-conflict.db'}", future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE papers (paper_id VARCHAR PRIMARY KEY, source VARCHAR, "
                "doi VARCHAR, arxiv_id VARCHAR, pdf_hash VARCHAR)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO papers VALUES "
                "('p1', 'crossref', '10.5555/Mixed', NULL, NULL), "
                "('p2', 'openalex', 'https://doi.org/10.5555/mixed', NULL, NULL)"
            )
        )

    settings = Settings(
        db_url=str(engine.url),
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
    )
    monkeypatch.setattr(db_module, "get_engine", lambda _settings=None: engine)
    with caplog.at_level(logging.WARNING, logger="sciquery.db"):
        assert db_module.init_db(settings) is engine

    with engine.connect() as conn:
        rows = conn.execute(text("SELECT paper_id, doi_key FROM papers ORDER BY paper_id")).all()

    assert rows == [("p1", "10.5555/mixed"), ("p2", None)]
    warning = next(
        record
        for record in caplog.records
        if record.getMessage() == "identifier_key_migration_collision"
    )
    assert warning.__dict__["identifier_key"] == "10.5555/mixed"
    assert warning.__dict__["owner_paper_id"] == "p1"
    assert warning.__dict__["conflicting_paper_id"] == "p2"


def test_second_init_db_skips_identifier_row_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'already-migrated.db'}", future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE papers (paper_id VARCHAR PRIMARY KEY, source VARCHAR, "
                "doi VARCHAR, arxiv_id VARCHAR, pdf_hash VARCHAR)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO papers VALUES "
                "('p1', 'crossref', '10.5555/Mixed', '2501.12345', 'pdf-hash')"
            )
        )
    settings = Settings(
        db_url=str(engine.url),
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
    )
    monkeypatch.setattr(db_module, "get_engine", lambda _settings=None: engine)
    db_module.init_db(settings)

    statements: list[str] = []

    @event.listens_for(engine, "before_cursor_execute")
    def record_statement(_conn, _cursor, statement, _parameters, _context, _executemany) -> None:
        statements.append(statement)

    db_module.init_db(settings)

    assert not any("UPDATE papers SET doi_key" in statement for statement in statements)


def test_add_missing_sqlite_columns_links_legacy_evidence_packages(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy-evidence.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    with engine.begin() as conn:
        conn.execute(
            text("CREATE TABLE evidence_packages (evidence_package_id VARCHAR PRIMARY KEY)")
        )

    db_module._add_missing_sqlite_columns(engine)

    with engine.connect() as conn:
        columns = {
            row[1] for row in conn.execute(text("PRAGMA table_info(evidence_packages)")).all()
        }
    assert "search_run_id" in columns


def test_add_missing_sqlite_columns_marks_legacy_papers_unread(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy-reading.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE papers (paper_id VARCHAR PRIMARY KEY)"))
        conn.execute(text("INSERT INTO papers (paper_id) VALUES ('p1')"))

    db_module._add_missing_sqlite_columns(engine)

    with engine.connect() as conn:
        row = conn.execute(text("SELECT reading_status, last_page FROM papers")).one()
    assert row == ("unread", None)


def test_add_missing_sqlite_columns_leaves_legacy_conversations_unscoped(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy-conversations.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE conversations (id VARCHAR PRIMARY KEY)"))
        conn.execute(text("INSERT INTO conversations (id) VALUES ('c1')"))

    db_module._add_missing_sqlite_columns(engine)

    # A pre-existing conversation is not a comparison, which a NULL already says.
    with engine.connect() as conn:
        assert conn.execute(text("SELECT paper_ids FROM conversations")).one() == (None,)


def test_init_db_is_idempotent_across_calls(fresh_db: Settings) -> None:
    engine1 = db_module.init_db(fresh_db)
    engine2 = db_module.init_db(fresh_db)
    assert engine1 is engine2
    with engine1.connect() as conn:
        columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
    assert "keywords" in columns


def test_configure_sqlite_engine_skips_in_memory_databases() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    configured = db_module._configure_sqlite_engine(engine)
    assert configured is engine
    # No pragma-setting listener was attached; a plain connection has no WAL flip.
    with engine.connect() as conn:
        mode = conn.exec_driver_sql("PRAGMA journal_mode").scalar()
    assert mode != "wal"


def test_configure_sqlite_engine_enables_wal_for_file_backed_db(tmp_path: Path) -> None:
    db_path = tmp_path / "wal.db"
    engine = db_module._make_engine(f"sqlite:///{db_path}")
    with engine.connect() as conn:
        mode = conn.exec_driver_sql("PRAGMA journal_mode").scalar()
    assert mode == "wal"


class _FakeCursor:
    """Wraps a real sqlite3 cursor, letting a test override one statement's effect."""

    def __init__(self, real_cursor: sqlite3.Cursor, intercept) -> None:  # type: ignore[no-untyped-def]
        self._real = real_cursor
        self._intercept = intercept

    def execute(self, sql, *args, **kwargs):  # type: ignore[no-untyped-def]
        override = self._intercept(sql)
        if override is not None:
            return override(self._real)
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name: str):  # noqa: ANN001, ANN204
        return getattr(self._real, name)


class _FakeConnection:
    def __init__(self, real_connection, intercept) -> None:  # type: ignore[no-untyped-def]
        self._real = real_connection
        self._intercept = intercept

    def cursor(self):  # type: ignore[no-untyped-def]
        return _FakeCursor(self._real.cursor(), self._intercept)

    def __getattr__(self, name: str):  # noqa: ANN001, ANN204
        return getattr(self._real, name)


def _patch_sqlite_connect(monkeypatch: pytest.MonkeyPatch, intercept) -> None:  # type: ignore[no-untyped-def]
    """Make every new sqlite3 connection route PRAGMA calls through ``intercept``.

    SQLAlchemy's pysqlite dialect connects via ``sqlite3.dbapi2.connect``
    specifically (not the ``sqlite3.connect`` re-export -- a distinct module
    attribute even though both currently point at the same function), so that
    is what must be patched for the fake connection to be used.
    """
    real_connect = sqlite3_dbapi2.connect

    def fake_connect(*args, **kwargs):  # type: ignore[no-untyped-def]
        return _FakeConnection(real_connect(*args, **kwargs), intercept)

    monkeypatch.setattr(sqlite3_dbapi2, "connect", fake_connect)


def test_configure_sqlite_engine_logs_warning_when_wal_flip_reports_other_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A connection that cannot flip to WAL (e.g. a locked file) is logged, not fatal."""

    def intercept(sql):  # type: ignore[no-untyped-def]
        # Report the WAL flip as a no-op so the pragma-mismatch branch fires,
        # simulating a connection that could not take on the journal mode
        # (e.g. another process holds the file in a different mode).
        if isinstance(sql, str) and sql.strip().upper() == "PRAGMA JOURNAL_MODE=WAL":
            return lambda cursor: cursor.execute("PRAGMA journal_mode")
        return None

    _patch_sqlite_connect(monkeypatch, intercept)
    caplog.set_level("WARNING", logger="sciquery.db")

    engine = db_module._make_engine(f"sqlite:///{tmp_path / 'deferred.db'}")
    with engine.connect():
        pass

    assert any(record.message == "sqlite_wal_flip_deferred" for record in caplog.records)


def test_configure_sqlite_engine_survives_locked_database_on_pragma_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def intercept(sql):  # type: ignore[no-untyped-def]
        if isinstance(sql, str) and sql.strip().upper() == "PRAGMA JOURNAL_MODE=WAL":

            def _raise(_cursor: sqlite3.Cursor) -> None:
                raise sqlite3.OperationalError("database is locked")

            return _raise
        return None

    _patch_sqlite_connect(monkeypatch, intercept)
    caplog.set_level("WARNING", logger="sciquery.db")

    engine = db_module._make_engine(f"sqlite:///{tmp_path / 'locked.db'}")
    with engine.connect():
        pass

    assert any(record.message == "sqlite_pragma_failed" for record in caplog.records)
