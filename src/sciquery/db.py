from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from sciquery.config import Settings, get_settings
from sciquery.models import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None

_SQLITE_ADDITIVE_COLUMNS = (
    ("papers", "keywords", "JSON"),
    # Ingestion lineage (FR-013/FR-014): additive so pre-existing DBs gain the
    # columns without a destructive migration. The source_records/parser_runs
    # tables are created wholesale by create_all.
    ("papers", "license", "VARCHAR"),
    ("papers", "source_updated_at", "DATETIME"),
    ("papers", "arxiv_version", "VARCHAR"),
    ("papers", "version_history", "JSON"),
    ("citations", "venue", "VARCHAR"),
    ("citations", "resolution_method", "VARCHAR"),
    ("evaluation_runs", "code_commit", "VARCHAR"),
    ("evaluation_runs", "code_dirty", "BOOLEAN"),
    ("evaluation_runs", "dataset_hash", "VARCHAR"),
    ("evaluation_runs", "config_hash", "VARCHAR"),
    ("evaluation_runs", "random_seed", "INTEGER"),
    ("evaluation_runs", "hardware", "JSON"),
    ("evaluation_runs", "corpus_snapshot_id", "VARCHAR"),
    ("ingestion_jobs", "heartbeat_at", "DATETIME"),
    ("ingestion_jobs", "stage", "VARCHAR"),
    ("ingestion_jobs", "attempt", "INTEGER DEFAULT 0"),
    ("ingestion_jobs", "failure_code", "VARCHAR"),
    ("ingestion_jobs", "retry_eligible", "BOOLEAN DEFAULT 0"),
    ("ingestion_jobs", "quarantined", "BOOLEAN DEFAULT 0"),
    ("ingestion_jobs", "cursor", "INTEGER"),
    # Evidence package (FR-032): additive so pre-existing DBs gain the columns
    # without a destructive migration. New DBs get the full table via create_all.
    ("evidence_packages", "intent", "VARCHAR"),
    ("evidence_packages", "sources", "JSON"),
    ("evidence_packages", "budget", "JSON"),
    ("evidence_packages", "retrieval_configuration_hash", "VARCHAR"),
    ("evidence_packages", "manifest_sha256", "VARCHAR"),
    ("evidence_packages", "source_count", "INTEGER DEFAULT 0"),
)


def _ensure_sqlite_dir(db_url: str) -> None:
    prefix = "sqlite:///"
    if db_url.startswith(prefix):
        path = db_url[len(prefix) :]
        if path and path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)


def get_engine(settings: Settings | None = None) -> Engine:
    global _engine, _SessionLocal
    if settings is not None and _engine is not None and str(_engine.url) != settings.db_url:
        _ensure_sqlite_dir(settings.db_url)
        connect_args = {"check_same_thread": False} if settings.db_url.startswith("sqlite") else {}
        return create_engine(settings.db_url, future=True, connect_args=connect_args)
    if _engine is None:
        settings = settings or get_settings()
        _ensure_sqlite_dir(settings.db_url)
        connect_args = {"check_same_thread": False} if settings.db_url.startswith("sqlite") else {}
        _engine = create_engine(settings.db_url, future=True, connect_args=connect_args)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_sessionmaker() -> sessionmaker[Session]:
    if _SessionLocal is None:
        get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_sessionmaker()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _add_missing_sqlite_columns(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return

    with engine.begin() as conn:
        for table_name, column_name, ddl_type in _SQLITE_ADDITIVE_COLUMNS:
            columns = {
                row[1]
                for row in conn.execute(text(f"PRAGMA table_info({table_name})")).all()
            }
            if columns and column_name not in columns:
                conn.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {ddl_type}")
                )


def init_db(settings: Settings | None = None) -> Engine:
    engine = get_engine(settings)
    Base.metadata.create_all(engine)
    _add_missing_sqlite_columns(engine)
    return engine
