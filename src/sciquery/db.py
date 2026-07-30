from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from sciquery.config import Settings, get_settings
from sciquery.identifiers import normalize_arxiv, normalize_doi
from sciquery.logging import get_logger
from sciquery.models import Base
from sciquery.storage import LocalBlobStore

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None

_logger = get_logger("sciquery.db")

_SQLITE_ADDITIVE_COLUMNS = (
    ("papers", "keywords", "JSON"),
    ("papers", "doi_key", "VARCHAR"),
    ("papers", "arxiv_id_key", "VARCHAR"),
    # Ingestion lineage (FR-013/FR-014): additive so pre-existing DBs gain the
    # columns without a destructive migration. The source_records/parser_runs
    # tables are created wholesale by create_all.
    ("papers", "license", "VARCHAR"),
    ("papers", "source_updated_at", "DATETIME"),
    ("papers", "arxiv_version", "VARCHAR"),
    ("papers", "version_history", "JSON"),
    # Reading state: the default backfills pre-existing rows as unread.
    ("papers", "reading_status", "VARCHAR DEFAULT 'unread'"),
    ("papers", "last_page", "INTEGER"),
    # Multi-paper comparison chat (F16): pre-existing conversations stay
    # single-paper or corpus-wide, which a NULL paper_ids already says.
    ("conversations", "paper_ids", "JSON"),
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
    ("evidence_packages", "search_run_id", "VARCHAR"),
    ("evidence_packages", "intent", "VARCHAR"),
    ("evidence_packages", "sources", "JSON"),
    ("evidence_packages", "budget", "JSON"),
    ("evidence_packages", "retrieval_configuration_hash", "VARCHAR"),
    ("evidence_packages", "manifest_sha256", "VARCHAR"),
    ("evidence_packages", "source_count", "INTEGER DEFAULT 0"),
)


def _configure_sqlite_engine(engine: Engine, journal_mode: str = "wal") -> Engine:
    """Configure journaling and sane per-connection PRAGMAs for file-backed SQLite.

    WAL greatly improves read/write concurrency (the API and the download worker
    share one DB file). ``journal_mode=WAL`` persists in the file, so it only has
    to take on some connection; other journal modes are applied per connection.
    ``busy_timeout`` and ``synchronous=NORMAL`` are per-connection and reapplied
    on every connect. In-memory databases are left untouched: WAL is meaningless
    there and StaticPool test engines must behave exactly as before.

    The WAL flip can fail with "database is locked" while another process holds
    the file in a different journal mode (e.g. the live server). We log and carry
    on rather than crash; a later connection/startup completes the flip.
    """
    if engine.dialect.name != "sqlite" or engine.url.database in (None, "", ":memory:"):
        return engine

    journal_mode = journal_mode.strip().lower()
    valid_journal_modes = {"wal", "delete", "truncate", "persist", "memory", "off"}
    if journal_mode not in valid_journal_modes:
        raise ValueError(f"Unsupported SQLite journal mode: {journal_mode}")

    # Mutable flag so a busy WAL flip is retried on a later connection instead of
    # being marked done after a failed attempt.
    state = {"wal_enabled": False}

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA synchronous=NORMAL")
            if journal_mode == "wal":
                if not state["wal_enabled"]:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    row = cursor.fetchone()
                    mode = (row[0] if row else "").lower()
                    if mode == "wal":
                        state["wal_enabled"] = True
                    else:
                        _logger.warning(
                            "sqlite_wal_flip_deferred",
                            extra={"journal_mode": mode, "db": str(engine.url.database)},
                        )
            else:
                cursor.execute(f"PRAGMA journal_mode={journal_mode}")
        except (OperationalError, sqlite3.OperationalError) as exc:
            _logger.warning(
                "sqlite_pragma_failed",
                extra={"error": str(exc), "db": str(engine.url.database)},
            )
        finally:
            cursor.close()

    return engine


def _make_engine(db_url: str, sqlite_journal_mode: str = "wal") -> Engine:
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    engine = create_engine(db_url, future=True, connect_args=connect_args)
    return _configure_sqlite_engine(engine, sqlite_journal_mode)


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
        return _make_engine(settings.db_url, settings.sqlite_journal_mode)
    if _engine is None:
        settings = settings or get_settings()
        _ensure_sqlite_dir(settings.db_url)
        _engine = _make_engine(settings.db_url, settings.sqlite_journal_mode)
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
                row[1] for row in conn.execute(text(f"PRAGMA table_info({table_name})")).all()
            }
            if columns and column_name not in columns:
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {ddl_type}"))


def _migrate_identifier_keys(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return

    with engine.begin() as conn:
        columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
        if not {"doi_key", "arxiv_id_key"}.issubset(columns):
            return
        indexes = {row[1] for row in conn.execute(text("PRAGMA index_list(papers)")).all()}
        if "ix_papers_doi_key" in indexes:
            return
        rows = conn.execute(
            text(
                "SELECT paper_id, doi, doi_key, arxiv_id, arxiv_id_key "
                "FROM papers ORDER BY paper_id"
            )
        ).mappings()
        updates: list[dict[str, str | None]] = []
        seen_dois: dict[str, str] = {}
        seen_arxiv: dict[str, str] = {}
        for row in rows:
            paper_id = str(row["paper_id"])
            doi_key = str(row["doi_key"]) if row["doi_key"] else None
            arxiv_key = str(row["arxiv_id_key"]) if row["arxiv_id_key"] else None
            if doi_key is None and row["doi"]:
                doi_key = normalize_doi(str(row["doi"]))
            if arxiv_key is None and row["arxiv_id"]:
                arxiv_key = normalize_arxiv(str(row["arxiv_id"]))
            doi_key = _claim_identifier_key(seen_dois, doi_key, paper_id, "DOI")
            arxiv_key = _claim_identifier_key(seen_arxiv, arxiv_key, paper_id, "arXiv")
            updates.append({"paper_id": paper_id, "doi_key": doi_key, "arxiv_id_key": arxiv_key})

        if updates:
            conn.execute(
                text(
                    "UPDATE papers SET doi_key = :doi_key, arxiv_id_key = :arxiv_id_key "
                    "WHERE paper_id = :paper_id"
                ),
                updates,
            )
        conn.execute(text("DROP INDEX IF EXISTS ix_papers_doi"))
        conn.execute(text("DROP INDEX IF EXISTS ix_papers_arxiv_id"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_papers_doi ON papers (doi)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_papers_arxiv_id ON papers (arxiv_id)"))
        conn.execute(
            text("CREATE UNIQUE INDEX IF NOT EXISTS ix_papers_doi_key ON papers (doi_key)")
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_papers_arxiv_id_key ON papers (arxiv_id_key)"
            )
        )


def _claim_identifier_key(
    seen: dict[str, str],
    key: str | None,
    paper_id: str,
    label: str,
) -> str | None:
    if key is None:
        return None
    owner = seen.setdefault(key, paper_id)
    if owner != paper_id:
        _logger.warning(
            "identifier_key_migration_collision",
            extra={
                "identifier_type": label,
                "identifier_key": key,
                "owner_paper_id": owner,
                "conflicting_paper_id": paper_id,
            },
        )
        return None
    return key


def _migrate_pdf_paths(engine: Engine, data_dir: Path) -> None:
    if engine.dialect.name != "sqlite":
        return

    blob_store = LocalBlobStore(data_dir / "blobs")
    rows = _legacy_pdf_rows(engine)
    if rows is None:
        return

    updates: list[dict[str, str]] = []
    source_paths: set[Path] = set()
    for row in rows:
        stored_hash = row["pdf_hash"]
        source = _resolve_legacy_pdf_path(str(row["pdf_path"]), data_dir)
        if isinstance(stored_hash, str) and _blob_exists(blob_store, stored_hash):
            destination = blob_store.path_for(stored_hash)
            if source is not None and source.resolve() != destination.resolve():
                source_paths.add(source)
            continue
        if source is None:
            _logger.warning(
                "pdf_blob_migration_missing_file",
                extra={"paper_id": row["paper_id"], "pdf_path": row["pdf_path"]},
            )
            continue

        try:
            pdf_hash = blob_store.put(source.read_bytes())
        except OSError as exc:
            _logger.warning(
                "pdf_blob_migration_copy_failed",
                extra={"paper_id": row["paper_id"], "pdf_path": row["pdf_path"], "error": str(exc)},
            )
            continue
        if stored_hash and stored_hash != pdf_hash:
            _logger.warning(
                "pdf_blob_migration_hash_corrected",
                extra={
                    "paper_id": row["paper_id"],
                    "stored_hash": stored_hash,
                    "actual_hash": pdf_hash,
                },
            )
        updates.append({"pdf_hash": pdf_hash, "paper_id": str(row["paper_id"])})
        if source.resolve() != blob_store.path_for(pdf_hash).resolve():
            source_paths.add(source)

    if updates:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE papers SET pdf_hash = :pdf_hash WHERE paper_id = :paper_id"),
                updates,
            )

    remaining = _legacy_pdf_rows(engine)
    if remaining is None:
        for source in source_paths:
            source.unlink(missing_ok=True)
        return
    unresolved = [
        row
        for row in remaining
        if not isinstance(row["pdf_hash"], str) or not _blob_exists(blob_store, row["pdf_hash"])
    ]
    if unresolved:
        _logger.warning(
            "pdf_blob_migration_incomplete",
            extra={"unresolved_count": len(unresolved)},
        )
        return

    for source in source_paths:
        source.unlink(missing_ok=True)
    _drop_legacy_pdf_path_column(engine)


def _legacy_pdf_rows(engine: Engine) -> list[dict[str, object]] | None:
    try:
        with engine.connect() as conn:
            columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
            if "pdf_path" not in columns:
                return None
            rows = conn.execute(
                text("SELECT paper_id, pdf_path, pdf_hash FROM papers WHERE pdf_path IS NOT NULL")
            ).mappings()
            return [dict(row) for row in rows]
    except OperationalError:
        with engine.connect() as conn:
            current_columns = {
                row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()
            }
        if "pdf_path" not in current_columns:
            return None
        raise


def _drop_legacy_pdf_path_column(engine: Engine) -> None:
    try:
        with engine.begin() as conn:
            columns = {row[1] for row in conn.execute(text("PRAGMA table_info(papers)")).all()}
            if "pdf_path" in columns:
                conn.execute(text("ALTER TABLE papers DROP COLUMN pdf_path"))
    except OperationalError:
        if _legacy_pdf_rows(engine) is None:
            return
        raise


def _blob_exists(blob_store: LocalBlobStore, blob_hash: str) -> bool:
    try:
        return blob_store.exists(blob_hash)
    except ValueError:
        return False


def _resolve_legacy_pdf_path(raw_path: str, data_dir: Path) -> Path | None:
    path = Path(raw_path)
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [Path.cwd() / path, data_dir / path]
        if path.parts and path.parts[0] == data_dir.name:
            candidates.append(data_dir.joinpath(*path.parts[1:]))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def init_db(settings: Settings | None = None) -> Engine:
    settings = settings or get_settings()
    engine = get_engine(settings)
    _migrate_pdf_paths(engine, Path(settings.data_dir))
    Base.metadata.create_all(engine)
    _add_missing_sqlite_columns(engine)
    _migrate_identifier_keys(engine)
    return engine
