"""One-time operator script: re-resolve existing Citation rows in place.

The citation resolver (DOI/arXiv extraction and the DOI -> arXiv -> title+author
cascade) in ``sciquery.api.routes.ingest`` was repaired after the live corpus
was ingested, so every existing ``Citation`` row is unresolved. This script
re-runs resolution against the stored ``raw_reference`` text without
re-parsing any PDFs, and writes the resolved ``cited_paper_id``,
``resolution_confidence``, and ``resolution_method`` back onto each row.

It does not rebuild the knowledge graph; run that separately (see the summary
printed at the end).

Usage::

    uv run python scripts/reprocess_citations.py [--db-url URL] [--all]
        [--dry-run] [--batch-size N]

By default only citations with ``cited_paper_id IS NULL`` are examined; pass
``--all`` to re-resolve every citation (safe and idempotent either way).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterable

from sqlalchemy import Engine, select
from sqlalchemy.orm import sessionmaker

from sciquery.api.routes.ingest import _build_resolver_corpus, _ResolverCorpus
from sciquery.config import Settings, get_settings
from sciquery.db import init_db
from sciquery.models import Citation
from sciquery.parsing.base import RawReference
from sciquery.parsing.references import extract_arxiv_id, extract_doi

DEFAULT_BATCH_SIZE = 200


def build_settings(db_url: str | None) -> Settings:
    """Resolve operating settings: an explicit ``--db-url`` override, or defaults."""
    if db_url:
        return Settings(db_url=db_url)
    return get_settings()


def _reference_from_citation(citation: Citation) -> RawReference:
    """Reconstruct a ``RawReference`` from stored fields, re-extracting arXiv
    ID/DOI from ``raw_reference`` since the original extraction predates the fix.
    """
    raw_text = citation.raw_reference or ""
    doi = extract_doi(raw_text) or citation.doi
    arxiv_id = extract_arxiv_id(raw_text)
    return RawReference(
        raw_text=raw_text,
        title=citation.normalized_title,
        authors=citation.normalized_authors or [],
        venue=citation.venue,
        year=citation.year,
        doi=doi,
        arxiv_id=arxiv_id,
        marker=citation.citation_marker,
        extraction_confidence=citation.extraction_confidence,
    )


def _citation_query(*, resolve_all: bool):
    query = select(Citation)
    if not resolve_all:
        query = query.where(Citation.cited_paper_id.is_(None))
    return query.order_by(Citation.citing_paper_id, Citation.citation_id)


def reprocess_citations(
    engine: Engine,
    *,
    resolve_all: bool = False,
    dry_run: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Re-resolve citations against the repaired resolver. Returns a summary dict.

    Never deletes rows. In dry-run mode no writes are committed.
    """
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    resolved_by_method: Counter[str] = Counter()
    examined = 0
    unresolved = 0

    with session_factory() as session:
        citations = session.scalars(_citation_query(resolve_all=resolve_all)).all()
        # A resolver corpus is normalized per citing paper (mirrors production
        # ingestion); cache it since many citations share a citing paper.
        corpus_cache: dict[str, _ResolverCorpus] = {}
        pending = 0
        for citation in citations:
            examined += 1
            corpus = corpus_cache.get(citation.citing_paper_id)
            if corpus is None:
                corpus = _build_resolver_corpus(session, citation.citing_paper_id)
                corpus_cache[citation.citing_paper_id] = corpus
            reference = _reference_from_citation(citation)
            cited_paper_id, confidence, method = corpus.resolve(reference)
            if cited_paper_id is None:
                unresolved += 1
                continue
            resolved_by_method[method or "unknown"] += 1
            if dry_run:
                continue
            citation.cited_paper_id = cited_paper_id
            citation.resolution_confidence = confidence
            citation.resolution_method = method
            pending += 1
            if pending >= batch_size:
                session.commit()
                pending = 0
        if not dry_run and pending:
            session.commit()

    return {
        "examined": examined,
        "resolved_by_method": dict(resolved_by_method),
        "unresolved": unresolved,
    }


def _print_summary(result: dict[str, object], *, dry_run: bool) -> None:
    resolved_by_method: dict[str, int] = result["resolved_by_method"]  # type: ignore[assignment]
    total_resolved = sum(resolved_by_method.values())
    label = "DRY RUN" if dry_run else "DONE"
    print(f"[{label}] examined {result['examined']} citation(s)")
    for method in sorted(resolved_by_method):
        print(f"  resolved via {method}: {resolved_by_method[method]}")
    print(f"  resolved total: {total_resolved}")
    print(f"  left unresolved: {result['unresolved']}")
    if dry_run:
        print("\nDry run: no rows were written.")
        return
    print(
        "\nCitation rows updated in place. This does NOT rebuild the knowledge "
        "graph -- run POST /graph/rebuild (or the equivalent rebuild path) to "
        "pick up the newly resolved edges."
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-resolve existing Citation rows using the repaired resolver."
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Override the configured database URL (defaults to Settings.db_url).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Re-resolve every citation, not just those with cited_paper_id IS NULL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the summary without writing any changes.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Commit after this many resolved rows (default: 200).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = build_settings(args.db_url)
    try:
        engine = init_db(settings)
    except Exception as exc:  # noqa: BLE001 - surfaced as a nonzero exit
        print(f"Failed to connect to database at {settings.db_url!r}: {exc}", file=sys.stderr)
        return 1

    try:
        result = reprocess_citations(
            engine,
            resolve_all=args.all,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as a nonzero exit
        print(f"Citation reprocessing failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(result, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
