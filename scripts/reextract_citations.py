"""One-time operator script: re-extract Citation rows using the repaired
reference-extraction pipeline.

Citation rows written before the fix (appendix-heading detection in
``sciquery.parsing.pymupdf_parser``, sequential-marker splitting + the
plausibility gate in ``sciquery.parsing.references``, and the storage
confidence gate in ``sciquery.api.routes.ingest._store_citations``) can hold
appendix proof text mis-parsed as bibliography entries (e.g. paper
b5d91307-4893-4a17-8c2d-00c7bc74ce54), or sit unresolved with no
``normalized_title``. This script re-parses each paper's source PDF with the
current pipeline and, through the same resolution + confidence-gating path
production ingestion uses (``_build_resolver_corpus`` / ``_store_citations``,
reused directly here, not reimplemented), replaces its Citation rows with the
freshly extracted set.

It does not touch Chunks, the vector/keyword indexes, or the knowledge graph;
rebuild the graph separately (see the summary printed at the end) once
resolved edges have changed.

Usage::

    uv run python scripts/reextract_citations.py [--db-url URL]
        [--paper-id ID ...] [--limit N] [--apply]
        [--use-external-resolution]

By default (no ``--apply``) this is a dry run: each paper's replacement is
computed inside its own transaction, which is always rolled back, and a
summary is printed (old/new citation counts, resolved count, a sample of
newly extracted titles) without writing anything. Pass ``--apply`` to commit
each paper's replacement in its own short transaction. Papers with no PDF
blob on disk (or that fail to parse) are skipped and reported; their existing
rows are never touched. Idempotent: re-running against an already-reextracted
paper reparses the same PDF and produces an equivalent citation set.

External metadata enrichment (CrossRef/OpenAlex lookups per reference, as
production ingestion performs when ``SCIQUERY_ENABLE_REFERENCE_RESOLUTION``
is set) is off by default here to keep this data-repair script fast,
deterministic, and independent of third-party services -- the appendix-text
bug and the confidence gate are fixed entirely in local extraction/storage
code and don't need it. Pass ``--use-external-resolution`` to enable it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field

from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import sessionmaker

from sciquery.api.routes.ingest import _store_citations
from sciquery.config import Settings, get_settings
from sciquery.db import init_db
from sciquery.models import Citation, Paper
from sciquery.parsing.base import ParsedPaper
from sciquery.parsing.pipeline import parse_and_extract
from sciquery.parsing.resolve import ReferenceResolver
from sciquery.storage import LocalBlobStore

SAMPLE_TITLE_COUNT = 5


def build_settings(db_url: str | None) -> Settings:
    """Resolve operating settings: an explicit ``--db-url`` override, or defaults."""
    if db_url:
        return Settings(db_url=db_url)
    return get_settings()


@dataclass
class PaperResult:
    paper_id: str
    title: str | None
    old_count: int = 0
    new_count: int = 0
    resolved_count: int = 0
    sample_titles: list[str] = field(default_factory=list)
    skipped_reason: str | None = None


def _papers_to_process(session, paper_ids: list[str] | None, limit: int | None) -> list[Paper]:
    query = select(Paper).order_by(Paper.paper_id)
    if paper_ids:
        query = query.where(Paper.paper_id.in_(paper_ids))
    papers = list(session.scalars(query).all())
    if limit is not None:
        papers = papers[:limit]
    return papers


def _replace_citations(
    session, paper_id: str, parsed: ParsedPaper
) -> tuple[int, int, int, list[str]]:
    """Delete a paper's Citation rows and re-store the freshly parsed set.

    Reuses ``_store_citations`` -- the same resolution + confidence-gating
    path production ingestion uses -- rather than reimplementing it. The
    caller controls commit vs. rollback.
    """
    old_count = (
        session.scalar(
            select(func.count()).select_from(Citation).where(Citation.citing_paper_id == paper_id)
        )
        or 0
    )
    session.execute(delete(Citation).where(Citation.citing_paper_id == paper_id))
    _store_citations(session, paper_id, parsed)
    session.flush()
    new_rows = session.scalars(
        select(Citation).where(Citation.citing_paper_id == paper_id).order_by(Citation.citation_id)
    ).all()
    resolved_count = sum(1 for row in new_rows if row.cited_paper_id is not None)
    sample_titles = [
        (row.normalized_title or (row.raw_reference or "")[:80]).strip()
        for row in new_rows[:SAMPLE_TITLE_COUNT]
    ]
    return old_count, len(new_rows), resolved_count, sample_titles


def reextract_citations(
    engine: Engine,
    *,
    blob_store: LocalBlobStore,
    paper_ids: list[str] | None = None,
    limit: int | None = None,
    apply: bool = False,
    use_external_resolution: bool = False,
) -> dict[str, object]:
    """Re-extract + re-store Citation rows for every paper with an available PDF.

    Returns a summary dict with per-paper ``results`` and ``skipped`` entries.
    Never touches rows for a paper whose PDF is unavailable or fails to parse.
    """
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    results: list[PaperResult] = []
    skipped: list[PaperResult] = []

    with session_factory() as session:
        papers = _papers_to_process(session, paper_ids, limit)
        paper_infos = [(paper.paper_id, paper.title, paper.pdf_hash) for paper in papers]

    for paper_id, title, pdf_hash in paper_infos:
        if not pdf_hash or not blob_store.exists(pdf_hash):
            skipped.append(
                PaperResult(paper_id=paper_id, title=title, skipped_reason="no PDF available")
            )
            continue

        pdf_path = blob_store.path_for(pdf_hash)
        resolver = ReferenceResolver() if use_external_resolution else None
        try:
            parsed = parse_and_extract(pdf_path, resolver=resolver)
        except Exception as exc:  # noqa: BLE001 - a bad PDF must not abort the run
            skipped.append(
                PaperResult(paper_id=paper_id, title=title, skipped_reason=f"parse failed: {exc}")
            )
            continue

        with session_factory() as session:
            old_count, new_count, resolved_count, sample_titles = _replace_citations(
                session, paper_id, parsed
            )
            if apply:
                session.commit()
            else:
                session.rollback()

        results.append(
            PaperResult(
                paper_id=paper_id,
                title=title,
                old_count=old_count,
                new_count=new_count,
                resolved_count=resolved_count,
                sample_titles=sample_titles,
            )
        )

    return {"results": results, "skipped": skipped}


def _print_summary(summary: dict[str, object], *, apply: bool) -> None:
    results: list[PaperResult] = summary["results"]  # type: ignore[assignment]
    skipped: list[PaperResult] = summary["skipped"]  # type: ignore[assignment]
    label = "APPLY" if apply else "DRY RUN"

    for result in results:
        print(f"[{label}] {result.paper_id}  {result.title or '(untitled)'!r}")
        print(
            f"    old={result.old_count}  new={result.new_count}  resolved={result.resolved_count}"
        )
        for sample in result.sample_titles:
            print(f"    - {sample}")

    total_old = sum(result.old_count for result in results)
    total_new = sum(result.new_count for result in results)
    total_resolved = sum(result.resolved_count for result in results)
    print(f"\n[{label}] processed {len(results)} paper(s), skipped {len(skipped)}")
    print(f"  citation rows: {total_old} -> {total_new}  (resolved: {total_resolved})")

    if skipped:
        print("\nSkipped papers (rows left untouched):")
        for result in skipped:
            print(f"  {result.paper_id}  {result.title or '(untitled)'!r}: {result.skipped_reason}")

    if apply:
        print(
            "\nCitation rows replaced. This does NOT rebuild the knowledge graph -- "
            "run POST /graph/rebuild (or the equivalent rebuild path) to pick up "
            "the changed edges."
        )
    else:
        print("\nDry run: no rows were written.")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-extract and re-store Citation rows using the repaired parsing pipeline."
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Override the configured database URL (defaults to Settings.db_url).",
    )
    parser.add_argument(
        "--paper-id",
        action="append",
        default=None,
        help="Restrict to specific paper id(s). May be passed multiple times.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many papers (after --paper-id filtering).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the replacement citation rows. Without this flag, nothing is written.",
    )
    parser.add_argument(
        "--use-external-resolution",
        action="store_true",
        help="Enable CrossRef/OpenAlex metadata enrichment per reference (slower, network-bound).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = build_settings(args.db_url)
    try:
        engine = init_db(settings)
    except Exception as exc:  # noqa: BLE001 - surfaced as a nonzero exit
        print(f"Failed to connect to database at {settings.db_url!r}: {exc}", file=sys.stderr)
        return 1

    blob_store = LocalBlobStore(f"{settings.data_dir}/blobs")

    try:
        summary = reextract_citations(
            engine,
            blob_store=blob_store,
            paper_ids=args.paper_id,
            limit=args.limit,
            apply=args.apply,
            use_external_resolution=args.use_external_resolution,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as a nonzero exit
        print(f"Citation re-extraction failed: {exc}", file=sys.stderr)
        return 1

    _print_summary(summary, apply=args.apply)
    return 0


if __name__ == "__main__":
    sys.exit(main())
