"""Synchronously expand the local corpus by following arXiv references.

This is the operator counterpart to ``POST /ingest/expand``. It runs without
an API server or background-task queue and performs the complete maintenance
cycle: discover candidates, download and ingest a bounded selection, re-resolve
dangling citations, rebuild all indexes and the graph, and print before/after
quality statistics.

Examples::

    uv run python scripts/expand_corpus.py --dry-run --max-papers 25
    uv run python scripts/expand_corpus.py --max-papers 25 --report reports/expansion.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from sciquery.api.container import AppState
from sciquery.config import Settings, get_settings
from sciquery.db import init_db
from sciquery.ingestion.expand import (
    ExpansionAdapter,
    corpus_graph_stats,
    discover_expansion_candidates,
    estimate_expansion,
    reresolve_unresolved_citations,
)
from sciquery.ingestion.pipeline import process_paper_callback, rebuild_ingestion_indexes


def build_settings(
    db_url: str | None,
    data_dir: str | None,
    index_dir: str | None,
) -> Settings:
    """Apply explicit storage overrides while retaining configured model settings."""
    configured = get_settings()
    overrides: dict[str, str] = {}
    if db_url:
        overrides["db_url"] = db_url
    if data_dir:
        overrides["data_dir"] = data_dir
    if index_dir:
        overrides["index_dir"] = index_dir
    return configured.model_copy(update=overrides)


def run_expansion(
    settings: Settings,
    *,
    max_papers: int,
    min_citation_count: int,
    dry_run: bool,
) -> dict[str, object]:
    """Run one bounded expansion and return a machine-readable report."""
    if max_papers < 1:
        raise ValueError("max_papers must be at least 1")
    if min_citation_count < 1:
        raise ValueError("min_citation_count must be at least 1")

    engine = init_db(settings)
    state = AppState(settings=settings, engine=engine)
    with state.session_factory() as session:
        before = corpus_graph_stats(session)
        estimate = estimate_expansion(
            session,
            max_papers=max_papers,
            min_citation_count=min_citation_count,
        )

    selected = [
        candidate.arxiv_id
        for candidate in discover_expansion_candidates_from_state(
            state, min_citation_count=min_citation_count
        )
        if candidate.arxiv_id is not None
    ][:max_papers]
    report: dict[str, object] = {
        "started_at": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "max_papers": max_papers,
        "min_citation_count": min_citation_count,
        "selected_arxiv_ids": selected,
        "candidate_summary": {
            key: estimate[key]
            for key in (
                "candidate_count",
                "arxiv_candidate_count",
                "doi_only_candidate_count",
                "estimated_ingest",
            )
        },
        "before": before,
    }
    if dry_run or not selected:
        report["after"] = before
        report["newly_resolved_citations"] = 0
        report["completed_at"] = datetime.now(UTC).isoformat()
        return report

    adapter = ExpansionAdapter(selected, state.adapter_for("arxiv"))
    job = state.job_runner.run_job(
        adapter,
        "",
        len(selected),
        state.session_factory,
        Path(settings.data_dir),
        process_paper=process_paper_callback(state, resolve_references=False),
    )
    report["job"] = {
        "job_id": job.job_id,
        "status": job.status,
        "papers_discovered": job.papers_discovered,
        "papers_downloaded": job.papers_downloaded,
        "papers_processed": job.papers_processed,
        "papers_failed": job.papers_failed,
        "failure_code": job.failure_code,
        "errors": job.error_log or [],
    }
    if job.status != "completed":
        report["completed_at"] = datetime.now(UTC).isoformat()
        report["after"] = before
        return report

    resolved = reresolve_unresolved_citations(state.session_factory)
    rebuild_ingestion_indexes(state)
    with state.session_factory() as session:
        report["after"] = corpus_graph_stats(session)
    report["newly_resolved_citations"] = resolved
    report["completed_at"] = datetime.now(UTC).isoformat()
    return report


def discover_expansion_candidates_from_state(
    state: AppState,
    *,
    min_citation_count: int,
):
    """Read candidates in a short-lived session (keeps ``run_expansion`` testable)."""
    with state.session_factory() as session:
        return discover_expansion_candidates(session, min_citation_count=min_citation_count)


def _write_report(report: dict[str, object], path: Path | None) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{rendered}\n", encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Follow unresolved arXiv citations, ingest a bounded connected "
            "expansion, re-resolve citations, and rebuild indexes/graph."
        )
    )
    parser.add_argument("--db-url", help="Override SCIQUERY_DB_URL.")
    parser.add_argument("--data-dir", help="Override SCIQUERY_DATA_DIR.")
    parser.add_argument("--index-dir", help="Override SCIQUERY_INDEX_DIR.")
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Maximum cited arXiv papers to ingest (default: configured value).",
    )
    parser.add_argument(
        "--min-citation-count",
        type=int,
        default=None,
        help="Minimum distinct citing papers per candidate (default: configured value).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and rank candidates without downloading or writing.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Also write the complete JSON report to this path.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = build_settings(args.db_url, args.data_dir, args.index_dir)
    max_papers = args.max_papers or settings.expansion_max_papers
    min_citation_count = args.min_citation_count or settings.expansion_min_citation_count
    try:
        report = run_expansion(
            settings,
            max_papers=max_papers,
            min_citation_count=min_citation_count,
            dry_run=args.dry_run,
        )
        _write_report(report, args.report)
    except Exception as exc:  # noqa: BLE001 - operator command returns nonzero
        print(f"Corpus expansion failed: {exc}", file=sys.stderr)
        return 1

    job = report.get("job")
    if isinstance(job, dict) and job.get("status") != "completed":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
