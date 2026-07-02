from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from sciquery.evaluation.base import EvalResult
from sciquery.models import EvaluationRun


def _get(result: EvalResult | Mapping[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(key, default)
    return getattr(result, key, default)


def git_provenance(repo_dir: str | Path | None = None) -> tuple[str, bool]:
    """Return ``(commit_sha, dirty)`` from git, falling back to ``("unknown", False)``."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout.strip()
        return (commit or "unknown"), bool(status)
    except (subprocess.SubprocessError, OSError):
        return "unknown", False


def hardware_descriptor() -> dict[str, Any]:
    """Simple, reproducible-manifest hardware/software descriptor."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable SHA-256 over a JSON-serializable configuration mapping."""
    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_run(
    session: Session,
    result: EvalResult | Mapping[str, Any],
    benchmark_name: str | None = None,
    retrieval_mode: str | None = None,
    embedding_model: str | None = None,
    index_version: str | None = None,
    *,
    dataset_hash: str | None = None,
    config_hash: str | None = None,
    random_seed: int | None = None,
    corpus_snapshot_id: str | None = None,
    code_commit: str | None = None,
    code_dirty: bool | None = None,
    hardware: dict[str, Any] | None = None,
    collect_provenance: bool = True,
) -> EvaluationRun:
    if collect_provenance:
        if code_commit is None:
            code_commit, git_dirty = git_provenance()
            if code_dirty is None:
                code_dirty = git_dirty
        if hardware is None:
            hardware = hardware_descriptor()
    run = EvaluationRun(
        benchmark_name=benchmark_name or _get(result, "benchmark_name", "unknown"),
        retrieval_mode=retrieval_mode or _get(result, "retrieval_mode"),
        embedding_model=embedding_model,
        index_version=index_version,
        metrics=dict(_get(result, "metrics", {}) or {}),
        code_commit=code_commit,
        code_dirty=code_dirty,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        random_seed=random_seed,
        hardware=hardware,
        corpus_snapshot_id=corpus_snapshot_id,
    )
    session.add(run)
    session.flush()
    return run


def _iter_rows(results: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, result in results.items():
        if isinstance(result, EvalResult):
            metrics = result.metrics
            benchmark = result.benchmark_name
            mode = result.retrieval_mode
        elif isinstance(result, Mapping) and "metrics" in result:
            metrics = result.get("metrics", {})
            benchmark = result.get("benchmark_name", name)
            mode = result.get("retrieval_mode", "")
        else:
            metrics = result if isinstance(result, Mapping) else {}
            benchmark = name
            mode = ""
        row = {"name": name, "benchmark": benchmark, "retrieval_mode": mode}
        row.update(metrics)
        rows.append(row)
    return rows


def render_report(results: dict) -> str:
    rows = _iter_rows(results)
    metric_names = sorted({key for row in rows for key in row if key not in {"name", "benchmark"}})
    headers = ["name", "benchmark", *metric_names]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [_format_cell(row.get(header, "")) for header in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def export_csv(results: dict, path: Path | str) -> None:
    rows = _iter_rows(results)
    fieldnames = ["name", "benchmark", "retrieval_mode"]
    for key in sorted({key for row in rows for key in row} - set(fieldnames)):
        fieldnames.append(key)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


_HTML_STYLE = (
    "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:2rem;color:#1a1a1a}"
    "h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}"
    "table{border-collapse:collapse;width:100%;overflow-x:auto;display:block}"
    "th,td{border:1px solid #ccc;padding:6px 10px;text-align:left;font-size:0.9rem}"
    "th{background:#f4f4f4}tr:nth-child(even){background:#fafafa}"
    "dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;font-size:0.9rem}"
    "dt{font-weight:600}code{font-family:ui-monospace,monospace}"
)


def render_html(results: dict, *, provenance: Mapping[str, Any] | None = None) -> str:
    """Self-contained single-file HTML rendering of the metrics table."""
    rows = _iter_rows(results)
    metric_names = sorted({key for row in rows for key in row if key not in {"name", "benchmark"}})
    headers = ["name", "benchmark", *metric_names]

    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = "".join(
            f"<td>{html.escape(_format_cell(row.get(header, '')))}</td>" for header in headers
        )
        body_rows.append(f"<tr>{cells}</tr>")
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"

    sections = [
        "<h1>Evaluation Report</h1>",
        "<h2>Metrics</h2>",
        table,
    ]
    if provenance:
        items = "".join(
            f"<dt>{html.escape(str(key))}</dt><dd><code>{html.escape(str(value))}</code></dd>"
            for key, value in provenance.items()
        )
        sections.append("<h2>Provenance</h2>")
        sections.append(f"<dl>{items}</dl>")

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Evaluation Report</title>"
        f"<style>{_HTML_STYLE}</style></head><body>"
        f"{''.join(sections)}"
        "</body></html>"
    )


def export_html(
    results: dict, path: Path | str, *, provenance: Mapping[str, Any] | None = None
) -> None:
    Path(path).write_text(render_html(results, provenance=provenance), encoding="utf-8")
