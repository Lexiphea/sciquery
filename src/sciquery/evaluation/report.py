"""Evaluation run persistence and report export."""

from __future__ import annotations

import csv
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


def save_run(
    session: Session,
    result: EvalResult | Mapping[str, Any],
    benchmark_name: str | None = None,
    retrieval_mode: str | None = None,
    embedding_model: str | None = None,
    index_version: str | None = None,
) -> EvaluationRun:
    run = EvaluationRun(
        benchmark_name=benchmark_name or _get(result, "benchmark_name", "unknown"),
        retrieval_mode=retrieval_mode or _get(result, "retrieval_mode"),
        embedding_model=embedding_model,
        index_version=index_version,
        metrics=dict(_get(result, "metrics", {}) or {}),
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
