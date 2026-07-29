"""Evaluate citation extraction against the human-verified citation gold set."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from sciquery.evaluation.citation_quality import (
    _norm,
    _norm_doi,
    bootstrap_ci,
    load_citation_gold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD_PATH = REPO_ROOT / "data/benchmarks/citation_gold/gold_set.json"
DEFAULT_DB_PATH = REPO_ROOT / "data/sciquery.db"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports"
FUZZY_TITLE_THRESHOLD = 0.90
BOOTSTRAP_SEED = 42
FIELD_NAMES = ("title", "year", "author", "venue_exact", "venue_relaxed", "doi")


@dataclass(frozen=True)
class ReferenceMatch:
    """A one-to-one prediction/gold pairing within one citing paper."""

    predicted_index: int
    gold_index: int
    title_similarity: float


def _resolve_repo_path(path: Path) -> Path:
    """Resolve command-line paths relative to the repository root."""
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _load_predictions(connection: sqlite3.Connection, paper_id: str) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT raw_reference, normalized_title, normalized_authors, year, doi, venue
        FROM citations
        WHERE citing_paper_id = ?
        ORDER BY citation_id
        """,
        (paper_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def _match_references(
    predicted: Sequence[dict[str, Any]], gold: Sequence[dict[str, Any]]
) -> list[ReferenceMatch]:
    """Match titles exactly first, then fuzzy-match leftovers greedily."""
    predicted_titles = [_norm(reference.get("normalized_title")) for reference in predicted]
    gold_titles = [_norm(reference.get("title")) for reference in gold]
    predicted_by_title: dict[str, deque[int]] = defaultdict(deque)
    for predicted_index, title in enumerate(predicted_titles):
        if title:
            predicted_by_title[title].append(predicted_index)

    matched_predicted: set[int] = set()
    matched_gold: set[int] = set()
    matches: list[ReferenceMatch] = []

    for gold_index, title in enumerate(gold_titles):
        candidates = predicted_by_title.get(title)
        if not title or not candidates:
            continue
        predicted_index = candidates.popleft()
        matched_predicted.add(predicted_index)
        matched_gold.add(gold_index)
        matches.append(ReferenceMatch(predicted_index, gold_index, 1.0))

    fuzzy_candidates: list[tuple[float, int, int]] = []
    for gold_index, gold_title in enumerate(gold_titles):
        if gold_index in matched_gold or not gold_title:
            continue
        for predicted_index, predicted_title in enumerate(predicted_titles):
            if predicted_index in matched_predicted or not predicted_title:
                continue
            ratio = SequenceMatcher(None, gold_title, predicted_title).ratio()
            if ratio >= FUZZY_TITLE_THRESHOLD:
                fuzzy_candidates.append((ratio, gold_index, predicted_index))

    for ratio, gold_index, predicted_index in sorted(
        fuzzy_candidates, key=lambda candidate: (-candidate[0], candidate[1], candidate[2])
    ):
        if gold_index in matched_gold or predicted_index in matched_predicted:
            continue
        matched_gold.add(gold_index)
        matched_predicted.add(predicted_index)
        matches.append(ReferenceMatch(predicted_index, gold_index, ratio))

    return matches


def _normalized_year(value: object) -> str:
    """Normalize equivalent integer and integer-like string year values."""
    text = _norm(value)
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _first_author(predicted: dict[str, Any]) -> str:
    value = predicted.get("normalized_authors")
    authors: object = value
    if isinstance(value, str):
        try:
            authors = json.loads(value)
        except json.JSONDecodeError:
            authors = []
    if isinstance(authors, list) and authors:
        return _norm(authors[0])
    return ""


def _author_matches(predicted: dict[str, Any], gold_author: object) -> bool:
    normalized_gold = _norm(gold_author)
    if not normalized_gold:
        return False
    predicted_first_author = _first_author(predicted)
    if predicted_first_author:
        return normalized_gold in predicted_first_author
    return normalized_gold in _norm(predicted.get("raw_reference"))


def _empty_field_counts() -> dict[str, dict[str, int]]:
    return {field: {"correct": 0, "total": 0} for field in FIELD_NAMES}


def _score_fields(
    predicted: Sequence[dict[str, Any]],
    gold: Sequence[dict[str, Any]],
    matches: Sequence[ReferenceMatch],
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    field_counts = _empty_field_counts()
    taxonomy = {"wrong_year": 0, "wrong_author": 0, "missing_doi": 0}

    for match in matches:
        predicted_reference = predicted[match.predicted_index]
        gold_reference = gold[match.gold_index]

        gold_title = _norm(gold_reference.get("title"))
        if gold_title:
            field_counts["title"]["total"] += 1
            field_counts["title"]["correct"] += int(
                _norm(predicted_reference.get("normalized_title")) == gold_title
            )

        gold_year = _normalized_year(gold_reference.get("year"))
        if gold_year:
            year_matches = _normalized_year(predicted_reference.get("year")) == gold_year
            field_counts["year"]["total"] += 1
            field_counts["year"]["correct"] += int(year_matches)
            taxonomy["wrong_year"] += int(not year_matches)

        gold_author = _norm(gold_reference.get("author"))
        if gold_author:
            author_matches = _author_matches(predicted_reference, gold_author)
            field_counts["author"]["total"] += 1
            field_counts["author"]["correct"] += int(author_matches)
            taxonomy["wrong_author"] += int(not author_matches)

        gold_venue = _norm(gold_reference.get("venue"))
        if gold_venue:
            predicted_venue = _norm(predicted_reference.get("venue"))
            exact_venue = predicted_venue == gold_venue
            relaxed_venue = bool(
                predicted_venue and (gold_venue in predicted_venue or predicted_venue in gold_venue)
            )
            field_counts["venue_exact"]["total"] += 1
            field_counts["venue_exact"]["correct"] += int(exact_venue)
            field_counts["venue_relaxed"]["total"] += 1
            field_counts["venue_relaxed"]["correct"] += int(relaxed_venue)

        gold_doi = _norm_doi(gold_reference.get("doi"))
        if gold_doi:
            predicted_doi = _norm_doi(predicted_reference.get("doi"))
            field_counts["doi"]["total"] += 1
            field_counts["doi"]["correct"] += int(predicted_doi == gold_doi)
            taxonomy["missing_doi"] += int(not predicted_doi)

    return field_counts, taxonomy


def _detection_metrics(num_matched: int, num_gold: int, num_predicted: int) -> dict[str, float]:
    precision = num_matched / num_predicted if num_predicted else 0.0
    recall = num_matched / num_gold if num_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _with_accuracies(
    field_counts: dict[str, dict[str, int]],
) -> dict[str, dict[str, int | float]]:
    return {
        field: {
            "correct": counts["correct"],
            "total": counts["total"],
            "accuracy": counts["correct"] / counts["total"] if counts["total"] else 0.0,
        }
        for field, counts in field_counts.items()
    }


def _add_field_counts(
    aggregate: dict[str, dict[str, int]], per_paper: dict[str, dict[str, int]]
) -> None:
    for field in FIELD_NAMES:
        aggregate[field]["correct"] += per_paper[field]["correct"]
        aggregate[field]["total"] += per_paper[field]["total"]


def evaluate(gold_papers: Sequence[dict[str, Any]], db_path: Path) -> dict[str, Any]:
    aggregate_fields = _empty_field_counts()
    aggregate_taxonomy = {
        "missed_reference": 0,
        "spurious_reference": 0,
        "wrong_year": 0,
        "wrong_author": 0,
        "missing_doi": 0,
    }
    total_gold = 0
    total_predicted = 0
    total_matched = 0
    per_paper_results: list[dict[str, Any]] = []

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        for paper in gold_papers:
            paper_id = str(paper["paper_id"])
            gold_references = paper["references"]
            predicted_references = _load_predictions(connection, paper_id)
            matches = _match_references(predicted_references, gold_references)
            num_gold = len(gold_references)
            num_predicted = len(predicted_references)
            num_matched = len(matches)
            detection = _detection_metrics(num_matched, num_gold, num_predicted)
            field_counts, field_taxonomy = _score_fields(
                predicted_references, gold_references, matches
            )

            total_gold += num_gold
            total_predicted += num_predicted
            total_matched += num_matched
            _add_field_counts(aggregate_fields, field_counts)
            aggregate_taxonomy["missed_reference"] += num_gold - num_matched
            aggregate_taxonomy["spurious_reference"] += num_predicted - num_matched
            for taxonomy_name, count in field_taxonomy.items():
                aggregate_taxonomy[taxonomy_name] += count

            per_paper_results.append(
                {
                    "paper_id": paper_id,
                    **detection,
                    "num_gold": num_gold,
                    "num_predicted": num_predicted,
                    "num_matched": num_matched,
                    "fields": _with_accuracies(field_counts),
                }
            )
    finally:
        connection.close()

    detection = _detection_metrics(total_matched, total_gold, total_predicted)
    ci_lower, ci_upper = bootstrap_ci(
        [paper["f1"] for paper in per_paper_results], seed=BOOTSTRAP_SEED
    )
    detection_with_ci: dict[str, object] = {
        **detection,
        "f1_bootstrap_ci_95": {"lower": ci_lower, "upper": ci_upper},
    }
    aggregate = {
        "detection": detection_with_ci,
        "field_accuracies": _with_accuracies(aggregate_fields),
        "taxonomy_counts": aggregate_taxonomy,
        "counts": {
            "total_gold_references": total_gold,
            "total_predicted_references": total_predicted,
            "total_matched": total_matched,
        },
    }
    return {"aggregate": aggregate, "per_paper": per_paper_results}


def _render_markdown(result: dict[str, Any]) -> str:
    aggregate = result["aggregate"]
    detection = aggregate["detection"]
    ci = detection["f1_bootstrap_ci_95"]
    lines = [
        "# Citation Extraction Evaluation",
        "",
        (
            f"Detection precision **{detection['precision']:.4f}**, recall "
            f"**{detection['recall']:.4f}**, and F1 **{detection['f1']:.4f}**. "
            f"The 95% bootstrap CI over mean per-paper F1 is "
            f"**[{ci['lower']:.4f}, {ci['upper']:.4f}]**."
        ),
        "",
        "## Field accuracy",
        "",
        "| Field | Correct | Total | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    field_labels = {
        "title": "Title",
        "year": "Year",
        "author": "Author",
        "venue_exact": "Venue (exact)",
        "venue_relaxed": "Venue (relaxed)",
        "doi": "DOI",
    }
    for field in FIELD_NAMES:
        metrics = aggregate["field_accuracies"][field]
        lines.append(
            f"| {field_labels[field]} | {metrics['correct']} | {metrics['total']} | "
            f"{metrics['accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Failure taxonomy",
            "",
            "| Failure | Count |",
            "| --- | ---: |",
        ]
    )
    for failure, count in aggregate["taxonomy_counts"].items():
        lines.append(f"| {failure} | {count} |")

    lines.extend(
        [
            "",
            "## 10 worst papers by F1",
            "",
            "| Paper ID | F1 | Gold | Predicted | Matched |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    worst_papers = sorted(result["per_paper"], key=lambda paper: (paper["f1"], paper["paper_id"]))[
        :10
    ]
    for paper in worst_papers:
        lines.append(
            f"| {paper['paper_id']} | {paper['f1']:.4f} | {paper['num_gold']} | "
            f"{paper['num_predicted']} | {paper['num_matched']} |"
        )
    return "\n".join(lines) + "\n"


def _write_reports(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "citation_extraction_eval.json"
    markdown_path = output_dir / "citation_extraction_eval.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(result), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score extracted PDF citations against the human-verified gold set."
    )
    parser.add_argument("--gold-path", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    gold_path = _resolve_repo_path(args.gold_path)
    db_path = _resolve_repo_path(args.db_path)
    output_dir = _resolve_repo_path(args.output_dir)
    result = evaluate(load_citation_gold(gold_path), db_path)
    _write_reports(result, output_dir)
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
