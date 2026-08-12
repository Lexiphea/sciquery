"""Evaluate citation extraction against the human-verified citation gold set."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from sciquery.evaluation.citation_quality import (
    _norm,
    _norm_doi,
    bootstrap_ci,
    load_citation_gold,
)
from sciquery.evaluation.progress import ProgressLogger, status

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD_PATH = REPO_ROOT / "data/benchmarks/citation_gold/gold_set.json"
DEFAULT_DB_PATH = REPO_ROOT / "data/sciquery.db"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports"
FUZZY_TITLE_THRESHOLD = 0.90
BOOTSTRAP_SEED = 42
ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ARXIV_ID_RE = re.compile(r"(?:arxiv:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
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
        SELECT citation_id, citing_paper_id, cited_paper_id, raw_reference,
               normalized_title, normalized_authors, year, doi, venue,
               citation_marker, resolution_method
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
    """Match identifiers first, then exact and fuzzy bibliographic titles."""
    predicted_titles = [_norm(reference.get("normalized_title")) for reference in predicted]
    gold_titles = [_norm(reference.get("title")) for reference in gold]
    predicted_by_title: dict[str, deque[int]] = defaultdict(deque)
    for predicted_index, title in enumerate(predicted_titles):
        if title:
            predicted_by_title[title].append(predicted_index)

    matched_predicted: set[int] = set()
    matched_gold: set[int] = set()
    matches: list[ReferenceMatch] = []
    predicted_by_identifier: dict[str, deque[int]] = defaultdict(deque)
    for predicted_index, reference in enumerate(predicted):
        for identifier in (
            _norm_doi(reference.get("doi")),
            _predicted_arxiv_id(reference),
        ):
            if identifier:
                predicted_by_identifier[identifier].append(predicted_index)
    for gold_index, reference in enumerate(gold):
        identifiers = (
            _norm_doi(reference.get("doi")),
            _norm(reference.get("arxiv_id")),
        )
        predicted_index: int | None = None
        for identifier in identifiers:
            candidates = predicted_by_identifier.get(identifier)
            while candidates and candidates[0] in matched_predicted:
                candidates.popleft()
            if identifier and candidates:
                predicted_index = candidates.popleft()
                break
        if predicted_index is None:
            continue
        matched_predicted.add(predicted_index)
        matched_gold.add(gold_index)
        similarity = SequenceMatcher(
            None, gold_titles[gold_index], predicted_titles[predicted_index]
        ).ratio()
        matches.append(ReferenceMatch(predicted_index, gold_index, similarity))

    for gold_index, title in enumerate(gold_titles):
        if gold_index in matched_gold:
            continue
        candidates = predicted_by_title.get(title)
        while candidates and candidates[0] in matched_predicted:
            candidates.popleft()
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


def evaluate(
    gold_papers: Sequence[dict[str, Any]], db_path: Path, *, log_progress: bool = False
) -> dict[str, Any]:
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

    progress = (
        ProgressLogger("[citation aggregate]", len(gold_papers), "papers") if log_progress else None
    )
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        for position, paper in enumerate(gold_papers, start=1):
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
            if progress is not None:
                progress.update(position, detail=f"paper={paper_id}")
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


def _source_type(reference: dict[str, Any]) -> str:
    venue = _norm(reference.get("venue"))
    if reference.get("arxiv_id") or "arxiv" in venue:
        return "arxiv"
    if reference.get("doi"):
        return "doi"
    return "other"


def _reference_format(predicted: dict[str, Any] | None) -> str:
    marker = _norm((predicted or {}).get("citation_marker"))
    if re.fullmatch(r"\[?\d+(?:\s*[-,]\s*\d+)*\]?", marker):
        return "numeric"
    if marker and re.search(r"(?:19|20)\d{2}", marker):
        return "author_year"
    return "unknown"


def _predicted_arxiv_id(reference: dict[str, Any] | None) -> str:
    match = _ARXIV_ID_RE.search(str((reference or {}).get("raw_reference") or ""))
    return match.group(1).lower() if match else ""


def _lookup_arxiv_titles(titles: dict[str, str], client: httpx.Client) -> dict[str, str]:
    response = client.get(
        ARXIV_API_URL,
        params={
            "search_query": " OR ".join(f'ti:"{title}"' for title in titles.values()),
            "start": 0,
            "max_results": max(1, len(titles) * 3),
        },
        timeout=30.0,
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    matches: dict[str, str] = {}
    for entry in root.findall("atom:entry", namespace):
        returned_title = _norm(" ".join((entry.findtext("atom:title", "", namespace)).split()))
        unmatched = [key for key in titles if key not in matches]
        if not unmatched:
            break
        best_key = max(
            unmatched,
            key=lambda key: SequenceMatcher(None, key, returned_title).ratio(),
        )
        if SequenceMatcher(None, best_key, returned_title).ratio() < 0.92:
            continue
        identifier = entry.findtext("atom:id", "", namespace).rstrip("/").rsplit("/", 1)[-1]
        if identifier:
            matches[best_key] = identifier
    return matches


def enrich_gold_with_arxiv(
    gold_papers: Sequence[dict[str, Any]],
    *,
    cache_path: Path,
    delay_seconds: float = 3.0,
    client: httpx.Client | None = None,
    known_arxiv_by_title: dict[str, str] | None = None,
    batch_size: int = 10,
    log_progress: bool = False,
) -> list[dict[str, Any]]:
    """Return an enriched copy and cache accepted title-to-arXiv matches."""
    enriched = json.loads(json.dumps(list(gold_papers)))
    cache: dict[str, str | None] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    pending: dict[str, str] = {}
    references_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for paper in enriched:
        for reference in paper.get("references", []):
            reference["source_type"] = _source_type(reference)
            if reference["source_type"] != "arxiv" or reference.get("arxiv_id"):
                continue
            title = str(reference.get("title") or "").strip()
            key = _norm(title)
            if not key:
                continue
            known_arxiv_id = (known_arxiv_by_title or {}).get(key)
            if known_arxiv_id:
                reference["arxiv_id"] = known_arxiv_id
                reference["arxiv_id_label_source"] = "local_corpus_title_match"
                continue
            references_by_key[key].append(reference)
            if key not in cache:
                pending[key] = title

    owns_client = client is None
    active_client = client or httpx.Client(headers={"User-Agent": "SciQuery evaluation"})
    try:
        batches = [
            list(pending.items())[start : start + batch_size]
            for start in range(0, len(pending), batch_size)
        ]
        progress = (
            ProgressLogger("[citation arXiv enrichment]", len(batches), "batches")
            if log_progress
            else None
        )
        if log_progress:
            status(
                f"[citation arXiv enrichment] {len(cache):,} cached titles, "
                f"{len(pending):,} uncached titles, batch size {batch_size}"
            )
        for index, batch in enumerate(batches):
            requested = dict(batch)
            matches = _lookup_arxiv_titles(requested, active_client)
            cache.update({key: matches.get(key) for key in requested})
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if progress is not None:
                progress.update(index + 1, detail=f"matched={len(matches)}/{len(requested)}")
            if delay_seconds > 0 and index < len(batches) - 1:
                time.sleep(delay_seconds)
        for key, references in references_by_key.items():
            for reference in references:
                reference["arxiv_id"] = cache.get(key)
                if cache.get(key):
                    reference["arxiv_id_label_source"] = "arxiv_api_title_match_0.92"
    finally:
        if owns_client:
            active_client.close()
    return enriched


def _known_arxiv_titles(db_path: Path) -> dict[str, str]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {
            _norm(title): str(arxiv_id)
            for title, arxiv_id in connection.execute(
                "SELECT title, arxiv_id FROM papers WHERE arxiv_id IS NOT NULL"
            )
            if title and arxiv_id
        }
    finally:
        connection.close()


def _corpus_indexes(connection: sqlite3.Connection) -> tuple[dict[str, str], dict[str, str]]:
    by_title: dict[str, str] = {}
    by_identifier: dict[str, str] = {}
    for row in connection.execute("SELECT paper_id, title, doi, arxiv_id FROM papers"):
        title = _norm(row["title"])
        if title and title not in by_title:
            by_title[title] = str(row["paper_id"])
        doi = _norm_doi(row["doi"])
        if doi:
            by_identifier[f"doi:{doi}"] = str(row["paper_id"])
        arxiv_id = _norm(row["arxiv_id"])
        if arxiv_id:
            by_identifier[f"arxiv:{arxiv_id}"] = str(row["paper_id"])
    return by_title, by_identifier


def _expected_paper_match(
    reference: dict[str, Any], by_title: dict[str, str], by_identifier: dict[str, str]
) -> tuple[str | None, str]:
    doi = _norm_doi(reference.get("doi"))
    if doi and (paper_id := by_identifier.get(f"doi:{doi}")):
        return paper_id, "gold_doi"
    arxiv_id = _norm(reference.get("arxiv_id"))
    if arxiv_id and (paper_id := by_identifier.get(f"arxiv:{arxiv_id}")):
        return paper_id, "gold_arxiv_id"
    title = _norm(reference.get("title"))
    if not title:
        return None, "absent_from_corpus"
    if paper_id := by_title.get(title):
        return paper_id, "gold_title_exact"
    best_title = max(
        by_title,
        key=lambda candidate: SequenceMatcher(None, title, candidate).ratio(),
        default="",
    )
    if best_title and SequenceMatcher(None, title, best_title).ratio() >= 0.97:
        return by_title[best_title], "gold_title_fuzzy_0.97"
    return None, "absent_from_corpus"


def _metadata_correct(predicted: dict[str, Any], gold: dict[str, Any]) -> bool:
    checks = [_norm(predicted.get("normalized_title")) == _norm(gold.get("title"))]
    if gold.get("year") is not None:
        checks.append(_normalized_year(predicted.get("year")) == _normalized_year(gold.get("year")))
    if gold.get("author"):
        checks.append(_author_matches(predicted, gold.get("author")))
    if gold.get("venue"):
        predicted_venue = _norm(predicted.get("venue"))
        gold_venue = _norm(gold.get("venue"))
        checks.append(
            bool(
                predicted_venue and (predicted_venue in gold_venue or gold_venue in predicted_venue)
            )
        )
    return all(checks)


def _empty_stage_counts() -> dict[str, dict[str, int]]:
    return {
        stage: {"tp": 0, "fp": 0, "fn": 0}
        for stage in (
            "reference_detection",
            "metadata_parsing",
            "identifier_extraction",
            "resolution",
            "citation_edge",
        )
    }


def _add_outcome(
    counts: dict[str, int], gold_positive: bool, predicted_positive: bool, correct: bool
) -> None:
    if correct:
        counts["tp"] += 1
    else:
        counts["fn"] += int(gold_positive)
        counts["fp"] += int(predicted_positive)


def _prf(counts: dict[str, int]) -> tuple[float, float, float]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _bootstrap_stage_ci(
    per_paper: list[dict[str, dict[str, int]]], stage: str, *, seed: int, samples: int
) -> dict[str, tuple[float, float]]:
    if not per_paper:
        return {metric: (0.0, 0.0) for metric in ("precision", "recall", "f1")}
    rng = np.random.default_rng(seed)
    values = {metric: np.empty(samples) for metric in ("precision", "recall", "f1")}
    for draw in range(samples):
        indexes = rng.integers(0, len(per_paper), size=len(per_paper))
        counts = {"tp": 0, "fp": 0, "fn": 0}
        for index in indexes:
            for key in counts:
                counts[key] += per_paper[int(index)][stage][key]
        precision, recall, f1 = _prf(counts)
        values["precision"][draw] = precision
        values["recall"][draw] = recall
        values["f1"][draw] = f1
    intervals: dict[str, tuple[float, float]] = {}
    for metric, scores in values.items():
        lower, upper = np.quantile(scores, [0.025, 0.975])
        intervals[metric] = (float(lower), float(upper))
    return intervals


def evaluate_stages(
    gold_papers: Sequence[dict[str, Any]],
    db_path: Path,
    *,
    seed: int = BOOTSTRAP_SEED,
    bootstrap_samples: int = 10_000,
    log_progress: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Return stage summaries, reference rows, and source/format breakdowns."""
    aggregate = _empty_stage_counts()
    per_paper_counts: list[dict[str, dict[str, int]]] = []
    reference_rows: list[dict[str, object]] = []

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        by_title, by_identifier = _corpus_indexes(connection)
        graph_edges = {
            (str(row[0]), str(row[1]))
            for row in connection.execute(
                "SELECT source_node_id, target_node_id FROM graph_edges WHERE edge_type = 'CITES'"
            )
        }
        progress = (
            ProgressLogger("[citation stages]", len(gold_papers), "papers")
            if log_progress
            else None
        )
        for position, paper in enumerate(gold_papers, start=1):
            paper_id = str(paper["paper_id"])
            gold = list(paper["references"])
            predicted = _load_predictions(connection, paper_id)
            matches = _match_references(predicted, gold)
            matched_gold = {match.gold_index: match for match in matches}
            matched_predicted = {match.predicted_index for match in matches}
            paper_counts = _empty_stage_counts()

            paper_counts["reference_detection"] = {
                "tp": len(matches),
                "fp": len(predicted) - len(matches),
                "fn": len(gold) - len(matches),
            }

            for gold_index, gold_reference in enumerate(gold):
                match = matched_gold.get(gold_index)
                predicted_reference = predicted[match.predicted_index] if match else None
                expected_id, expected_id_source = _expected_paper_match(
                    gold_reference, by_title, by_identifier
                )
                gold_identifier = _norm_doi(gold_reference.get("doi")) or _norm(
                    gold_reference.get("arxiv_id")
                )
                predicted_identifier = (
                    _norm_doi(predicted_reference.get("doi")) if predicted_reference else ""
                ) or _predicted_arxiv_id(predicted_reference)
                metadata_ok = bool(
                    predicted_reference and _metadata_correct(predicted_reference, gold_reference)
                )
                _add_outcome(
                    paper_counts["metadata_parsing"],
                    True,
                    predicted_reference is not None,
                    metadata_ok,
                )
                _add_outcome(
                    paper_counts["identifier_extraction"],
                    bool(gold_identifier),
                    bool(predicted_identifier),
                    bool(gold_identifier and gold_identifier == predicted_identifier),
                )
                predicted_target = (
                    str(predicted_reference.get("cited_paper_id") or "")
                    if predicted_reference
                    else ""
                )
                _add_outcome(
                    paper_counts["resolution"],
                    expected_id is not None,
                    bool(predicted_target),
                    bool(expected_id and predicted_target == expected_id),
                )
                edge_exists = bool(
                    expected_id
                    and predicted_target == expected_id
                    and (paper_id, expected_id) in graph_edges
                )
                predicted_edge = bool(
                    predicted_target and (paper_id, predicted_target) in graph_edges
                )
                _add_outcome(
                    paper_counts["citation_edge"],
                    expected_id is not None,
                    predicted_edge,
                    edge_exists,
                )

                errors: list[str] = []
                if predicted_reference is None:
                    errors.append("missed_reference")
                elif not metadata_ok:
                    errors.append("metadata_parsing_error")
                if gold_identifier and gold_identifier != predicted_identifier:
                    errors.append("identifier_resolution_failure")
                if expected_id is None:
                    errors.append("correct_reference_but_paper_absent_from_corpus")
                elif predicted_target and predicted_target != expected_id:
                    errors.append("incorrect_title_match")
                if predicted_edge and predicted_target != expected_id:
                    errors.append("false_graph_edge")
                source_type = _source_type(gold_reference)
                reference_format = _reference_format(predicted_reference)
                reference_rows.append(
                    {
                        "paper_id": paper_id,
                        "gold_reference_index": gold_index,
                        "prediction_id": (predicted_reference or {}).get("citation_id", ""),
                        "gold_title": gold_reference.get("title") or "",
                        "predicted_title": (predicted_reference or {}).get("normalized_title", ""),
                        "gold_author": gold_reference.get("author") or "",
                        "predicted_authors": json.dumps(
                            (predicted_reference or {}).get("normalized_authors") or []
                        ),
                        "gold_year": gold_reference.get("year") or "",
                        "predicted_year": (predicted_reference or {}).get("year") or "",
                        "gold_venue": gold_reference.get("venue") or "",
                        "predicted_venue": (predicted_reference or {}).get("venue") or "",
                        "raw_reference": (predicted_reference or {}).get("raw_reference") or "",
                        "resolution_method": (predicted_reference or {}).get("resolution_method")
                        or "",
                        "gold_doi": gold_reference.get("doi") or "",
                        "predicted_doi": (predicted_reference or {}).get("doi", ""),
                        "gold_arxiv_id": gold_reference.get("arxiv_id") or "",
                        "gold_arxiv_id_label_source": gold_reference.get("arxiv_id_label_source")
                        or "",
                        "predicted_arxiv_id": _predicted_arxiv_id(predicted_reference),
                        "expected_paper_id": expected_id or "",
                        "expected_paper_id_label_source": expected_id_source,
                        "predicted_paper_id": predicted_target,
                        "source_type": source_type,
                        "reference_format": reference_format,
                        "matched": predicted_reference is not None,
                        "metadata_correct": metadata_ok,
                        "identifier_correct": (
                            gold_identifier == predicted_identifier if gold_identifier else ""
                        ),
                        "resolution_correct": (
                            predicted_target == expected_id if expected_id else ""
                        ),
                        "edge_correct": edge_exists if expected_id else "",
                        "error_classes": "|".join(errors),
                    }
                )
            for predicted_index, predicted_reference in enumerate(predicted):
                if predicted_index in matched_predicted:
                    continue
                has_identifier = bool(
                    _norm_doi(predicted_reference.get("doi"))
                    or _predicted_arxiv_id(predicted_reference)
                )
                paper_counts["metadata_parsing"]["fp"] += 1
                paper_counts["identifier_extraction"]["fp"] += int(has_identifier)
                paper_counts["resolution"]["fp"] += int(
                    bool(predicted_reference.get("cited_paper_id"))
                )
                edge = (
                    paper_id,
                    str(predicted_reference.get("cited_paper_id") or ""),
                ) in graph_edges
                paper_counts["citation_edge"]["fp"] += int(edge)
                reference_rows.append(
                    {
                        "paper_id": paper_id,
                        "gold_reference_index": "",
                        "prediction_id": predicted_reference.get("citation_id", ""),
                        "gold_title": "",
                        "predicted_title": predicted_reference.get("normalized_title", ""),
                        "gold_author": "",
                        "predicted_authors": json.dumps(
                            predicted_reference.get("normalized_authors") or []
                        ),
                        "gold_year": "",
                        "predicted_year": predicted_reference.get("year") or "",
                        "gold_venue": "",
                        "predicted_venue": predicted_reference.get("venue") or "",
                        "raw_reference": predicted_reference.get("raw_reference") or "",
                        "resolution_method": predicted_reference.get("resolution_method") or "",
                        "gold_doi": "",
                        "predicted_doi": predicted_reference.get("doi", ""),
                        "gold_arxiv_id": "",
                        "gold_arxiv_id_label_source": "",
                        "predicted_arxiv_id": _predicted_arxiv_id(predicted_reference),
                        "expected_paper_id": "",
                        "expected_paper_id_label_source": "no_gold_reference",
                        "predicted_paper_id": predicted_reference.get("cited_paper_id", ""),
                        "source_type": "unknown",
                        "reference_format": _reference_format(predicted_reference),
                        "matched": False,
                        "metadata_correct": False,
                        "identifier_correct": False if has_identifier else "",
                        "resolution_correct": False
                        if predicted_reference.get("cited_paper_id")
                        else "",
                        "edge_correct": False if edge else "",
                        "error_classes": "incorrectly_split_or_merged_reference"
                        + ("|false_graph_edge" if edge else ""),
                    }
                )

            for stage in aggregate:
                for key in ("tp", "fp", "fn"):
                    aggregate[stage][key] += paper_counts[stage][key]
            per_paper_counts.append(paper_counts)
            if progress is not None:
                progress.update(position, detail=f"paper={paper_id}")
    finally:
        connection.close()

    stage_rows: list[dict[str, object]] = []
    for stage, counts in aggregate.items():
        precision, recall, f1 = _prf(counts)
        intervals = _bootstrap_stage_ci(
            per_paper_counts, stage, seed=seed, samples=bootstrap_samples
        )
        stage_rows.append(
            {
                "stage": stage,
                **counts,
                "precision": precision,
                "precision_ci_95_lower": intervals["precision"][0],
                "precision_ci_95_upper": intervals["precision"][1],
                "recall": recall,
                "recall_ci_95_lower": intervals["recall"][0],
                "recall_ci_95_upper": intervals["recall"][1],
                "f1": f1,
                "f1_ci_95_lower": intervals["f1"][0],
                "f1_ci_95_upper": intervals["f1"][1],
                "seed": seed,
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_unit": "paper",
            }
        )

    # Reference-level detection accuracy by source/format. Other stage breakdowns
    # remain in the reference CSV and can be regrouped without losing information.
    breakdown_rows: list[dict[str, object]] = []
    for source_type in sorted({str(row["source_type"]) for row in reference_rows}):
        for reference_format in sorted({str(row["reference_format"]) for row in reference_rows}):
            subset = [
                row
                for row in reference_rows
                if row["source_type"] == source_type
                and row["reference_format"] == reference_format
                and row["gold_reference_index"] != ""
            ]
            if not subset:
                continue
            correct = sum(bool(row["matched"]) for row in subset)
            breakdown_rows.append(
                {
                    "source_type": source_type,
                    "reference_format": reference_format,
                    "reference_format_label_source": "predicted_citation_marker",
                    "references": len(subset),
                    "detected": correct,
                    "detection_recall": correct / len(subset),
                    "metadata_accuracy": sum(bool(row["metadata_correct"]) for row in subset)
                    / len(subset),
                    "identifier_accuracy": _optional_accuracy(subset, "identifier_correct"),
                    "resolution_accuracy": _optional_accuracy(subset, "resolution_correct"),
                    "edge_accuracy": _optional_accuracy(subset, "edge_correct"),
                }
            )
    return stage_rows, reference_rows, breakdown_rows


def _optional_accuracy(rows: list[dict[str, object]], field: str) -> float | str:
    labeled = [bool(row[field]) for row in rows if row[field] != ""]
    return sum(labeled) / len(labeled) if labeled else ""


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


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_stage_reports(
    output_dir: Path,
    stage_rows: list[dict[str, object]],
    reference_rows: list[dict[str, object]],
    breakdown_rows: list[dict[str, object]],
) -> None:
    _write_csv(
        output_dir / "citation_extraction_stages.csv",
        stage_rows,
        [
            "stage",
            "tp",
            "fp",
            "fn",
            "precision",
            "precision_ci_95_lower",
            "precision_ci_95_upper",
            "recall",
            "recall_ci_95_lower",
            "recall_ci_95_upper",
            "f1",
            "f1_ci_95_lower",
            "f1_ci_95_upper",
            "seed",
            "bootstrap_samples",
            "bootstrap_unit",
        ],
    )
    _write_csv(
        output_dir / "citation_extraction_references.csv",
        reference_rows,
        [
            "paper_id",
            "gold_reference_index",
            "prediction_id",
            "gold_title",
            "predicted_title",
            "gold_author",
            "predicted_authors",
            "gold_year",
            "predicted_year",
            "gold_venue",
            "predicted_venue",
            "raw_reference",
            "resolution_method",
            "gold_doi",
            "predicted_doi",
            "gold_arxiv_id",
            "gold_arxiv_id_label_source",
            "predicted_arxiv_id",
            "expected_paper_id",
            "expected_paper_id_label_source",
            "predicted_paper_id",
            "source_type",
            "reference_format",
            "matched",
            "metadata_correct",
            "identifier_correct",
            "resolution_correct",
            "edge_correct",
            "error_classes",
        ],
    )
    _write_csv(
        output_dir / "citation_extraction_breakdown.csv",
        breakdown_rows,
        [
            "source_type",
            "reference_format",
            "reference_format_label_source",
            "references",
            "detected",
            "detection_recall",
            "metadata_accuracy",
            "identifier_accuracy",
            "resolution_accuracy",
            "edge_accuracy",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score extracted PDF citations against the human-verified gold set."
    )
    parser.add_argument("--gold-path", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument(
        "--enrich-arxiv",
        action="store_true",
        help="Look up missing arXiv IDs for gold references whose venue is arXiv.",
    )
    parser.add_argument(
        "--arxiv-cache",
        type=Path,
        default=Path("data/benchmarks/citation_gold/arxiv_cache.json"),
    )
    parser.add_argument("--arxiv-delay-seconds", type=float, default=3.0)
    parser.add_argument("--arxiv-batch-size", type=int, default=10)
    args = parser.parse_args()

    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be greater than zero")
    if args.arxiv_batch_size <= 0:
        parser.error("--arxiv-batch-size must be greater than zero")
    gold_path = _resolve_repo_path(args.gold_path)
    db_path = _resolve_repo_path(args.db_path)
    output_dir = _resolve_repo_path(args.output_dir)
    status(f"[citation] Loading gold set from {gold_path}")
    gold_papers = load_citation_gold(gold_path)
    reference_count = sum(len(paper["references"]) for paper in gold_papers)
    status(f"[citation] Loaded {len(gold_papers):,} papers and {reference_count:,} gold references")
    if args.enrich_arxiv:
        status("[citation] Enriching missing arXiv identifiers")
        gold_papers = enrich_gold_with_arxiv(
            gold_papers,
            cache_path=_resolve_repo_path(args.arxiv_cache),
            delay_seconds=max(0.0, args.arxiv_delay_seconds),
            known_arxiv_by_title=_known_arxiv_titles(db_path),
            batch_size=args.arxiv_batch_size,
            log_progress=True,
        )
    status("[citation] Computing aggregate extraction metrics")
    result = evaluate(gold_papers, db_path, log_progress=True)
    status(
        f"[citation stages] Scoring reference stages and running "
        f"{args.bootstrap_samples:,} bootstrap samples"
    )
    stage_rows, reference_rows, breakdown_rows = evaluate_stages(
        gold_papers,
        db_path,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        log_progress=True,
    )
    status(
        f"[citation statistics] Completed stage scoring with "
        f"{args.bootstrap_samples:,} bootstrap samples"
    )
    status(f"[citation] Writing CSV and Markdown reports to {output_dir}")
    _write_reports(result, output_dir)
    _write_stage_reports(output_dir, stage_rows, reference_rows, breakdown_rows)
    status("[citation complete] Evaluation finished")
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
