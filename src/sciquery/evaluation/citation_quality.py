from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

FIELDS = ("author", "title", "venue", "year", "doi")
GOLD_REFERENCE_KEYS = set(FIELDS)


def _norm(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(item) for item in value)
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _norm_doi(value: object) -> str:
    text = _norm(value)
    return text.removeprefix("https://doi.org/").removeprefix("doi:")


def _field(record: dict, name: str) -> object:
    if name == "author":
        return record.get("author") or record.get("authors")
    return record.get(name)


def _edge(record: dict) -> tuple[str, str]:
    citing = record.get("citing_paper_id") or record.get("citing") or record.get("source")
    cited = record.get("cited_paper_id") or record.get("cited") or record.get("target")
    return _norm(citing), _norm(cited)


def _records_by_edge(records: Sequence[dict]) -> dict[tuple[str, str], dict]:
    return {_edge(record): record for record in records if all(_edge(record))}


def _match_records(predicted: Sequence[dict], gold: Sequence[dict]) -> list[tuple[dict, dict]]:
    predicted_by_edge = _records_by_edge(predicted)
    matches: list[tuple[dict, dict]] = []
    for gold_record in gold:
        pred_record = predicted_by_edge.get(_edge(gold_record))
        if pred_record is not None:
            matches.append((pred_record, gold_record))
    return matches


def load_citation_gold(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    records = data["papers"] if isinstance(data, dict) and "papers" in data else data
    if not isinstance(records, list):
        msg = "citation gold set must be a list or an object with a 'papers' list"
        raise ValueError(msg)

    validated: list[dict] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            msg = f"gold paper at index {index} must be an object"
            raise ValueError(msg)
        if not (record.get("paper_id") or record.get("pdf_path")):
            msg = f"gold paper at index {index} must include paper_id or pdf_path"
            raise ValueError(msg)
        references = record.get("references")
        if not isinstance(references, list):
            msg = f"gold paper at index {index} must include a references list"
            raise ValueError(msg)
        for ref_index, reference in enumerate(references):
            if not isinstance(reference, dict):
                msg = f"reference {ref_index} for gold paper {index} must be an object"
                raise ValueError(msg)
            missing = GOLD_REFERENCE_KEYS - set(reference)
            if missing:
                missing_keys = ", ".join(sorted(missing))
                msg = f"reference {ref_index} for gold paper {index} missing keys: {missing_keys}"
                raise ValueError(msg)
        validated.append(record)
    return validated


def _field_precision_recall_f1(predicted: Sequence[dict], gold: Sequence[dict]) -> dict[str, dict]:
    predicted_by_edge = _records_by_edge(predicted)
    matched_predicted_indexes: set[int] = set()
    counts = {field: Counter() for field in FIELDS}

    for gold_record in gold:
        pred_record = predicted_by_edge.get(_edge(gold_record))
        if pred_record is not None:
            matched_predicted_indexes.add(id(pred_record))
        for field in FIELDS:
            gold_value = _normalized_field(gold_record, field)
            pred_value = _normalized_field(pred_record, field) if pred_record is not None else ""
            if pred_value and gold_value and pred_value == gold_value:
                counts[field]["tp"] += 1
            elif pred_value and gold_value:
                counts[field]["fp"] += 1
                counts[field]["fn"] += 1
            elif pred_value and not gold_value:
                counts[field]["fp"] += 1
            elif gold_value and not pred_value:
                counts[field]["fn"] += 1

    for pred_record in predicted:
        if id(pred_record) in matched_predicted_indexes:
            continue
        for field in FIELDS:
            if _normalized_field(pred_record, field):
                counts[field]["fp"] += 1

    result: dict[str, dict] = {}
    for field, field_counts in counts.items():
        tp = field_counts["tp"]
        fp = field_counts["fp"]
        fn = field_counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result[field] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    return result


def _normalized_field(record: dict | None, field: str) -> str:
    if record is None:
        return ""
    value = _field(record, field)
    return _norm_doi(value) if field == "doi" else _norm(value)


def evaluate_citation_extraction(predicted: list[dict], gold: list[dict]) -> dict:
    matches = _match_records(predicted, gold)
    field_accuracy: dict[str, float] = {}
    for field in FIELDS:
        correct = 0
        total = 0
        for pred_record, gold_record in matches:
            gold_value = _field(gold_record, field)
            if gold_value in (None, "", []):
                continue
            total += 1
            pred_value = _field(pred_record, field)
            left = _norm_doi(pred_value) if field == "doi" else _norm(pred_value)
            right = _norm_doi(gold_value) if field == "doi" else _norm(gold_value)
            correct += int(left == right)
        field_accuracy[field] = correct / total if total else 0.0

    predicted_edges = set(_records_by_edge(predicted))
    gold_edges = set(_records_by_edge(gold))
    true_positive = len(predicted_edges & gold_edges)
    precision = true_positive / len(predicted_edges) if predicted_edges else 0.0
    recall = true_positive / len(gold_edges) if gold_edges else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    doi_total = sum(1 for record in gold if _norm_doi(record.get("doi")))
    doi_correct = sum(
        1
        for pred_record, gold_record in matches
        if _norm_doi(gold_record.get("doi"))
        and _norm_doi(pred_record.get("doi")) == _norm_doi(gold_record.get("doi"))
    )

    taxonomy: Counter[str] = Counter()
    for pred_record, gold_record in matches:
        if _norm(_field(gold_record, "author")) and not _norm(_field(pred_record, "author")):
            taxonomy["missing_author"] += 1
        if gold_record.get("year") and str(pred_record.get("year")) != str(gold_record.get("year")):
            taxonomy["wrong_year"] += 1
        if _norm_doi(gold_record.get("doi")) and not _norm_doi(pred_record.get("doi")):
            taxonomy["unresolved_doi"] += 1
    taxonomy["malformed"] += sum(
        1
        for pred_record in predicted
        if pred_record.get("malformed") or not all(_edge(pred_record))
    )
    taxonomy["wrong_link"] += len(predicted_edges - gold_edges)

    return {
        "field_accuracy": field_accuracy,
        "field_precision_recall_f1": _field_precision_recall_f1(predicted, gold),
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "doi_resolution_accuracy": doi_correct / doi_total if doi_total else 0.0,
        "failure_taxonomy": {
            key: taxonomy.get(key, 0)
            for key in (
                "missing_author",
                "wrong_year",
                "unresolved_doi",
                "malformed",
                "wrong_link",
            )
        },
    }


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int | None = None
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    data = [float(value) for value in values]
    estimates: list[float] = []
    for _ in range(n_boot):
        sample = [data[rng.randrange(len(data))] for _ in data]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    lo_index = min(len(estimates) - 1, max(0, int((alpha / 2) * len(estimates))))
    hi_index = min(len(estimates) - 1, max(0, int((1 - alpha / 2) * len(estimates)) - 1))
    return estimates[lo_index], estimates[hi_index]
