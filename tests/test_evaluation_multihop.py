from __future__ import annotations

import json
from pathlib import Path

import pytest

from sciquery.evaluation.multihop import load_multihop_queries


def _base_record() -> dict:
    return {
        "id": "q1",
        "query": "How does X relate to Y?",
        "topic": "topic",
        "difficulty": "easy",
        "expected_capabilities": ["multi_hop", "synthesis"],
        "notes": "some notes",
    }


def _write(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_multihop_queries_accepts_valid_records(tmp_path: Path) -> None:
    path = _write(tmp_path, [_base_record()])
    records = load_multihop_queries(path)
    assert records == [_base_record()]


def test_load_multihop_queries_rejects_non_list_top_level(tmp_path: Path) -> None:
    path = _write(tmp_path, {"not": "a list"})
    with pytest.raises(ValueError, match="must contain a list"):
        load_multihop_queries(path)


def test_load_multihop_queries_rejects_non_object_record(tmp_path: Path) -> None:
    path = _write(tmp_path, ["not-a-dict"])
    with pytest.raises(ValueError, match="must be objects"):
        load_multihop_queries(path)


def test_load_multihop_queries_rejects_missing_required_fields(tmp_path: Path) -> None:
    record = _base_record()
    del record["notes"]
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match="missing required fields"):
        load_multihop_queries(path)


def test_load_multihop_queries_rejects_invalid_difficulty(tmp_path: Path) -> None:
    record = _base_record()
    record["difficulty"] = "impossible"
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match="invalid difficulty"):
        load_multihop_queries(path)


def test_load_multihop_queries_rejects_non_list_capabilities(tmp_path: Path) -> None:
    record = _base_record()
    record["expected_capabilities"] = "multi_hop"
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match="non-empty list"):
        load_multihop_queries(path)


def test_load_multihop_queries_rejects_empty_capabilities(tmp_path: Path) -> None:
    record = _base_record()
    record["expected_capabilities"] = []
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match="non-empty list"):
        load_multihop_queries(path)


def test_load_multihop_queries_rejects_invalid_capability_names(tmp_path: Path) -> None:
    record = _base_record()
    record["expected_capabilities"] = ["multi_hop", "teleportation"]
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match="invalid capabilities"):
        load_multihop_queries(path)


@pytest.mark.parametrize("field", ["id", "query", "topic", "notes"])
def test_load_multihop_queries_rejects_blank_string_fields(tmp_path: Path, field: str) -> None:
    record = _base_record()
    record[field] = "   "
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match=f"{field} must be a non-empty string"):
        load_multihop_queries(path)


@pytest.mark.parametrize("field", ["id", "query", "topic", "notes"])
def test_load_multihop_queries_rejects_non_string_fields(tmp_path: Path, field: str) -> None:
    record = _base_record()
    record[field] = 123
    path = _write(tmp_path, [record])
    with pytest.raises(ValueError, match=f"{field} must be a non-empty string"):
        load_multihop_queries(path)
