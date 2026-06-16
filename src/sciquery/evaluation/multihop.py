"""Multi-hop evaluation query loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypedDict

Capability = Literal[
    "semantic_search",
    "citation_traversal",
    "multi_hop",
    "synthesis",
    "citation_attribution",
]
Difficulty = Literal["easy", "medium", "hard"]


class MultiHopQuery(TypedDict):
    id: str
    query: str
    topic: str
    difficulty: Difficulty
    expected_capabilities: list[Capability]
    notes: str


DEFAULT_PATH = Path("data/benchmarks/multihop_queries.json")
CAPABILITIES = {
    "semantic_search",
    "citation_traversal",
    "multi_hop",
    "synthesis",
    "citation_attribution",
}
DIFFICULTIES = {"easy", "medium", "hard"}


def load_multihop_queries(path: Path | str = DEFAULT_PATH) -> list[MultiHopQuery]:
    with Path(path).open(encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        msg = "multi-hop query file must contain a list"
        raise ValueError(msg)
    validated: list[MultiHopQuery] = []
    for record in records:
        _validate_record(record)
        validated.append(record)
    return validated


def _validate_record(record: object) -> None:
    if not isinstance(record, dict):
        msg = "multi-hop query records must be objects"
        raise ValueError(msg)
    required = {"id", "query", "topic", "difficulty", "expected_capabilities", "notes"}
    missing = required - set(record)
    if missing:
        msg = f"missing required fields: {sorted(missing)}"
        raise ValueError(msg)
    if record["difficulty"] not in DIFFICULTIES:
        msg = f"invalid difficulty: {record['difficulty']}"
        raise ValueError(msg)
    capabilities = record["expected_capabilities"]
    if not isinstance(capabilities, list) or not capabilities:
        msg = "expected_capabilities must be a non-empty list"
        raise ValueError(msg)
    invalid = set(capabilities) - CAPABILITIES
    if invalid:
        msg = f"invalid capabilities: {sorted(invalid)}"
        raise ValueError(msg)
    for key in ("id", "query", "topic", "notes"):
        if not isinstance(record[key], str) or not record[key].strip():
            msg = f"{key} must be a non-empty string"
            raise ValueError(msg)
