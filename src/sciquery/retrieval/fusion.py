"""Score fusion helpers."""

from __future__ import annotations

from collections.abc import Mapping

from sciquery.retrieval.base import RetrievedItem


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    minimum = min(scores)
    maximum = max(scores)
    if maximum == minimum:
        if maximum == 0.0:
            return [0.0 for _ in scores]
        return [1.0 for _ in scores]
    scale = maximum - minimum
    return [(score - minimum) / scale for score in scores]


def fuse(breakdowns: Mapping[str, float], weights: Mapping[str, float]) -> float:
    active = {
        key: weight
        for key, weight in weights.items()
        if key in breakdowns and breakdowns[key] is not None
    }
    total = sum(active.values())
    if total <= 0:
        return 0.0
    return sum(breakdowns[key] * weight for key, weight in active.items()) / total


def diversify(items: list[RetrievedItem], max_per_paper: int = 2) -> list[RetrievedItem]:
    if max_per_paper <= 0:
        return []

    counts: dict[str, int] = {}
    diversified: list[RetrievedItem] = []
    for item in items:
        count = counts.get(item.paper_id, 0)
        if count >= max_per_paper:
            continue
        counts[item.paper_id] = count + 1
        diversified.append(item)
    return diversified
