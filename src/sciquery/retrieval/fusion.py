from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TypeVar

from sciquery.retrieval.base import RetrievedItem

K = TypeVar("K", bound=Hashable)

RRF_K = 60  # ADR-008 / RETRIEVAL-PIPELINE.md default reciprocal-rank constant.


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[K]],
    weights: Mapping[str, float] | None = None,
    k: int = RRF_K,
) -> dict[K, float]:
    """Reciprocal-rank fusion: ``rrf(d) = Σ_i w_i / (k + rank_i(d))``.

    ``rankings`` maps a channel name to its candidate keys ordered best-first
    (rank 1 = first). Absent candidates contribute zero. Chosen over weighted
    raw-score sums because dense/BM25 scores are not calibrated (ADR-008).
    """
    active_weights = dict(weights or {})
    scores: dict[K, float] = {}
    for channel, ranked in rankings.items():
        weight = active_weights.get(channel, 1.0)
        if weight == 0.0:
            continue
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return scores


def rank_channels(
    breakdowns: Mapping[K, Mapping[str, float]],
) -> dict[str, list[K]]:
    """Build per-channel best-first rankings from raw per-channel scores.

    Ties in raw score break deterministically on the candidate key so fusion is
    reproducible across runs.
    """
    channels = {channel for breakdown in breakdowns.values() for channel in breakdown}
    rankings: dict[str, list[K]] = {}
    for channel in channels:
        members = [
            (key, breakdown[channel])
            for key, breakdown in breakdowns.items()
            if channel in breakdown
        ]
        members.sort(key=lambda pair: (-pair[1], _sort_key(pair[0])))
        rankings[channel] = [key for key, _ in members]
    return rankings


def best_source_ranks(rankings: Mapping[str, Sequence[K]]) -> dict[K, int]:
    """Best (lowest) rank each candidate achieved in any channel."""
    best: dict[K, int] = {}
    for ranked in rankings.values():
        for rank, key in enumerate(ranked, start=1):
            if rank < best.get(key, rank + 1):
                best[key] = rank
    return best


def aggregate_paper_score(
    chunk_scores: Sequence[float],
    *,
    top_n: int = 3,
    mean_weight: float = 0.5,
) -> float:
    """Paper score from passage scores: a max-dominant weighted average.

    The score blends the best passage with the capped mean of the top ``N`` and
    normalizes by ``1 + mean_weight`` so the result stays in ``[0, 1]`` for
    in-range inputs (downstream ``GraphRankingSignals`` clamps semantic scores to
    ``1.0``; an un-normalized max+mean of up to ``1.5`` saturated strong papers).
    Truncating to the top ``N`` before averaging is the cap that stops a long
    paper from dominating through sheer chunk count (RETRIEVAL-PIPELINE.md,
    "Dense passage retrieval").
    """
    if not chunk_scores:
        return 0.0
    ordered = sorted((float(score) for score in chunk_scores), reverse=True)
    top = ordered[:top_n]
    return (ordered[0] + mean_weight * (sum(top) / len(top))) / (1.0 + mean_weight)


def _sort_key(key: Hashable) -> tuple:
    if isinstance(key, tuple):
        return tuple(str(part) for part in key)
    return (str(key),)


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
