from __future__ import annotations

import itertools
import math
import random
import statistics
from collections.abc import Mapping, Sequence

Qrels = Mapping[str, Mapping[str, int]]


def _relevant_docs(qrels: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, relevance in qrels.items() if relevance > 0}


def _dedupe_ranked(ranked_doc_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ranked_doc_ids))


def precision_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    retrieved = list(ranked_doc_ids[:k])
    if not retrieved:
        return 0.0
    relevant = _relevant_docs(qrels)
    return sum(1 for doc_id in retrieved if doc_id in relevant) / k


def hit_rate_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Return 1 when at least one relevant document appears in the top k."""
    if k <= 0:
        return 0.0
    relevant = _relevant_docs(qrels)
    return float(any(doc_id in relevant for doc_id in _dedupe_ranked(ranked_doc_ids)[:k]))


def recall_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant = _relevant_docs(qrels)
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in _dedupe_ranked(ranked_doc_ids)[:k] if doc_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0

    def gain(relevance: int, rank: int) -> float:
        return (2**relevance - 1) / math.log2(rank + 1)

    deduped = _dedupe_ranked(ranked_doc_ids)
    dcg = sum(gain(qrels.get(doc_id, 0), rank) for rank, doc_id in enumerate(deduped[:k], 1))
    ideal_relevances = sorted((rel for rel in qrels.values() if rel > 0), reverse=True)[:k]
    ideal_dcg = sum(gain(relevance, rank) for rank, relevance in enumerate(ideal_relevances, 1))
    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def mrr(ranked_doc_ids: Sequence[str], qrels: Mapping[str, int]) -> float:
    relevant = _relevant_docs(qrels)
    for rank, doc_id in enumerate(ranked_doc_ids, 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(
    ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int
) -> float:
    """AP@K: mean of precision@rank over relevant hits within the first K.

    Normalized by ``min(number of relevant, k)`` so a perfect ranking scores 1.0.
    Returns 0.0 when there are no judged relevant documents.
    """
    if k <= 0:
        return 0.0
    relevant = _relevant_docs(qrels)
    if not relevant:
        return 0.0
    hits = 0
    running = 0.0
    for rank, doc_id in enumerate(_dedupe_ranked(ranked_doc_ids)[:k], 1):
        if doc_id in relevant:
            hits += 1
            running += hits / rank
    denominator = min(len(relevant), k)
    return running / denominator if denominator else 0.0


def mean_average_precision(
    rankings: Sequence[Sequence[str]], qrels_list: Sequence[Mapping[str, int]], k: int
) -> float:
    """MAP@K: AP@K averaged over queries (macro average)."""
    if not rankings:
        return 0.0
    scores = [
        average_precision_at_k(ranked, qrels, k)
        for ranked, qrels in zip(rankings, qrels_list, strict=True)
    ]
    return statistics.fmean(scores) if scores else 0.0


def retrieval_metrics_at_k(
    ranked_doc_ids: Sequence[str], qrels: Mapping[str, int], k: int
) -> dict[str, float]:
    return {
        "precision_at_k": precision_at_k(ranked_doc_ids, qrels, k),
        "recall_at_k": recall_at_k(ranked_doc_ids, qrels, k),
        "hit_rate_at_k": hit_rate_at_k(ranked_doc_ids, qrels, k),
        "ndcg_at_k": ndcg_at_k(ranked_doc_ids, qrels, k),
        "mrr": mrr(ranked_doc_ids, qrels),
        "ap_at_k": average_precision_at_k(ranked_doc_ids, qrels, k),
    }


def mean_aggregate(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    totals: dict[str, list[float]] = {}
    for scores in per_query.values():
        for metric, value in scores.items():
            if isinstance(value, int | float) and math.isfinite(value):
                totals.setdefault(metric, []).append(float(value))
    return {metric: statistics.fmean(values) for metric, values in totals.items() if values}


def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Paired t-test; p-value uses Student-t incomplete beta, normal for n >= 30."""
    if len(a) != len(b):
        msg = "paired samples must have the same length"
        raise ValueError(msg)
    if not a:
        msg = "paired samples must not be empty"
        raise ValueError(msg)
    diffs = [float(left) - float(right) for left, right in zip(a, b, strict=True)]
    if all(diff == 0.0 for diff in diffs):
        return 0.0, 1.0
    if len(diffs) == 1:
        return math.copysign(math.inf, diffs[0]), 0.0

    mean_diff = statistics.fmean(diffs)
    stdev = statistics.stdev(diffs)
    if stdev == 0.0:
        return math.copysign(math.inf, mean_diff), 0.0

    t_stat = mean_diff / (stdev / math.sqrt(len(diffs)))
    if len(diffs) >= 30:
        return t_stat, max(0.0, min(1.0, _normal_two_sided_p(t_stat)))

    df = len(diffs) - 1
    x = df / (df + t_stat * t_stat)
    p_value = _regularized_incomplete_beta(df / 2.0, 0.5, x)
    return t_stat, max(0.0, min(1.0, p_value))


_PERMUTATION_EXACT_MAX = 18


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    num_rounds: int = 10000,
    seed: int = 13,
) -> tuple[float, float]:
    """Two-sided paired sign-flip permutation test on the mean difference.

    Exact enumeration of all ``2**n`` sign assignments for ``n <= 18``; otherwise
    a seeded Monte Carlo approximation over ``num_rounds`` rounds. The statistic is
    ``mean(a - b)`` and the p-value is the fraction of permuted statistics whose
    magnitude is at least the observed magnitude. Identical samples yield ``1.0``.
    """
    if len(a) != len(b):
        msg = "paired samples must have the same length"
        raise ValueError(msg)
    if not a:
        msg = "paired samples must not be empty"
        raise ValueError(msg)

    diffs = [float(left) - float(right) for left, right in zip(a, b, strict=True)]
    n = len(diffs)
    observed = statistics.fmean(diffs)
    abs_observed = abs(observed)
    if abs_observed == 0.0:
        return 0.0, 1.0

    tolerance = 1e-12
    if n <= _PERMUTATION_EXACT_MAX:
        total = 0
        count = 0
        for signs in itertools.product((1.0, -1.0), repeat=n):
            stat = sum(sign * diff for sign, diff in zip(signs, diffs, strict=True)) / n
            total += 1
            if abs(stat) >= abs_observed - tolerance:
                count += 1
        return observed, count / total

    rng = random.Random(seed)
    count = 0
    for _ in range(num_rounds):
        stat = sum(diff if rng.random() < 0.5 else -diff for diff in diffs) / n
        if abs(stat) >= abs_observed - tolerance:
            count += 1
    return observed, (count + 1) / (num_rounds + 1)
