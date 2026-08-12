from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

import numpy as np

from sciquery.evaluation.metrics import paired_permutation_test


@dataclass(frozen=True)
class PairedComparison:
    query_count: int
    left_mean: float
    right_mean: float
    mean_difference: float
    ci_lower: float
    ci_upper: float
    improved: int
    unchanged: int
    worsened: int
    permutation_p_value: float


def compare_paired(
    left_by_query: Mapping[str, float],
    right_by_query: Mapping[str, float],
    *,
    seed: int,
    bootstrap_samples: int = 10_000,
    permutations: int = 10_000,
) -> PairedComparison:
    """Compare left minus right after requiring identical paired query IDs."""
    if set(left_by_query) != set(right_by_query):
        raise ValueError("paired configurations must contain identical query IDs")
    if not left_by_query:
        raise ValueError("paired configurations must not be empty")
    query_ids = sorted(left_by_query)
    left = [float(left_by_query[query_id]) for query_id in query_ids]
    right = [float(right_by_query[query_id]) for query_id in query_ids]
    differences = [a - b for a, b in zip(left, right, strict=True)]
    ci_lower, ci_upper = paired_bootstrap_ci(differences, seed=seed, samples=bootstrap_samples)
    tolerance = 1e-12
    return PairedComparison(
        query_count=len(query_ids),
        left_mean=fmean(left),
        right_mean=fmean(right),
        mean_difference=fmean(differences),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        improved=sum(difference > tolerance for difference in differences),
        unchanged=sum(abs(difference) <= tolerance for difference in differences),
        worsened=sum(difference < -tolerance for difference in differences),
        permutation_p_value=paired_permutation_p_value(
            differences, seed=seed, permutations=permutations
        ),
    )


def compare_clustered(
    left_by_query: Mapping[str, float],
    right_by_query: Mapping[str, float],
    cluster_by_query: Mapping[str, str],
    *,
    seed: int,
    bootstrap_samples: int = 10_000,
    permutations: int = 10_000,
) -> PairedComparison:
    """Paired comparison with whole clusters resampled and sign-flipped together."""
    query_ids = set(left_by_query)
    if query_ids != set(right_by_query) or query_ids != set(cluster_by_query):
        raise ValueError("paired configurations and clusters must contain identical query IDs")
    if not query_ids:
        raise ValueError("paired configurations must not be empty")
    if bootstrap_samples <= 0 or permutations <= 0:
        raise ValueError("bootstrap samples and permutations must be greater than zero")

    ordered_ids = sorted(query_ids)
    left = [float(left_by_query[query_id]) for query_id in ordered_ids]
    right = [float(right_by_query[query_id]) for query_id in ordered_ids]
    differences = np.asarray([a - b for a, b in zip(left, right, strict=True)], dtype=float)
    cluster_names = sorted(set(cluster_by_query.values()))
    cluster_values = [
        differences[
            [
                index
                for index, query_id in enumerate(ordered_ids)
                if cluster_by_query[query_id] == cluster
            ]
        ]
        for cluster in cluster_names
    ]

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(bootstrap_samples)
    for draw in range(bootstrap_samples):
        sampled = rng.integers(0, len(cluster_values), size=len(cluster_values))
        bootstrap_means[draw] = np.concatenate(
            [cluster_values[int(index)] for index in sampled]
        ).mean()
    ci_lower, ci_upper = np.quantile(bootstrap_means, [0.025, 0.975])

    observed = abs(float(differences.mean()))
    if observed == 0.0:
        p_value = 1.0
    elif len(cluster_values) <= 18:
        permuted_statistics = [
            abs(
                sum(
                    sign * float(values.sum())
                    for sign, values in zip(signs, cluster_values, strict=True)
                )
                / len(differences)
            )
            for signs in itertools.product((-1.0, 1.0), repeat=len(cluster_values))
        ]
        p_value = sum(value >= observed - 1e-12 for value in permuted_statistics) / len(
            permuted_statistics
        )
    else:
        extreme = 0
        for _ in range(permutations):
            signs = rng.choice((-1.0, 1.0), size=len(cluster_values))
            statistic = abs(
                sum(
                    float(sign) * float(values.sum())
                    for sign, values in zip(signs, cluster_values, strict=True)
                )
                / len(differences)
            )
            extreme += int(statistic >= observed - 1e-12)
        p_value = (extreme + 1.0) / (permutations + 1.0)

    tolerance = 1e-12
    return PairedComparison(
        query_count=len(ordered_ids),
        left_mean=fmean(left),
        right_mean=fmean(right),
        mean_difference=float(differences.mean()),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        improved=int(np.count_nonzero(differences > tolerance)),
        unchanged=int(np.count_nonzero(np.abs(differences) <= tolerance)),
        worsened=int(np.count_nonzero(differences < -tolerance)),
        permutation_p_value=float(p_value),
    )


def paired_bootstrap_ci(
    differences: Sequence[float],
    *,
    seed: int,
    samples: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile CI for the mean of paired per-query differences."""
    values = np.asarray(differences, dtype=float)
    if samples <= 0:
        raise ValueError("samples must be greater than zero")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if values.size == 0:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=float)
    chunk_size = max(1, min(samples, 1_000_000 // values.size))
    for start in range(0, samples, chunk_size):
        end = min(start + chunk_size, samples)
        indices = rng.integers(0, values.size, size=(end - start, values.size))
        means[start:end] = values[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def paired_permutation_p_value(
    differences: Sequence[float],
    *,
    seed: int,
    permutations: int = 10_000,
) -> float:
    """Two-sided paired randomization p-value using sign flips."""
    if permutations <= 0:
        raise ValueError("permutations must be greater than zero")
    values = [float(value) for value in differences]
    if not values or all(value == 0.0 for value in values):
        return 1.0
    _difference, p_value = paired_permutation_test(
        values,
        [0.0] * len(values),
        num_rounds=permutations,
        seed=seed,
    )
    return p_value


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm step-down family-wise-error adjusted p-values."""
    if any(not 0.0 <= value <= 1.0 for value in p_values):
        raise ValueError("p-values must be between zero and one")
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted
