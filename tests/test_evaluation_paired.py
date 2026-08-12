from __future__ import annotations

import pytest

from sciquery.evaluation.paired import compare_clustered, compare_paired, holm_adjust


def test_holm_adjust_preserves_input_order() -> None:
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_compare_paired_is_seeded_and_order_independent() -> None:
    left = {"q2": 0.2, "q1": 0.8, "q3": 0.5}
    right = {"q1": 0.4, "q3": 0.5, "q2": 0.4}

    first = compare_paired(left, right, seed=7, bootstrap_samples=200, permutations=200)
    second = compare_paired(
        dict(reversed(list(left.items()))),
        dict(reversed(list(right.items()))),
        seed=7,
        bootstrap_samples=200,
        permutations=200,
    )

    assert first == second
    assert first.mean_difference == pytest.approx((0.4 - 0.2 + 0.0) / 3)
    assert (first.improved, first.unchanged, first.worsened) == (1, 1, 1)


def test_compare_clustered_is_seeded_and_keeps_queries_in_clusters() -> None:
    left = {"q1": 0.8, "q2": 0.7, "q3": 0.2}
    right = {"q1": 0.4, "q2": 0.5, "q3": 0.4}
    clusters = {"q1": "paper-a", "q2": "paper-a", "q3": "paper-b"}

    first = compare_clustered(
        left,
        right,
        clusters,
        seed=11,
        bootstrap_samples=100,
        permutations=100,
    )
    second = compare_clustered(
        left,
        right,
        clusters,
        seed=11,
        bootstrap_samples=100,
        permutations=100,
    )

    assert first == second
    assert first.query_count == 3
    assert first.mean_difference == pytest.approx((0.4 + 0.2 - 0.2) / 3)


def test_compare_paired_rejects_different_query_sets() -> None:
    with pytest.raises(ValueError, match="identical query IDs"):
        compare_paired({"q1": 1.0}, {"q2": 1.0}, seed=1)
