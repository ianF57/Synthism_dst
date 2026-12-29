"""Hand-computed checks for the evaluation statistics.

Each expected value is simple enough to recompute by hand, which is the point:
the metric layer has to be auditable rather than trusted.
"""

from __future__ import annotations

import math

import pytest

from synthsim.evaluation import stats
from synthsim.evaluation.power import (
    achieved_power,
    minimum_detectable_effect,
    required_n,
)


def test_total_variation_distance_is_half_the_absolute_difference():
    assert stats.total_variation_distance([1, 1, 0], [1, 0, 1]) == pytest.approx(0.5)
    assert stats.total_variation_distance([2, 0], [2, 0]) == 0.0
    assert stats.total_variation_distance([], [1]) is None


def test_jensen_shannon_is_zero_for_identical_distributions():
    assert stats.jensen_shannon_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert stats.jensen_shannon_divergence([1, 0], [0, 1]) == pytest.approx(1.0)


def test_ks_and_wasserstein_on_known_samples():
    assert stats.ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0
    assert stats.ks_statistic([1], [3]) == pytest.approx(1.0)
    assert stats.wasserstein_1d([0], [1]) == pytest.approx(1.0)
    assert stats.wasserstein_1d([0, 2], [0, 2]) == pytest.approx(0.0)


def test_gini_on_equality_and_concentration():
    assert stats.gini([1, 1, 1]) == pytest.approx(0.0)
    # Two zeros and ten: (2 * 30) / (3 * 10) - 4/3 = 2/3.
    assert stats.gini([0, 0, 10]) == pytest.approx(2 / 3)
    assert stats.gini([0, 0, 0]) is None


def test_entropy_and_effective_number():
    assert stats.entropy([1, 1]) == pytest.approx(1.0)
    assert stats.effective_number([1, 1]) == pytest.approx(2.0)
    assert stats.entropy([]) is None


def test_cramers_v_is_one_for_a_perfect_two_by_two_association():
    assert stats.cramers_v([[10, 0], [0, 10]]) == pytest.approx(1.0)
    assert stats.cramers_v([[10], [10]]) is None


def test_cohens_kappa_perfect_and_undefined_cases():
    assert stats.cohens_kappa(["a", "b", "a"], ["a", "b", "a"]) == pytest.approx(1.0)
    assert stats.cohens_kappa(["a", "a"], ["a", "a"]) is None
    assert stats.cohens_kappa([], []) is None


def test_krippendorff_alpha_perfect_agreement():
    ratings = [["a", "a"], ["b", "b"], ["a", "a"]]
    assert stats.krippendorff_alpha_nominal(ratings) == pytest.approx(1.0)
    assert stats.krippendorff_alpha_nominal([["a"], ["b"]]) is None


def test_icc_is_one_for_identical_within_group_values():
    assert stats.icc_1_1([[1, 1], [5, 5], [9, 9]]) == pytest.approx(1.0)
    assert stats.icc_1_1([[1], [2]]) is None


def test_cronbach_alpha_for_identical_items_is_one():
    matrix = [[1, 1], [2, 2], [3, 3]]
    assert stats.cronbach_alpha(matrix) == pytest.approx(1.0)
    assert stats.cronbach_alpha([[1], [2]]) is None


def test_pearson_and_intervals_handle_constant_input():
    assert stats.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert stats.pearson([1, 1, 1], [2, 4, 6]) is None
    assert stats.wilson_interval(0, 0) == (None, None)
    low, high = stats.wilson_interval(2, 3)
    assert low < 2 / 3 < high


def test_wilson_half_width_shrinks_with_n():
    assert stats.wilson_half_width(0) is None
    assert stats.wilson_half_width(30) > stats.wilson_half_width(300)


def test_power_arithmetic_moves_in_the_expected_direction():
    small = minimum_detectable_effect(10, sd=1.0)
    large = minimum_detectable_effect(100, sd=1.0)
    assert small is not None and large is not None
    assert small > large
    assert required_n(0.5, sd=1.0) is not None
    assert achieved_power(0.5, 100, sd=1.0) is not None
    assert minimum_detectable_effect(1) is None
