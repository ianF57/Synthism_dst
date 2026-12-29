"""Agent-fidelity metrics: distributions, consistency and collapse."""

from __future__ import annotations

import pytest

from synthsim.evaluation import fidelity


def test_categorical_comparison_reports_distance_and_variance():
    result = fidelity.compare_categorical(
        [10, 0, 0], [5, 3, 2], labels=["a", "b", "c"]
    )
    assert result["tv_distance"] == pytest.approx(0.5)
    assert result["js_divergence"] is not None
    # The mean is over the category scores (0, 1, 2), not over the raw counts.
    assert result["mean_synthetic"] == pytest.approx(0.0)
    assert result["mean_human"] == pytest.approx(0.7)
    assert result["variance_ratio"] == pytest.approx(0.0)
    assert result["labels"] == ["a", "b", "c"]


def test_numeric_comparison_and_variance_collapse():
    synthetic = [1, 1, 1, 1]
    human = [0, 1, 2, 3]
    result = fidelity.compare_numeric(synthetic, human)
    assert result["mean_difference"] == pytest.approx(-0.5)
    assert result["variance_ratio"] == pytest.approx(0.0)
    assert result["ks_statistic"] is not None
    assert result["wasserstein_1d"] is not None


def test_cronbach_consistency_and_persona_reliability():
    matrix = [[1, 1], [2, 2], [3, 3]]
    result = fidelity.cronbach_consistency(matrix)
    assert result["alpha"] == pytest.approx(1.0)
    reliability = fidelity.repeated_persona_reliability([[1, 1], [2, 2]])
    assert reliability["icc_1_1"] == pytest.approx(1.0)


def test_nearest_centroid_accuracy_separates_two_clear_clusters():
    rows = [
        {"stance": 2, "length": 3},
        {"stance": 2, "length": 4},
        {"stance": -2, "length": 30},
        {"stance": -2, "length": 31},
    ]
    result = fidelity.nearest_centroid_accuracy(rows, ["for", "for", "against", "against"])
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["chance"] == pytest.approx(0.5)


def test_distributional_collapse_reports_entropy_and_modal_share():
    result = fidelity.distributional_collapse(["a", "a", "a", "b"])
    assert result["modal_share"] == pytest.approx(0.75)
    assert result["entropy_bits"] == pytest.approx(0.811278, rel=1e-4)
    assert result["effective_categories"] == pytest.approx(1.7549, rel=1e-3)


def test_persona_swap_sensitivity_uses_noise_units():
    result = fidelity.persona_swap_sensitivity([0.5, 0.7, 0.6], 0.2)
    assert result["mean_delta"] == pytest.approx(0.6)
    assert result["effect_in_noise_units"] == pytest.approx(3.0)
    assert fidelity.persona_swap_sensitivity([1.0], None)["effect_in_noise_units"] is None
