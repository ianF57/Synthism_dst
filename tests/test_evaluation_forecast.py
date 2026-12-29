"""Forecast comparison and planning."""

from __future__ import annotations

import pytest

from synthsim.evaluation import forecast
from synthsim.schemas import DirectionProbabilities, Outcome, Prediction


def pair(
    index: int,
    expected: str,
    observed: str,
    *,
    prob: float,
    prefix: str = "p",
) -> tuple[Prediction, Outcome]:
    prediction = Prediction(
        prediction_id=f"{prefix}{index}",
        statement=f"prediction {index}",
        metric="conversion",
        expected_direction=expected,
        probabilities=DirectionProbabilities(
            up=prob if expected == "up" else (1 - prob) / 2,
            down=prob if expected == "down" else (1 - prob) / 2,
            flat=prob if expected == "flat" else (1 - prob) / 2,
        ),
    )
    return prediction, Outcome(
        prediction_id=prediction.prediction_id,
        metric="conversion",
        observed_direction=observed,
        source="test",
    )


def test_compare_forecasts_reports_both_scores_and_deltas():
    panel = [
        pair(1, "up", "up", prob=0.8),
        pair(2, "down", "down", prob=0.8),
        pair(3, "flat", "flat", prob=0.8),
    ]
    baseline = [
        pair(1, "down", "up", prob=0.4, prefix="b"),
        pair(2, "up", "down", prob=0.4, prefix="b"),
        pair(3, "up", "flat", prob=0.4, prefix="b"),
    ]
    result = forecast.compare_forecasts(panel, baseline)
    assert result["n_panel"] == 3
    assert result["n_baseline"] == 3
    assert result["panel"]["direction_accuracy"] == 1.0
    assert result["baseline"]["direction_accuracy"] == 0.0
    assert result["accuracy_delta"] == pytest.approx(1.0)
    assert result["brier_skill_vs_baseline"] > 0
    assert result["panel"]["status"] == "insufficient"


def test_planning_summary_reports_an_mde_and_half_width():
    result = forecast.planning_summary(100)
    assert result["n_outcomes"] == 100
    assert result["minimum_detectable_effect"] is not None
    assert result["wilson_half_width_at_half"] is not None
    assert forecast.planning_summary(0)["minimum_detectable_effect"] is None
