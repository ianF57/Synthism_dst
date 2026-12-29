"""Validation scoring: intervals, proper scores, calibration, baselines, floors."""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from synthsim.backtest import BacktestHarness
from synthsim.models import BacktestRow, Run
from synthsim.schemas import (
    DirectionProbabilities,
    Outcome,
    Prediction,
    commitment_hash,
)
from synthsim.validation import (
    MIN_DISPLAY_N,
    brier_multiclass,
    build_scorecard,
    build_validation,
    calibration_bins,
    expected_calibration_error,
    log_loss_multiclass,
    mean_absolute_error,
    root_mean_squared_error,
    spearman,
    wilson_interval,
)


# --------------------------------------------------------------------------- #
# Elementary statistics
# --------------------------------------------------------------------------- #


def test_wilson_interval_stays_inside_the_unit_interval():
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert 0.25 < high < 0.30

    low, high = wilson_interval(10, 10)
    assert 0.70 < low < 0.73
    assert high == pytest.approx(1.0)

    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_brier_uniform_and_perfect_forecasts():
    uniform = DirectionProbabilities(up=1 / 3, down=1 / 3, flat=1 / 3)
    assert brier_multiclass([uniform], ["up"]) == pytest.approx(2 / 3)

    perfect = DirectionProbabilities(up=1.0, down=0.0, flat=0.0)
    assert brier_multiclass([perfect], ["up"]) == pytest.approx(0.0)
    assert brier_multiclass([perfect], ["down"]) == pytest.approx(2.0)


def test_log_loss_uniform_and_confident_wrong():
    uniform = DirectionProbabilities(up=1 / 3, down=1 / 3, flat=1 / 3)
    assert log_loss_multiclass([uniform], ["up"]) == pytest.approx(math.log(3))

    wrong = DirectionProbabilities(up=1.0, down=0.0, flat=0.0)
    assert log_loss_multiclass([wrong], ["down"]) > 20.0


def test_ece_and_bins_are_reported_together():
    probabilities = [
        DirectionProbabilities(up=0.6, down=0.3, flat=0.1),
        DirectionProbabilities(up=0.2, down=0.7, flat=0.1),
    ]
    observed = ["up", "down"]
    bins = calibration_bins(probabilities, observed, bins=5)
    assert len(bins) == 5
    assert sum(bin.n for bin in bins) == 2
    # Both predictions are correct, with mean confidence 0.65.
    assert expected_calibration_error(probabilities, observed, bins=5) == pytest.approx(
        0.35
    )


def test_spearman_with_ties_and_constants():
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    # Average ranks for ties.
    assert spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(0.8660254037844387)
    # Undefined, not zero: fewer than three pairs or a constant side.
    assert spearman([1, 2], [1, 2]) is None
    assert spearman([1, 1, 1], [1, 2, 3]) is None


def test_mae_and_rmse():
    pairs = [(0.2, 0.3), (1.0, 0.9)]
    assert mean_absolute_error(pairs) == pytest.approx(0.1)
    assert root_mean_squared_error(pairs) == pytest.approx(0.1)


# --------------------------------------------------------------------------- #
# Building the report
# --------------------------------------------------------------------------- #


def _probabilistic_predictions() -> list[Prediction]:
    return [
        Prediction(
            prediction_id="P1",
            statement="Price mentions rise",
            metric="price_mention_share",
            expected_direction="up",
            expected_value=0.3,
            probabilities=DirectionProbabilities(up=0.6, down=0.3, flat=0.1),
        ),
        Prediction(
            prediction_id="P2",
            statement="Sentiment falls",
            metric="mean_polarity",
            expected_direction="down",
            probabilities=DirectionProbabilities(up=0.2, down=0.7, flat=0.1),
        ),
        Prediction(
            prediction_id="P3",
            statement="Raw turns fall",
            metric="raw_turn_count",
            expected_direction="down",
            expected_value=1.0,
        ),
    ]


def _outcomes() -> dict[str, Outcome]:
    return {
        "P1": Outcome(
            prediction_id="P1",
            metric="price_mention_share",
            observed_value=0.4,
            observed_direction="up",
        ),
        "P2": Outcome(
            prediction_id="P2",
            metric="mean_polarity",
            observed_value=-0.2,
            observed_direction="down",
        ),
        "P3": Outcome(
            prediction_id="P3",
            metric="raw_turn_count",
            observed_value=2.0,
            observed_direction="up",
        ),
    }


def test_report_scores_direction_probabilities_and_baselines():
    predictions = _probabilistic_predictions()
    outcomes = _outcomes()
    pairs = [(p, outcomes[p.prediction_id]) for p in predictions]

    report = build_validation(pairs)

    assert report.status == "insufficient"
    assert report.matched == 3
    assert report.display_floor == MIN_DISPLAY_N
    assert report.direction_n == 3
    assert report.direction_hits == 2
    assert report.direction_accuracy == pytest.approx(2 / 3)
    assert report.direction_ci_low is not None
    assert report.direction_ci_high is not None

    # P1 scores 0.26 and P2 scores 0.14; P3 committed no probabilities.
    assert report.brier_score == pytest.approx(0.2)
    assert report.log_loss is not None
    # Outcomes: up, down, up -> majority up at 2/3; accuracy is the same, so
    # the skill score is zero. That is the honest reading of this toy set.
    assert report.majority_direction == "up"
    assert report.majority_baseline_accuracy == pytest.approx(2 / 3)
    assert report.accuracy_skill == pytest.approx(0.0)
    assert report.brier_skill is not None

    assert report.value_pairs == 2
    # Two different metrics: MAE is not pooled.
    assert report.value_mae is None
    assert {score.metric for score in report.per_metric} == {
        "price_mention_share",
        "mean_polarity",
        "raw_turn_count",
    }
    assert any("below the" in caveat for caveat in report.caveats)
    assert any("not an accuracy claim" in caveat for caveat in report.caveats)


def test_no_outcomes_is_a_state_not_a_zero():
    predictions = _probabilistic_predictions()
    report = build_validation([], is_fixture=False)
    assert report.status == "no_outcomes"
    assert report.matched == 0
    assert report.direction_accuracy is None
    assert report.brier_score is None
    assert any("No outcomes" in caveat for caveat in report.caveats)


def test_probability_and_value_scores_per_metric_are_separate():
    predictions = [
        Prediction(
            prediction_id="A",
            statement="A",
            metric="share",
            expected_direction="up",
            expected_value=0.2,
            probabilities=DirectionProbabilities(up=0.9, down=0.05, flat=0.05),
        ),
        Prediction(
            prediction_id="B",
            statement="B",
            metric="share",
            expected_direction="down",
            expected_value=0.4,
            probabilities=DirectionProbabilities(up=0.1, down=0.8, flat=0.1),
        ),
        Prediction(
            prediction_id="C",
            statement="C",
            metric="count",
            expected_direction="flat",
            expected_value=2.0,
        ),
    ]
    outcomes = {
        "A": Outcome(
            prediction_id="A", metric="share", observed_value=0.3, observed_direction="up"
        ),
        "B": Outcome(
            prediction_id="B", metric="share", observed_value=0.5, observed_direction="up"
        ),
        "C": Outcome(
            prediction_id="C", metric="count", observed_value=2.1, observed_direction="flat"
        ),
    }
    report = build_validation([(p, outcomes[p.prediction_id]) for p in predictions])
    by_metric = {score.metric: score for score in report.per_metric}
    assert by_metric["share"].direction_n == 2
    assert by_metric["share"].direction_accuracy == pytest.approx(0.5)
    assert by_metric["share"].value_mae == pytest.approx(0.1)
    assert by_metric["count"].value_mae == pytest.approx(0.1)
    assert any("more than one metric" in caveat for caveat in report.caveats)


# --------------------------------------------------------------------------- #
# Commitment compatibility and the harness
# --------------------------------------------------------------------------- #


def test_old_commitment_payload_still_hashes_the_same():
    """A row written before probabilities existed must not read as tampered."""
    old_payload = [
        {
            "prediction_id": "OLD-1",
            "statement": "Written before probabilistic predictions",
            "metric": "share",
            "expected_direction": "up",
            "expected_value": None,
        }
    ]
    blob = json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode()
    expected = hashlib.sha256(blob).hexdigest()

    parsed = [Prediction(**payload) for payload in old_payload]
    assert commitment_hash(parsed) == expected


def test_new_commitment_binds_probabilities():
    base = Prediction(
        prediction_id="P",
        statement="S",
        metric="m",
        expected_direction="up",
        probabilities=DirectionProbabilities(up=0.6, down=0.3, flat=0.1),
    )
    other = base.model_copy(
        update={
            "probabilities": DirectionProbabilities(up=0.5, down=0.4, flat=0.1)
        }
    )
    assert commitment_hash([base]) != commitment_hash([other])


@pytest.fixture
def owned_run(session):
    session.add(
        Run(
            run_id="run_score",
            status="succeeded",
            seed=1,
            engine_name="reference",
            engine_commit="abc",
            provider="stub",
            model_id="stub-1",
            parameters={},
            persona_count=1,
            round_count=1,
            search_mode="off",
            config_hash="h",
            spec={},
        )
    )
    session.commit()
    return "run_score"


def test_harness_evaluate_returns_the_validation_view(session, owned_run):
    harness = BacktestHarness()
    harness.commit(session, owned_run, _probabilistic_predictions())
    session.commit()

    for outcome in _outcomes().values():
        harness.record_outcome(session, owned_run, outcome)
    session.commit()

    result = harness.evaluate(session, owned_run)
    assert result.validation is not None
    assert result.validation.matched == 3
    assert result.validation.direction_accuracy == pytest.approx(2 / 3)
    assert result.validation.brier_score == pytest.approx(0.2)
    assert result.accuracy == pytest.approx(2 / 3)


def test_scorecard_excludes_fixtures_and_pools_owned_runs(session, owned_run):
    harness = BacktestHarness()
    harness.commit(session, owned_run, _probabilistic_predictions())
    session.commit()
    for outcome in _outcomes().values():
        harness.record_outcome(session, owned_run, outcome)
    session.commit()

    # A second, fixture commitment must be counted and left out.
    session.add(
        Run(
            run_id="run_fixture",
            status="succeeded",
            seed=2,
            engine_name="reference",
            engine_commit="abc",
            provider="stub",
            model_id="stub-1",
            parameters={},
            persona_count=1,
            round_count=1,
            search_mode="off",
            config_hash="h",
            spec={},
        )
    )
    session.commit()
    harness.commit(
        session,
        "run_fixture",
        [Prediction(
            prediction_id="F",
            statement="fixture",
            metric="m",
            expected_direction="up",
        )],
        is_fixture=True,
    )
    session.commit()

    card = build_scorecard(session)
    assert card.runs == 1
    assert card.predictions == 3
    assert card.outcomes == 3
    assert card.fixtures_excluded == 1
    assert card.validation.matched == 3
    assert any("fixture" in caveat.lower() for caveat in card.validation.caveats)
    assert any("pools predictions" in caveat for caveat in card.validation.caveats)

    with_fixtures = build_scorecard(session, include_fixtures=True)
    assert with_fixtures.fixtures_excluded == 0
    assert with_fixtures.runs == 2
    assert any("FIXTURE DATA" in caveat for caveat in with_fixtures.validation.caveats)
