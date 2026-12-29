"""Backtest commitment: SHA-256 pre-registration, tamper detection, ordering."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from synthsim.backtest import BacktestError, BacktestHarness, load_fixture_predictions
from synthsim.models import Run
from synthsim.schemas import Outcome, Prediction, commitment_hash


@pytest.fixture
def run_row(session):
    session.add(
        Run(
            run_id="run_bt",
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
    return "run_bt"


def _predictions():
    return [
        Prediction(
            prediction_id="P1",
            statement="Mentions of price will rise",
            metric="price_mention_share",
            expected_direction="up",
            expected_value=0.3,
        ),
        Prediction(
            prediction_id="P2",
            statement="Overall sentiment will stay flat",
            metric="mean_polarity",
            expected_direction="flat",
        ),
    ]


def test_commitment_is_sha256_and_deterministic():
    preds = _predictions()
    digest = commitment_hash(preds)
    assert len(digest) == 64
    assert digest == commitment_hash(preds)
    assert all(c in "0123456789abcdef" for c in digest)


def test_commit_then_verify(session, run_row):
    harness = BacktestHarness()
    commitment = harness.commit(session, run_row, _predictions())
    session.commit()

    assert commitment.prediction_count == 2
    assert commitment.commitment_sha256 == commitment_hash(_predictions())
    assert harness.verify(session, run_row) is True


def test_reordering_or_editing_breaks_verification(session, run_row):
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    from synthsim.models import BacktestRow

    row = session.get(BacktestRow, run_row)

    # Edit a stored prediction in place, as a tamperer would.
    row.predictions[0]["expected_direction"] = "down"
    session.flush()
    assert harness.verify(session, run_row) is False

    result = harness.evaluate(session, run_row)
    assert result.tampered is True
    assert any("void" in c.lower() for c in result.caveats)


def test_cannot_record_outcome_without_commitment(session, run_row):
    harness = BacktestHarness()
    with pytest.raises(BacktestError, match="no commitment"):
        harness.record_outcome(
            session,
            run_row,
            Outcome(prediction_id="P1", metric="price_mention_share", observed_direction="up"),
        )


def test_outcome_cannot_predate_commitment(session, run_row):
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    too_early = datetime.now(timezone.utc) - timedelta(days=1)
    with pytest.raises(BacktestError, match="precedes committed_at"):
        harness.record_outcome(
            session,
            run_row,
            Outcome(
                prediction_id="P1",
                metric="price_mention_share",
                observed_direction="up",
                recorded_at=too_early,
            ),
        )


def test_commitment_cannot_be_revised(session, run_row):
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()
    with pytest.raises(BacktestError, match="already has a commitment"):
        harness.commit(session, run_row, _predictions())


def test_evaluate_with_outcomes(session, run_row):
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    harness.record_outcome(
        session, run_row,
        Outcome(prediction_id="P1", metric="price_mention_share",
                observed_direction="up", observed_value=0.41, source="unit-test"),
    )
    harness.record_outcome(
        session, run_row,
        Outcome(prediction_id="P2", metric="mean_polarity",
                observed_direction="up", source="unit-test"),
    )
    session.commit()

    result = harness.evaluate(session, run_row)
    assert result.prediction_count == 2
    assert result.outcome_count == 2
    assert result.matched == 2
    assert result.correct_direction == 1  # P2 predicted flat, observed up
    assert result.accuracy == pytest.approx(0.5)
    assert result.tampered is False


def test_fixture_is_labelled_and_carries_a_caveat(session, run_row):
    from pathlib import Path

    fixture_path = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "backtest_fixture.json"
    preds, outcomes, is_fixture = load_fixture_predictions(str(fixture_path))
    assert is_fixture is True
    assert len(preds) == 3, "the POC ships a 3-item fixture"

    harness = BacktestHarness()
    harness.commit(session, run_row, preds, note="fixture", is_fixture=True)
    session.commit()
    for outcome in outcomes:
        harness.record_outcome(session, run_row, outcome)
    session.commit()

    result = harness.evaluate(session, run_row)
    assert result.is_fixture is True
    assert any("FIXTURE DATA" in c for c in result.caveats)
    assert result.matched == 3


def test_fixture_file_declares_itself_as_fixture():
    import json

    from pathlib import Path

    fixture_path = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "backtest_fixture.json"
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert payload["is_fixture"] is True
    assert payload.get("note"), "fixture must carry an explaining note"
    assert len(payload["predictions"]) == 3


# --------------------------------------------------------------------------- #
# The ordering guarantee, beyond the happy path
# --------------------------------------------------------------------------- #


def test_outcome_refused_when_commitment_does_not_verify(session, run_row):
    """A tampered prediction set cannot be used to record an outcome."""
    from synthsim.models import BacktestRow

    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    row = session.get(BacktestRow, run_row)
    row.predictions[0]["expected_direction"] = "down"
    session.flush()

    with pytest.raises(BacktestError, match="tampered"):
        harness.record_outcome(
            session,
            run_row,
            Outcome(prediction_id="P1", metric="price_mention_share", observed_direction="up"),
        )


def test_second_outcome_for_same_prediction_is_refused(session, run_row):
    """Outcomes are entered once. A second value would be a silent revision."""
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    harness.record_outcome(
        session,
        run_row,
        Outcome(prediction_id="P1", metric="price_mention_share", observed_direction="up"),
    )
    session.commit()

    with pytest.raises(BacktestError, match="entered once"):
        harness.record_outcome(
            session,
            run_row,
            Outcome(prediction_id="P1", metric="price_mention_share", observed_direction="down"),
        )


def test_outcome_cannot_be_future_dated(session, run_row):
    """A timestamp cannot be pushed forward to manufacture a safe ordering."""
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    with pytest.raises(BacktestError, match="future"):
        harness.record_outcome(
            session,
            run_row,
            Outcome(
                prediction_id="P1",
                metric="price_mention_share",
                observed_direction="up",
                recorded_at=datetime.now(timezone.utc) + timedelta(days=1),
            ),
        )


def test_attestation_binds_timestamp_and_run_id(session, run_row):
    """The attestation digest changes if the commitment timestamp is moved."""
    from synthsim.models import BacktestRow

    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    first = harness.attestation(session, run_row)
    assert len(first["sha256"]) == 64
    assert first["payload"]["run_id"] == run_row
    assert first == harness.attestation(session, run_row)

    row = session.get(BacktestRow, run_row)
    row.committed_at = row.committed_at - timedelta(seconds=1)
    session.flush()

    second = harness.attestation(session, run_row)
    assert second["sha256"] != first["sha256"], (
        "a moved commitment timestamp must not re-derive the same attestation"
    )


def test_attestation_refuses_tampered_commitment(session, run_row):
    from synthsim.models import BacktestRow

    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    row = session.get(BacktestRow, run_row)
    row.predictions[0]["statement"] = "edited after commitment"
    session.flush()

    with pytest.raises(BacktestError, match="void"):
        harness.attestation(session, run_row)


def test_outcome_must_observe_the_committed_metric(session, run_row):
    """An outcome for a different metric cannot stand in for the commitment.

    The commitment names both the statement and the metric. Accepting an
    observation of another metric and then scoring it against the committed
    direction would report a hit for something that was never observed.
    """
    harness = BacktestHarness()
    harness.commit(session, run_row, _predictions())
    session.commit()

    with pytest.raises(BacktestError, match="committed metric"):
        harness.record_outcome(
            session,
            run_row,
            Outcome(
                prediction_id="P1",
                metric="mean_polarity",
                observed_direction="up",
            ),
        )
