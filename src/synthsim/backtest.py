"""BacktestHarness — pre-registered predictions with a SHA-256 commitment.

The protocol this enforces:

1. Predictions are written and **hashed before any outcome is entered**. The
   digest covers the ordered prediction list exhaustively, so editing,
   reordering, adding or deleting a prediction after the fact invalidates it.
2. Outcomes cannot be recorded for a run that has no commitment —
   :meth:`BacktestHarness.record_outcome` raises.
3. An outcome whose ``recorded_at`` precedes the commitment timestamp is
   refused. Outcomes are also not revised: a second outcome for the same
   ``prediction_id`` is refused, and an outcome is refused outright if the
   stored prediction set no longer reproduces its commitment.
4. Committed predictions are stored verbatim, so :meth:`verify` can re-derive
   the digest at any time and detect tampering. :meth:`attestation` additionally
   binds the run id and the commitment timestamp into a digest, so a changed
   ``committed_at`` is detectable rather than silent.

**The shipped fixture is fixture data.** ``fixtures/backtest_fixture.json``
contains three predictions and three outcomes that were written by hand to
exercise the code path. They are labelled ``is_fixture: true``, they describe
no real product, and their outcomes were not observed anywhere. Any accuracy
figure computed from them is a test of the machinery, not evidence about the
world. See docs/poc_results.md, criterion 5.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .models import BacktestRow, OutcomeRow
from .schemas import (
    BacktestCommitment,
    BacktestResult,
    Outcome,
    Prediction,
    commitment_hash,
)
from .validation import build_validation

log = logging.getLogger(__name__)

FIXTURE_CAVEAT = (
    "FIXTURE DATA: these predictions and outcomes were written by hand to "
    "exercise the backtest machinery. They are not real predictions about a "
    "real product and the outcomes were never observed. Any accuracy figure "
    "derived from them tests the code, not the model."
)

#: Tolerance for an outcome stamped slightly ahead of the recording clock.
#: Beyond this the timestamp is refused: an outcome cannot be dated into the
#: future to manufacture a comfortable ordering.
FUTURE_TOLERANCE = timedelta(minutes=5)

#: Attached to every evaluation. The ``accuracy`` field is a descriptive hit
#: rate over the committed predictions and is not a measure of predictive power.
ACCURACY_CAVEAT = (
    "The 'accuracy' field is a descriptive hit rate over the committed "
    "predictions. It is not a measure of predictive power, and it must not be "
    "reported as evidence that the simulation predicts anything."
)


class BacktestError(RuntimeError):
    pass


def _aware(dt: datetime) -> datetime:
    """Coerce a datetime to timezone-aware UTC.

    SQLite (used by the unit tests) returns naive datetimes even for
    ``DateTime(timezone=True)`` columns, while PostgreSQL returns aware ones.
    Normalising here keeps the pre-registration ordering comparison working
    identically on both backends instead of raising ``TypeError``.
    """
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class BacktestHarness:
    """Pre-registration and evaluation over a single run."""

    # ------------------------------------------------------------- commitment
    def commit(
        self,
        session: Session,
        run_id: str,
        predictions: list[Prediction],
        note: str | None = None,
        is_fixture: bool = False,
    ) -> BacktestCommitment:
        """Register predictions and store their SHA-256 commitment."""
        if not predictions:
            raise BacktestError("cannot commit an empty prediction set")

        ids = [p.prediction_id for p in predictions]
        if len(ids) != len(set(ids)):
            raise BacktestError("prediction_id values must be unique")

        existing = session.get(BacktestRow, run_id)
        if existing is not None:
            raise BacktestError(
                f"run {run_id} already has a commitment "
                f"({existing.commitment_sha256[:12]}…); predictions are pre-registered "
                f"once and cannot be revised"
            )

        digest = commitment_hash(predictions)
        committed_at = datetime.now(timezone.utc)

        row = BacktestRow(
            run_id=run_id,
            commitment_sha256=digest,
            prediction_count=len(predictions),
            committed_at=committed_at,
            note=note,
            predictions=[p.commitment_payload() for p in predictions],
            is_fixture=is_fixture,
        )
        session.add(row)
        session.flush()

        log.info("committed %d prediction(s) for run %s: %s", len(predictions), run_id, digest[:12])
        return BacktestCommitment(
            commitment_sha256=digest,
            prediction_count=len(predictions),
            committed_at=committed_at,
            note=note,
        )

    # ----------------------------------------------------------------- verify
    def verify(self, session: Session, run_id: str) -> bool:
        """Re-derive the digest from stored predictions. ``False`` means tampered."""
        row = session.get(BacktestRow, run_id)
        if row is None:
            raise BacktestError(f"no commitment for run {run_id}")
        stored = [Prediction(**payload) for payload in row.predictions]
        return commitment_hash(stored) == row.commitment_sha256

    # ------------------------------------------------------------ attestation
    def attestation(self, session: Session, run_id: str) -> dict:
        """Bind the run id and commitment timestamp into a digest.

        The commitment hash covers only the prediction payloads. That is enough
        to detect an edit to a prediction, but not an edit to ``committed_at``,
        which is the timestamp the ordering guarantee rests on. This digest
        covers both, so a shifted commitment timestamp no longer re-derives.
        It is computed on demand and is not stored, so it adds no schema.
        """
        row = session.get(BacktestRow, run_id)
        if row is None:
            raise BacktestError(f"no commitment for run {run_id}")
        stored = [Prediction(**payload) for payload in row.predictions]
        if commitment_hash(stored) != row.commitment_sha256:
            raise BacktestError(
                f"commitment for run {run_id} does not verify against the stored "
                "predictions; the attestation is void"
            )
        payload = {
            "run_id": run_id,
            "committed_at": _aware(row.committed_at).isoformat(),
            "commitment_sha256": row.commitment_sha256,
            "prediction_count": row.prediction_count,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return {"payload": payload, "sha256": hashlib.sha256(blob).hexdigest()}

    # --------------------------------------------------------------- outcomes
    def record_outcome(self, session: Session, run_id: str, outcome: Outcome) -> OutcomeRow:
        """Record an observed outcome. Requires a prior, intact commitment.

        Three refusals protect the ordering guarantee:

        * no commitment exists;
        * the stored prediction set no longer reproduces the commitment (a
          tampered commitment cannot be used to record anything);
        * ``recorded_at`` precedes ``committed_at``.

        Two further refusals protect the record from revision: a duplicate
        outcome for the same prediction is refused, and a timestamp beyond
        :data:`FUTURE_TOLERANCE` is refused. Outcomes are entered once.
        """
        row = session.get(BacktestRow, run_id)
        if row is None:
            raise BacktestError(
                f"cannot record an outcome for run {run_id}: no commitment exists. "
                "Predictions must be pre-registered before outcomes are entered."
            )
        known = {p["prediction_id"] for p in row.predictions}
        if outcome.prediction_id not in known:
            raise BacktestError(
                f"prediction_id {outcome.prediction_id!r} is not in the committed set"
            )

        stored = [Prediction(**payload) for payload in row.predictions]
        if commitment_hash(stored) != row.commitment_sha256:
            raise BacktestError(
                f"commitment for run {run_id} does not verify against the stored "
                "predictions; outcomes cannot be recorded against a tampered "
                "prediction set"
            )

        # The outcome must observe the metric that was committed to. Without
        # this, an outcome for a different metric was accepted and then scored
        # as if it were the committed one: a prediction of "price mentions will
        # rise" could be marked correct by an observation of "mean polarity".
        committed_prediction = next(
            (p for p in stored if p.prediction_id == outcome.prediction_id), None
        )
        if (
            committed_prediction is not None
            and outcome.metric != committed_prediction.metric
        ):
            raise BacktestError(
                f"outcome metric {outcome.metric!r} does not match the committed "
                f"metric {committed_prediction.metric!r} for prediction "
                f"{outcome.prediction_id!r}"
            )

        existing = session.execute(
            select(OutcomeRow).where(
                OutcomeRow.run_id == run_id,
                OutcomeRow.prediction_id == outcome.prediction_id,
            )
        ).scalars().first()
        if existing is not None:
            raise BacktestError(
                f"an outcome for prediction {outcome.prediction_id!r} on run "
                f"{run_id} is already recorded; outcomes are entered once and "
                "are not revised"
            )

        recorded_at = _aware(outcome.recorded_at or datetime.now(timezone.utc))
        if recorded_at > datetime.now(timezone.utc) + FUTURE_TOLERANCE:
            raise BacktestError(
                "outcome recorded_at is in the future; an outcome cannot be "
                "dated ahead of its entry"
            )
        if recorded_at < _aware(row.committed_at):
            raise BacktestError(
                "outcome recorded_at precedes committed_at; outcomes cannot be "
                "back-dated before pre-registration"
            )

        orm = OutcomeRow(
            run_id=run_id,
            prediction_id=outcome.prediction_id,
            metric=outcome.metric,
            observed_value=outcome.observed_value,
            observed_direction=outcome.observed_direction,
            source=outcome.source,
            recorded_at=recorded_at,
        )
        session.add(orm)
        try:
            session.flush()
        except IntegrityError as exc:
            # The other side of the concurrent-duplicate race. The unique
            # constraint fired, so the message is the same one the pre-check
            # gives rather than a raw database error.
            raise BacktestError(
                f"an outcome for prediction {outcome.prediction_id!r} on run "
                f"{run_id} is already recorded; outcomes are entered once and "
                "are not revised"
            ) from exc
        return orm

    # --------------------------------------------------------------- evaluate
    def evaluate(self, session: Session, run_id: str) -> BacktestResult:
        row = session.get(BacktestRow, run_id)
        if row is None:
            raise BacktestError(f"no commitment for run {run_id}")

        stored = [Prediction(**payload) for payload in row.predictions]
        tampered = commitment_hash(stored) != row.commitment_sha256

        outcomes = session.execute(
            select(OutcomeRow).where(OutcomeRow.run_id == run_id)
        ).scalars().all()
        by_id = {o.prediction_id: o for o in outcomes}

        details: list[dict] = []
        matched = 0
        correct = 0
        scored: list[tuple[Prediction, Outcome]] = []
        for prediction in stored:
            outcome = by_id.get(prediction.prediction_id)
            if outcome is None:
                details.append(
                    {
                        "prediction_id": prediction.prediction_id,
                        "status": "no_outcome",
                        "metric": prediction.metric,
                        "expected_direction": prediction.expected_direction,
                        "expected_value": prediction.expected_value,
                    }
                )
                continue
            matched += 1
            hit = (
                outcome.observed_direction is not None
                and outcome.observed_direction == prediction.expected_direction
            )
            correct += int(hit)
            scored.append(
                (
                    prediction,
                    Outcome(
                        prediction_id=outcome.prediction_id,
                        metric=outcome.metric,
                        observed_value=outcome.observed_value,
                        observed_direction=outcome.observed_direction,  # type: ignore[arg-type]
                        source=outcome.source,
                        recorded_at=outcome.recorded_at,
                    ),
                )
            )
            details.append(
                {
                    "prediction_id": prediction.prediction_id,
                    "status": "compared",
                    "metric": prediction.metric,
                    "expected_direction": prediction.expected_direction,
                    "observed_direction": outcome.observed_direction,
                    "expected_value": prediction.expected_value,
                    "observed_value": outcome.observed_value,
                    "correct": hit,
                }
            )

        validation = build_validation(scored, is_fixture=row.is_fixture)
        # The validation view already carries the same non-claim; de-duplicate
        # rather than printing two versions of it.
        caveats: list[str] = list(
            dict.fromkeys([ACCURACY_CAVEAT, *validation.caveats])
        )
        if tampered:
            caveats.append(
                "The stored predictions do NOT reproduce the committed digest. "
                "Treat every figure here as void."
            )

        return BacktestResult(
            commitment=BacktestCommitment(
                commitment_sha256=row.commitment_sha256,
                prediction_count=row.prediction_count,
                committed_at=_aware(row.committed_at),
                note=row.note,
            ),
            prediction_count=len(stored),
            outcome_count=len(outcomes),
            matched=matched,
            correct_direction=correct,
            accuracy=(correct / matched) if matched else None,
            validation=validation,
            tampered=tampered,
            is_fixture=row.is_fixture,
            details=details,
            caveats=caveats,
        )


def load_fixture_predictions(path: str | Path) -> tuple[list[Prediction], list[Outcome], bool]:
    """Load a fixture file of pre-registered predictions and labelled outcomes.

    Returns ``(predictions, outcomes, is_fixture)``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    predictions = [Prediction(**p) for p in payload["predictions"]]
    # Outcomes carry no timestamp here: the harness stamps them when they are
    # actually recorded, which is what makes the pre-registration ordering
    # check meaningful. Fixture outcomes declare only what was "observed".
    outcomes = [Outcome(**o) for o in payload.get("outcomes", [])]
    is_fixture = bool(payload.get("is_fixture", False))
    if is_fixture:
        log.warning("loaded FIXTURE backtest data from %s — not real outcomes", path)
    return predictions, outcomes, is_fixture
