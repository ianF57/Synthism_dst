"""Scoring pre-registered predictions against recorded outcomes.

This module exists because the backtest harness could answer only one question:
*of the predictions with an outcome, how many had the right direction?* That is
a hit count, not an accuracy metric. It has no interval, no baseline, no
calibration, no handling of point predictions and no floor below which a number
should not be shown.

Everything here is still **descriptive**. A score over a handful of
self-selected outcomes is not an estimate of how well the product predicts, and
nothing in this module changes the package's standing claim: the output is
synthetic and unvalidated. The report therefore carries its sample size and its
caveats beside every figure, and refuses to call a score "validated" at any n.

The methods are the standard forecast-verification ones:

* **Direction hit rate** over ``up``/``down``/``flat``, with a Wilson score
  interval (Wilson, 1927) rather than a normal approximation, because at the
  sample sizes this product actually has the normal interval is badly behaved
  near 0 and 1.
* **Multi-class Brier score** and **log loss** when a committed prediction
  carries probabilities. Both are strictly proper scoring rules (Brier, 1950;
  Gneiting & Raftery, 2007): they reward an honest probability, not a confident
  one.
* **Expected Calibration Error** with equal-width confidence bins and a
  reliability table (Naeini et al., 2015; Guo et al., 2017). ECE is a diagnostic,
  not a proper score; it is reported only with the bins that produced it.
* **MAE / RMSE** and **Spearman's rho** for point predictions, the latter only
  when there are at least three pairs and both sides vary.
* **Baselines and skill scores.** A hit rate alone is unreadable: 70% is good
  against 50% and useless against a 70% base rate. The report includes the
  majority-direction baseline, a uniform baseline for Brier, and the skill score
  against the majority/climatology baseline (Murphy, 1988).

The sample floor is a **display** rule, not a statistical guarantee. At fewer
than :data:`MIN_DISPLAY_N` matched outcomes the report says ``insufficient`` and
still prints the figures, because hiding them would make the tool feel more
certain than it is; the caveat says plainly that they are machinery, not
evidence.

No real outcome is loaded by this module. It scores whatever the caller has
recorded through :class:`synthsim.backtest.BacktestHarness`, whose
pre-registration ordering guarantee is what makes the comparison meaningful.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import BacktestRow, OutcomeRow, Run
from .schemas import (
    CalibrationBin,
    DirectionProbabilities,
    MetricScore,
    Outcome,
    Prediction,
    Scorecard,
    ValidationReport,
    commitment_hash,
)

#: Below this many matched outcomes a score is labelled ``insufficient``. This
#: is a reporting convention chosen so a 2/3 fixture is never mistaken for a
#: result; it is not a claim that 30 outcomes establish anything.
MIN_DISPLAY_N = 30

#: Fixed seed for the bootstrap interval on the Brier score. A deterministic
#: interval is reproducible from the trace, which is the same discipline the
#: rest of the product applies to its numbers.
BOOTSTRAP_SEED = 20261019
BOOTSTRAP_ITERATIONS = 2000

#: Probability clipping for log loss. A committed probability of exactly 0 for
#: the observed class is possible and would otherwise be an infinite loss; the
#: clip is stated here so the number is reproducible.
LOG_LOSS_EPS = 1e-12

DIRECTION_ORDER = ("up", "down", "flat")

VALIDATION_CAVEAT = (
    "These are descriptive scores over the matched outcomes below. They are not "
    "an accuracy claim about the product and do not establish predictive power. "
    "A score is only meaningful against a representative sample of outcomes "
    "recorded after pre-registration; the cases here are not such a sample."
)

POOLING_CAVEAT = (
    "This scorecard pools predictions across runs. Different runs may use "
    "different panels, models, seeds and dates, so the pooled figures describe "
    "this collection of runs, not one validated setup."
)


# --------------------------------------------------------------------------- #
# Elementary statistics
# --------------------------------------------------------------------------- #


def wilson_interval(
    successes: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns ``(none, none)`` for ``n == 0``. The interval is computed on the
    observed proportion, not on a normal approximation, so it stays inside
    ``[0, 1]`` and does not collapse to zero width at 0/0 or 10/10.
    """
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _one_hot(direction: str) -> dict[str, float]:
    return {key: 1.0 if key == direction else 0.0 for key in DIRECTION_ORDER}


def brier_multiclass(
    probabilities: Sequence[DirectionProbabilities], observed: Sequence[str]
) -> float | None:
    """Mean multi-class Brier score, ``mean(sum_k (p_k - y_k)^2)``.

    Range ``[0, 2]``. Lower is better; a uniform forecast scores ``2/3``.
    """
    if not probabilities or len(probabilities) != len(observed):
        return None
    total = 0.0
    for probability, direction in zip(probabilities, observed):
        target = _one_hot(direction)
        for key in DIRECTION_ORDER:
            total += (getattr(probability, key) - target[key]) ** 2
    return total / len(probabilities)


def log_loss_multiclass(
    probabilities: Sequence[DirectionProbabilities], observed: Sequence[str]
) -> float | None:
    """Mean negative log probability of the observed class. Lower is better."""
    if not probabilities or len(probabilities) != len(observed):
        return None
    total = 0.0
    for probability, direction in zip(probabilities, observed):
        p = max(LOG_LOSS_EPS, min(1.0, getattr(probability, direction)))
        total -= math.log(p)
    return total / len(probabilities)


def calibration_bins(
    probabilities: Sequence[DirectionProbabilities],
    observed: Sequence[str],
    bins: int = 5,
) -> list[CalibrationBin]:
    """Equal-width confidence bins for a reliability table.

    Confidence is the largest of the three probabilities; a prediction is
    correct when the most likely direction is the observed one. Empty bins are
    returned with ``n=0`` and null means so the table shows where the mass is.
    """
    edges = [i / bins for i in range(bins + 1)]
    members: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for probability, direction in zip(probabilities, observed):
        confidence = max(
            probability.up, probability.down, probability.flat
        )
        predicted = max(
            DIRECTION_ORDER,
            key=lambda key: getattr(probability, key),
        )
        index = min(bins - 1, max(0, int(confidence * bins)))
        if confidence == 1.0:
            index = bins - 1
        members[index].append((confidence, predicted == direction))

    result: list[CalibrationBin] = []
    for index, pairs in enumerate(members):
        if pairs:
            mean_confidence = sum(p[0] for p in pairs) / len(pairs)
            accuracy = sum(1 for p in pairs if p[1]) / len(pairs)
        else:
            mean_confidence = None
            accuracy = None
        result.append(
            CalibrationBin(
                lower=edges[index],
                upper=edges[index + 1],
                n=len(pairs),
                mean_confidence=mean_confidence,
                accuracy=accuracy,
            )
        )
    return result


def expected_calibration_error(
    probabilities: Sequence[DirectionProbabilities],
    observed: Sequence[str],
    bins: int = 5,
) -> float | None:
    """ECE: the count-weighted gap between confidence and accuracy.

    ``ECE = sum_b (n_b / N) * |accuracy_b - confidence_b|``. It is a
    diagnostic; unlike Brier and log loss it is not a proper scoring rule, and
    it depends on the bin count. The bins that produced it are always returned
    with it.
    """
    if not probabilities or len(probabilities) != len(observed):
        return None
    table = calibration_bins(probabilities, observed, bins=bins)
    total = 0.0
    n = len(observed)
    for row in table:
        if row.n and row.mean_confidence is not None and row.accuracy is not None:
            total += (row.n / n) * abs(row.accuracy - row.mean_confidence)
    return total


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Ranks 1..n with ties receiving the mean of the positions they occupy."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        rank = (position + 1 + end) / 2.0
        for i in range(position, end):
            ranks[order[i]] = rank
        position = end
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman's rank correlation with average ranks for ties.

    ``None`` when there are fewer than three pairs or either side is constant:
    a rank correlation of a constant is undefined, and returning 0.0 would look
    like measured independence.
    """
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    if len(set(rx)) < 2 or len(set(ry)) < 2:
        return None
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(rx, ry))
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in rx)
        * sum((y - mean_y) ** 2 for y in ry)
    )
    if denominator == 0.0:
        return None
    return numerator / denominator


def mean_absolute_error(pairs: Sequence[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return sum(abs(predicted - observed) for predicted, observed in pairs) / len(pairs)


def root_mean_squared_error(pairs: Sequence[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return math.sqrt(
        sum((predicted - observed) ** 2 for predicted, observed in pairs)
        / len(pairs)
    )


def _bootstrap_brier_ci(
    probabilities: Sequence[DirectionProbabilities],
    observed: Sequence[str],
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval for the Brier score.

    Deterministic for a fixed input: the RNG is seeded from
    :data:`BOOTSTRAP_SEED`, so the interval can be recomputed from the trace.
    """
    if len(probabilities) < 2 or len(probabilities) != len(observed):
        return None
    rng = random.Random(seed)
    n = len(probabilities)
    estimates: list[float] = []
    for _ in range(iterations):
        indices = [rng.randrange(n) for _ in range(n)]
        sampled_p = [probabilities[i] for i in indices]
        sampled_y = [observed[i] for i in indices]
        value = brier_multiclass(sampled_p, sampled_y)
        if value is not None:
            estimates.append(value)
    if not estimates:
        return None
    estimates.sort()
    low = estimates[int(0.025 * (len(estimates) - 1))]
    high = estimates[int(0.975 * (len(estimates) - 1))]
    return (low, high)


# --------------------------------------------------------------------------- #
# Building a report
# --------------------------------------------------------------------------- #


def _metric_score(metric: str, pairs: list[tuple[Prediction, Outcome]]) -> MetricScore:
    direction_pairs = [
        (p, o) for p, o in pairs if o.observed_direction is not None
    ]
    hits = sum(
        1
        for p, o in direction_pairs
        if o.observed_direction == p.expected_direction
    )
    n_direction = len(direction_pairs)
    low, high = wilson_interval(hits, n_direction) if n_direction else (None, None)

    probability_pairs = [
        (p, o)
        for p, o in direction_pairs
        if p.probabilities is not None
    ]
    probabilities = [p.probabilities for p, _ in probability_pairs]  # type: ignore[misc]
    observed_directions = [o.observed_direction for _, o in probability_pairs]  # type: ignore[misc]
    brier = brier_multiclass(probabilities, observed_directions)
    loss = log_loss_multiclass(probabilities, observed_directions)

    value_pairs = [
        (p.expected_value, o.observed_value)
        for p, o in pairs
        if p.expected_value is not None and o.observed_value is not None
    ]
    value_pairs_typed = [(float(a), float(b)) for a, b in value_pairs]
    rho = spearman(
        [a for a, _ in value_pairs_typed],
        [b for _, b in value_pairs_typed],
    )

    return MetricScore(
        metric=metric,
        matched=len(pairs),
        direction_n=n_direction,
        direction_accuracy=(hits / n_direction) if n_direction else None,
        direction_ci_low=low,
        direction_ci_high=high,
        probability_n=len(probability_pairs),
        brier_score=brier,
        log_loss=loss,
        ece=expected_calibration_error(probabilities, observed_directions)
        if probability_pairs
        else None,
        value_pairs=len(value_pairs_typed),
        value_mae=mean_absolute_error(value_pairs_typed),
        value_rmse=root_mean_squared_error(value_pairs_typed),
        spearman=rho,
    )


def build_validation(
    pairs: Sequence[tuple[Prediction, Outcome]],
    *,
    is_fixture: bool = False,
    display_floor: int = MIN_DISPLAY_N,
) -> ValidationReport:
    """Score matched ``(prediction, outcome)`` pairs.

    The caller is responsible for having checked that each outcome was recorded
    after its commitment. This function does not re-check the ordering; it
    scores the observations it is given.
    """
    matched = list(pairs)
    direction_pairs = [
        (p, o) for p, o in matched if o.observed_direction is not None
    ]
    hits = sum(
        1
        for p, o in direction_pairs
        if o.observed_direction == p.expected_direction
    )
    n_direction = len(direction_pairs)
    accuracy = (hits / n_direction) if n_direction else None
    low, high = wilson_interval(hits, n_direction) if n_direction else (None, None)

    probability_pairs = [
        (p, o)
        for p, o in direction_pairs
        if p.probabilities is not None
    ]
    probabilities = [p.probabilities for p, _ in probability_pairs]  # type: ignore[misc]
    observed_directions = [o.observed_direction for _, o in probability_pairs]  # type: ignore[misc]
    brier = brier_multiclass(probabilities, observed_directions)
    loss = log_loss_multiclass(probabilities, observed_directions)
    ece = (
        expected_calibration_error(probabilities, observed_directions)
        if probability_pairs
        else None
    )
    bins = (
        calibration_bins(probabilities, observed_directions)
        if probability_pairs
        else []
    )
    brier_ci = (
        _bootstrap_brier_ci(probabilities, observed_directions)
        if probability_pairs
        else None
    )

    # Baselines. The majority direction is the in-sample majority; it is an
    # optimistic baseline (it uses the outcomes it is scored against), which is
    # exactly the point: a score that cannot beat it has shown nothing.
    counts = {key: 0 for key in DIRECTION_ORDER}
    for _, outcome in direction_pairs:
        counts[outcome.observed_direction] += 1  # type: ignore[index]
    majority_direction = (
        max(DIRECTION_ORDER, key=lambda key: counts[key]) if n_direction else None
    )
    majority_rate = (
        counts[majority_direction] / n_direction  # type: ignore[index]
        if n_direction and majority_direction
        else None
    )
    accuracy_skill = (
        (accuracy - majority_rate) / (1.0 - majority_rate)
        if accuracy is not None
        and majority_rate is not None
        and majority_rate < 1.0
        else None
    )

    brier_baseline: float | None = None
    brier_skill: float | None = None
    if n_direction and probability_pairs:
        # Base rates come from every directional outcome; the baseline forecast
        # is scored on the same predictions the Brier score covers, so the two
        # numbers have the same denominator.
        climatology = DirectionProbabilities(
            up=counts["up"] / n_direction,
            down=counts["down"] / n_direction,
            flat=counts["flat"] / n_direction,
        )
        brier_baseline = brier_multiclass(
            [climatology] * len(probabilities), observed_directions
        )
        if brier is not None and brier_baseline and brier_baseline > 0.0:
            brier_skill = 1.0 - brier / brier_baseline

    # Value metrics across mixed metrics are not aggregated: an MAE over a
    # share and a count is a number without a unit.
    metrics = sorted({p.metric for p, _ in matched})
    value_pairs = [
        (float(p.expected_value), float(o.observed_value))
        for p, o in matched
        if p.expected_value is not None and o.observed_value is not None
    ]
    value_metrics = {
        p.metric
        for p, o in matched
        if p.expected_value is not None and o.observed_value is not None
    }
    value_mae = mean_absolute_error(value_pairs) if len(value_metrics) <= 1 else None
    value_rmse = (
        root_mean_squared_error(value_pairs) if len(value_metrics) <= 1 else None
    )
    rho = (
        spearman([a for a, _ in value_pairs], [b for _, b in value_pairs])
        if len(value_metrics) <= 1
        else None
    )

    per_metric = [
        _metric_score(metric, [pair for pair in matched if pair[0].metric == metric])
        for metric in metrics
    ]

    if not matched:
        status = "no_outcomes"
    elif len(matched) < display_floor:
        status = "insufficient"
    else:
        status = "descriptive"

    caveats = [VALIDATION_CAVEAT]
    if status == "no_outcomes":
        caveats.append(
            "No outcomes are recorded for this prediction set, so no score can "
            "be computed. This is the expected state until an outcome is entered."
        )
    elif status == "insufficient":
        caveats.append(
            f"n={len(matched)} matched outcomes is below the {display_floor}-outcome "
            "display floor. The figures are shown so the machinery is auditable, "
            "not because they estimate anything."
        )
    if is_fixture:
        from .backtest import FIXTURE_CAVEAT

        caveats.append(FIXTURE_CAVEAT)
    if n_direction:
        nonzero = [key for key in DIRECTION_ORDER if counts[key]]
        if len(nonzero) == 1:
            caveats.append(
                f"Every observed outcome is {nonzero[0]!r}. A direction score "
                "cannot distinguish skill from that base rate."
            )
    if n_direction and not probability_pairs:
        caveats.append(
            "No committed prediction carried probabilities, so Brier, log loss "
            "and calibration cannot be computed. Commit DirectionProbabilities "
            "to enable them."
        )
    if probability_pairs and len(probability_pairs) < n_direction:
        caveats.append(
            f"{len(probability_pairs)} of {n_direction} directional predictions "
            "carried probabilities; the probabilistic scores cover only those."
        )
    if len(value_metrics) > 1:
        caveats.append(
            "Point-prediction errors span more than one metric and are not "
            "pooled; the per-metric table is the readable one."
        )
    if value_pairs and rho is None and len(value_metrics) <= 1:
        caveats.append(
            "A rank correlation was not computed: it needs at least three pairs, "
            "or one side did not vary."
        )

    return ValidationReport(
        status=status,  # type: ignore[arg-type]
        matched=len(matched),
        display_floor=display_floor,
        direction_n=n_direction,
        direction_hits=hits,
        direction_accuracy=accuracy,
        direction_ci_low=low,
        direction_ci_high=high,
        probability_n=len(probability_pairs),
        brier_score=brier,
        brier_ci_low=brier_ci[0] if brier_ci else None,
        brier_ci_high=brier_ci[1] if brier_ci else None,
        log_loss=loss,
        ece=ece,
        calibration_bins=bins,
        value_pairs=len(value_pairs),
        value_mae=value_mae,
        value_rmse=value_rmse,
        spearman=rho,
        majority_direction=majority_direction,  # type: ignore[arg-type]
        majority_baseline_accuracy=majority_rate,
        accuracy_skill=accuracy_skill,
        brier_baseline=brier_baseline,
        brier_skill=brier_skill,
        per_metric=per_metric,
        caveats=caveats,
    )


# --------------------------------------------------------------------------- #
# Cross-run scorecard
# --------------------------------------------------------------------------- #


def _outcome_from_row(row: OutcomeRow) -> Outcome:
    return Outcome(
        prediction_id=row.prediction_id,
        metric=row.metric,
        observed_value=row.observed_value,
        observed_direction=row.observed_direction,  # type: ignore[arg-type]
        source=row.source,
        recorded_at=row.recorded_at,
    )


def build_scorecard(
    session: Session,
    *,
    include_fixtures: bool = False,
) -> Scorecard:
    """Score every pre-registered prediction recorded in the database.

    Only commitments that re-derive their digest are included. A tampered one
    is counted and skipped: scoring it would publish a number the commitment
    says cannot be trusted.
    """
    rows = session.execute(
        select(BacktestRow).join(Run, Run.run_id == BacktestRow.run_id)
    ).scalars().all()

    pairs: list[tuple[Prediction, Outcome]] = []
    runs = 0
    predictions = 0
    outcomes = 0
    tampered = 0
    fixtures_excluded = 0
    fixtures_included = 0
    skipped_fixture_predictions = 0

    for row in rows:
        if row.is_fixture and not include_fixtures:
            fixtures_excluded += 1
            skipped_fixture_predictions += row.prediction_count
            continue
        if row.is_fixture:
            fixtures_included += 1
        stored = [Prediction(**payload) for payload in row.predictions]
        if commitment_hash(stored) != row.commitment_sha256:
            tampered += 1
            continue
        runs += 1
        predictions += len(stored)
        recorded = session.execute(
            select(OutcomeRow).where(OutcomeRow.run_id == row.run_id)
        ).scalars().all()
        by_id = {o.prediction_id: _outcome_from_row(o) for o in recorded}
        outcomes += len(recorded)
        for prediction in stored:
            outcome = by_id.get(prediction.prediction_id)
            if outcome is not None:
                pairs.append((prediction, outcome))

    validation = build_validation(pairs, is_fixture=False)
    validation.caveats.append(POOLING_CAVEAT)
    if fixtures_excluded:
        validation.caveats.append(
            f"{fixtures_excluded} fixture commitment(s) "
            f"({skipped_fixture_predictions} fixture predictions) were excluded. "
            "Fixture data tests the machinery and is not a result."
        )
    if fixtures_included:
        from .backtest import FIXTURE_CAVEAT

        validation.caveats.append(FIXTURE_CAVEAT)
    if tampered:
        validation.caveats.append(
            f"{tampered} commitment(s) failed to re-derive their digest and were "
            "excluded. Their figures would be void."
        )

    return Scorecard(
        runs=runs,
        predictions=predictions,
        outcomes=outcomes,
        fixtures_excluded=fixtures_excluded,
        tampered=tampered,
        generated_at=datetime.now(timezone.utc),
        validation=validation,
    )
