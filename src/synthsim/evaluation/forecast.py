"""Forecast comparison: does the panel beat the obvious alternatives?

The existing ``backtest`` and ``validation`` modules score a pre-registered
prediction set. This module adds the comparison that makes "the architecture
helps" testable:

* the panel's predictions vs a **direct LLM forecast** on the same concepts;
* both vs the majority/climatology baseline already computed by validation;
* a delta with an interval, not just two numbers side by side.

It does not generate the direct baseline. That requires a model call and a
committed prediction, and the caller must make it with the same pre-registration
discipline as the panel. The function here scores the pairs once they exist.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..schemas import Outcome, Prediction
from ..validation import build_validation
from . import stats
from .power import minimum_detectable_effect


def score_pairs(
    pairs: Sequence[tuple[Prediction, Outcome]],
    *,
    is_fixture: bool = False,
    display_floor: int = 30,
):
    """Score matched prediction/outcome pairs with the existing validator."""
    return build_validation(
        pairs, is_fixture=is_fixture, display_floor=display_floor
    )


def _delta(
    treatment: float | None, control: float | None, *, lower_is_better: bool
) -> float | None:
    if treatment is None or control is None:
        return None
    return (control - treatment) if lower_is_better else (treatment - control)


def compare_forecasts(
    panel_pairs: Sequence[tuple[Prediction, Outcome]],
    baseline_pairs: Sequence[tuple[Prediction, Outcome]],
    *,
    baseline_name: str = "direct_llm",
    is_fixture: bool = False,
) -> dict[str, Any]:
    """Score panel and baseline predictions and report the difference.

    Positive ``brier_skill_vs_baseline`` means the panel's Brier score was lower
    (better). Positive ``accuracy_delta`` means the panel's direction hit rate
    was higher. Both are ``None`` when either side is unscored.
    """
    panel = score_pairs(panel_pairs, is_fixture=is_fixture)
    baseline = score_pairs(baseline_pairs, is_fixture=is_fixture)
    brier_delta = _delta(
        panel.brier_score, baseline.brier_score, lower_is_better=True
    )
    accuracy_delta = _delta(
        panel.direction_accuracy,
        baseline.direction_accuracy,
        lower_is_better=False,
    )
    brier_skill = (
        1.0 - panel.brier_score / baseline.brier_score
        if panel.brier_score is not None
        and baseline.brier_score is not None
        and baseline.brier_score > 0
        else None
    )
    return {
        "panel": panel.model_dump(mode="json"),
        "baseline_name": baseline_name,
        "baseline": baseline.model_dump(mode="json"),
        "brier_delta": brier_delta,
        "brier_skill_vs_baseline": brier_skill,
        "accuracy_delta": accuracy_delta,
        "n_panel": panel.matched,
        "n_baseline": baseline.matched,
        "caveat": (
            "The baseline must be pre-registered on the same concepts and scored "
            "against the same outcomes. A post-hoc baseline is not a comparison."
        ),
    }


def planning_summary(
    n_outcomes: int,
    *,
    assumed_sd: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict[str, Any]:
    """What a prospective study of this size can detect."""
    return {
        "n_outcomes": n_outcomes,
        "minimum_detectable_effect": minimum_detectable_effect(
            n_outcomes, sd=assumed_sd, alpha=alpha, power=power
        ),
        "wilson_half_width_at_half": stats.wilson_half_width(n_outcomes),
        "caveat": (
            "Normal-approximation planning figures. The realised interval is the "
            "honest statement of what the study found."
        ),
    }
