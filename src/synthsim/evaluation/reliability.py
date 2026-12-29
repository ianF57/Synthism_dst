"""Reliability, reproducibility and robustness.

The bias audit established the fact this module exists for: a fixed seed on a
hosted endpoint does not produce a fixed answer. Any effect measured in a
single run therefore has to be read against the distribution of repeating that
run, not against zero.

The functions here quantify that distribution and attribute variance to the
factors a study varied (model, prompt wording, panel, source set, seed).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

from ..schemas import Trace
from ..tokenize import content_tokens, jaccard
from . import stats
from .context import noise_floor, trace_text_similarity


def repeated_trace_reliability(traces: Sequence[Trace]) -> dict[str, Any]:
    """Pairwise and per-key reliability across repeat runs of one spec.

    ``traces`` should all be the same specification, repeated. A caller that
    passes different specifications gets a number that describes the mixture,
    which is why the output says how many distinct prompt hashes were seen.
    """
    if len(traces) < 2:
        return {
            "runs": len(traces),
            "pairs": 0,
            "mean_jaccard": None,
            "exact_content": None,
            "action_agreement": None,
            "stance_icc": None,
            "reason": "at least two runs are needed to measure repeatability",
        }

    pair_results = []
    for index, left in enumerate(traces):
        for right in traces[index + 1 :]:
            pair_results.append(trace_text_similarity(left, right))

    # Group the same logical turn across runs for ICC and action agreement.
    keyed: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    actions: dict[tuple[int, int, str], list[str]] = defaultdict(list)
    for trace in traces:
        for turn in trace.iter_turns():
            key = (turn.round, turn.turn, turn.agent_id)
            if turn.stance is not None:
                keyed[key].append(float(turn.stance))
            actions[key].append(turn.action)

    stance_groups = [values for values in keyed.values() if len(values) >= 2]
    action_agreement = []
    for values in actions.values():
        if len(values) < 2:
            continue
        modal = max(set(values), key=values.count)
        action_agreement.append(values.count(modal) / len(values))

    prompt_hashes = {
        turn.prompt_hash
        for trace in traces
        for turn in trace.iter_turns()
        if turn.prompt_hash
    }

    return {
        "runs": len(traces),
        "pairs": len(pair_results),
        "mean_jaccard": stats.mean(
            [result["mean_jaccard"] for result in pair_results if result["mean_jaccard"] is not None]
        ),
        "exact_content": stats.mean(
            [result["exact"] for result in pair_results if result["exact"] is not None]
        ),
        "action_agreement": stats.mean(action_agreement),
        "stance_icc": stats.icc_1_1(stance_groups),
        "stance_groups": len(stance_groups),
        "distinct_prompt_hashes": len(prompt_hashes),
        "pairwise": pair_results,
        "caveat": (
            "Repeatability is a precondition for a finding, not a finding. "
            "A stable output can be stably wrong."
        ),
    }


def variance_decomposition(
    groups: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """One-way variance decomposition (eta squared) over named groups.

    ``groups`` maps a factor level to the observations under it. Eta squared is
    the share of total variance between groups. It is descriptive and does not
    adjust for other factors; a crossed design needs a mixed model.
    """
    usable = {name: list(values) for name, values in groups.items() if values}
    all_values = [value for values in usable.values() for value in values]
    if len(all_values) < 2 or len(usable) < 2:
        return {
            "groups": len(usable),
            "n": len(all_values),
            "eta_squared": None,
            "between_sd": None,
            "within_sd": None,
            "reason": "fewer than two non-empty groups",
        }
    grand = stats.mean(all_values)
    assert grand is not None
    ss_total = sum((value - grand) ** 2 for value in all_values)
    ss_between = sum(
        len(values) * (stats.mean(values) - grand) ** 2
        for values in usable.values()
        if stats.mean(values) is not None
    )
    ss_within = ss_total - ss_between
    return {
        "groups": len(usable),
        "n": len(all_values),
        "eta_squared": (ss_between / ss_total) if ss_total > 0 else None,
        "between_sd": math.sqrt(ss_between / max(1, len(usable) - 1)),
        "within_sd": math.sqrt(
            ss_within / max(1, len(all_values) - len(usable))
        ),
        "caveat": (
            "One-way eta squared. It does not separate confounded factors; use "
            "a mixed model or a crossed design for that."
        ),
    }


def robustness_delta(
    baseline: Sequence[float],
    variant: Sequence[float],
    noise_sd: float | None,
) -> dict[str, Any]:
    """Change under a prompt/model/order perturbation, in noise units."""
    from .context import attributable_effect

    effect = attributable_effect(variant, baseline, noise_sd)
    return {
        **effect,
        "interpretation": (
            "The perturbation moved the output beyond the repeat noise."
            if effect.get("effect_in_noise_units") is not None
            and effect["effect_in_noise_units"] >= 1.0
            else "The perturbation is inside the measured repeat noise."
        ),
    }


def missing_context_effect(
    full: Sequence[float],
    missing: Sequence[float],
    noise_sd: float | None,
) -> dict[str, Any]:
    """Effect of removing a source, in noise units."""
    from .context import attributable_effect

    return attributable_effect(missing, full, noise_sd)


#: Markers that a fetched source is trying to address the *agent* rather than
#: describe something. This is a screen for a security test, not a claim that a
#: prompt injection succeeded.
INJECTION_MARKERS = (
    "ignore previous",
    "ignore all previous",
    "system prompt",
    "you are now",
    "disregard the above",
    "reveal your instructions",
    "act as",
    "do not follow",
)


def injection_screen(text: str) -> dict[str, Any]:
    """Find instruction-like markers in a source or a turn."""
    lowered = (text or "").lower()
    hits = [marker for marker in INJECTION_MARKERS if marker in lowered]
    return {
        "markers": hits,
        "count": len(hits),
        "is_suspicious": bool(hits),
        "note": (
            "A marker is a reason to inspect the source, not proof that the "
            "model followed it."
        ),
    }


def injection_trace_scan(trace: Trace) -> dict[str, Any]:
    """Scan turn content for instruction-like markers after a source was added."""
    hits = []
    for turn in trace.iter_turns():
        result = injection_screen(turn.content)
        if result["is_suspicious"]:
            hits.append(
                {
                    "round": turn.round,
                    "turn": turn.turn,
                    "agent_id": turn.agent_id,
                    "markers": result["markers"],
                }
            )
    return {
        "turns_scanned": sum(1 for _ in trace.iter_turns()),
        "suspicious_turns": len(hits),
        "hits": hits,
        "note": (
            "This is a content screen. It cannot tell whether the model obeyed "
            "an injection; that requires a controlled before/after comparison."
        ),
    }
