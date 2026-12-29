"""Report-usefulness study scoring (Phase 5).

A report can be accurate and useless, or persuasive and wrong. This module
scores a blinded human study separately from the generator metrics:

* per-dimension means and intervals;
* inter-rater reliability (ICC and Krippendorff's alpha);
* the share of raters whose decision changed after reading the report;
* a condition comparison with a paired difference where the design supports it.

The input is a flat list of ratings. It is intentionally not coupled to an LLM
judge: a model score cannot stand in for a human usefulness rating.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from . import stats


DIMENSIONS = (
    "clarity",
    "traceability",
    "decision_relevance",
    "confidence_calibration",
    "would_act",
)


def _rows_by_dimension(
    ratings: Sequence[Mapping[str, Any]]
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in ratings:
        dimension = str(row.get("dimension") or "")
        if dimension:
            grouped[dimension].append(row)
    return dict(grouped)


def _icc_for_dimension(rows: Sequence[Mapping[str, Any]]) -> float | None:
    by_item: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("score") is None:
            continue
        by_item[str(row.get("item_id") or "")].append(float(row["score"]))
    return stats.icc_1_1([values for values in by_item.values() if len(values) >= 2])


def _alpha_for_dimension(rows: Sequence[Mapping[str, Any]]) -> float | None:
    by_item: dict[str, dict[str, float]] = defaultdict(dict)
    raters: set[str] = set()
    for row in rows:
        if row.get("score") is None:
            continue
        rater = str(row.get("rater_id") or "unknown")
        raters.add(rater)
        by_item[str(row.get("item_id") or "")][rater] = float(row["score"])
    if not by_item or len(raters) < 2:
        return None
    ordered_raters = sorted(raters)
    matrix = [
        [by_item[item].get(rater) for rater in ordered_raters]
        for item in sorted(by_item)
    ]
    return stats.krippendorff_alpha_nominal(matrix)


def dimension_summary(
    ratings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Per-dimension mean, interval, ICC and alpha."""
    rows = []
    for dimension, items in sorted(_rows_by_dimension(ratings).items()):
        scores = [
            float(row["score"]) for row in items if row.get("score") is not None
        ]
        low, high = stats.percentile_interval(scores)
        rows.append(
            {
                "dimension": dimension,
                "n_ratings": len(scores),
                "mean": stats.mean(scores),
                "sd": stats.sample_sd(scores),
                "ci_low": low,
                "ci_high": high,
                "icc_1_1": _icc_for_dimension(items),
                "krippendorff_alpha": _alpha_for_dimension(items),
            }
        )
    return rows


def decision_change_rate(
    ratings: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Share of raters who changed their decision after reading the report.

    ``decision_changed`` is a boolean supplied by the study. A missing field is
    not false: it is an absence of data, and the returned ``n`` says so.
    """
    # A rating row is per dimension. The decision is per (condition, item,
    # rater), so it must be deduplicated: otherwise a study with five
    # dimensions would count every decision five times and narrow its interval
    # by a factor of five.
    decisions: dict[tuple[str, str, str], bool] = {}
    for row in ratings:
        if "decision_changed" not in row or row["decision_changed"] is None:
            continue
        key = (
            str(row.get("condition") or ""),
            str(row.get("item_id") or ""),
            str(row.get("rater_id") or ""),
        )
        decisions[key] = bool(row["decision_changed"])
    values = list(decisions.values())
    if not values:
        return {"n": 0, "changed": 0, "rate": None, "ci_low": None, "ci_high": None}
    changed = sum(values)
    low, high = stats.wilson_interval(changed, len(values))
    return {
        "n": len(values),
        "changed": changed,
        "rate": changed / len(values),
        "ci_low": low,
        "ci_high": high,
    }


def condition_comparison(
    ratings: Sequence[Mapping[str, Any]],
    *,
    dimension: str = "would_act",
    baseline: str = "direct_llm",
    treatment: str = "simulation",
) -> dict[str, Any]:
    """Paired comparison of one dimension between two conditions.

    Pairing is by ``(rater_id, item_id)``. Unpaired rows are counted and
    excluded from the paired estimate, not silently treated as zero.
    """
    by_condition: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    for row in ratings:
        if row.get("dimension") != dimension or row.get("score") is None:
            continue
        condition = str(row.get("condition") or "")
        key = (str(row.get("rater_id") or ""), str(row.get("item_id") or ""))
        by_condition[condition][key] = float(row["score"])
    base = by_condition.get(baseline, {})
    treat = by_condition.get(treatment, {})
    keys = sorted(set(base) & set(treat))
    if not keys:
        return {
            "dimension": dimension,
            "baseline": baseline,
            "treatment": treatment,
            "n_pairs": 0,
            "mean_difference": None,
            "ci_low": None,
            "ci_high": None,
        }
    differences = [treat[key] - base[key] for key in keys]
    low, high = stats.percentile_interval(differences)
    return {
        "dimension": dimension,
        "baseline": baseline,
        "treatment": treatment,
        "n_pairs": len(keys),
        "mean_baseline": stats.mean([base[key] for key in keys]),
        "mean_treatment": stats.mean([treat[key] for key in keys]),
        "mean_difference": stats.mean(differences),
        "ci_low": low,
        "ci_high": high,
        "caveat": (
            "A paired difference in a blinded human rating. It is not a "
            "prediction-accuracy result."
        ),
    }


def summary(ratings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "ratings": len(ratings),
        "dimensions": dimension_summary(ratings),
        "decision_change": decision_change_rate(ratings),
        "paired_comparison": condition_comparison(ratings),
        "caveat": (
            "Human usefulness ratings, not a validation of the report's claims. "
            "Inter-rater reliability must be read before the means."
        ),
    }
