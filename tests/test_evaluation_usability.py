"""Report-usefulness scoring."""

from __future__ import annotations

import pytest

from synthsim.evaluation import usability


def ratings() -> list[dict]:
    rows = []
    for condition, base in (("simulation", 4), ("direct_llm", 3)):
        for item in ("a", "b"):
            for rater in ("r1", "r2"):
                for dimension in ("clarity", "would_act"):
                    rows.append(
                        {
                            "condition": condition,
                            "item_id": item,
                            "rater_id": rater,
                            "dimension": dimension,
                            "score": base,
                            "decision_changed": condition == "simulation" and rater == "r1",
                        }
                    )
    return rows


def test_dimension_summary_and_reliability():
    result = usability.summary(ratings())
    dimensions = {row["dimension"]: row for row in result["dimensions"]}
    assert dimensions["clarity"]["mean"] == pytest.approx(3.5)
    assert dimensions["clarity"]["n_ratings"] == 8
    # Every rater gives the same score within an item, but the items differ
    # only by condition; the ICC is defined because the condition varies.
    assert "icc_1_1" in dimensions["clarity"]
    assert result["decision_change"]["n"] == 8
    assert result["decision_change"]["changed"] == 2


def test_paired_condition_comparison():
    result = usability.condition_comparison(ratings())
    assert result["n_pairs"] == 4
    assert result["mean_difference"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)
