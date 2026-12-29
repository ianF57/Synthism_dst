"""Judge validation: provenance, agreement, position bias and verbosity."""

from __future__ import annotations

import pytest

from synthsim.evaluation import judges


def test_judge_provenance_requires_a_model_and_prompt_hash():
    with pytest.raises(ValueError):
        judges.JudgeProvenance(model="", prompt_hash="a" * 64, rubric="support")
    with pytest.raises(ValueError):
        judges.JudgeProvenance(model="judge", prompt_hash="short", rubric="support")
    provenance = judges.JudgeProvenance(
        model="judge-1", prompt_hash="a" * 64, rubric="support"
    )
    assert provenance.model == "judge-1"
    assert judges.prompt_hash("abc") == judges.prompt_hash("abc")


def test_validate_binary_judge_reports_agreement_and_error_types():
    human = [True, True, False, False]
    judge = [True, False, False, True]
    result = judges.validate_binary_judge(human, judge)
    assert result["n"] == 4
    assert result["agreement"] == pytest.approx(0.5)
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["kappa"] is not None


def test_validate_scalar_judge_reports_mae_and_correlation():
    result = judges.validate_scalar_judge([1, 2, 3], [1, 2, 4])
    assert result["mae"] == pytest.approx(1 / 3)
    assert result["correlation"] is not None


def test_position_flip_rate_and_verbosity_bias():
    result = judges.position_flip_rate([True, False, True], [True, True, True])
    assert result["flips"] == 1
    assert result["flip_rate"] == pytest.approx(1 / 3)
    bias = judges.verbosity_bias([10, 20, 30], [1, 2, 3])
    assert bias["correlation"] == pytest.approx(1.0)


def test_majority_vote_reports_ties_as_none():
    assert judges.majority_vote([[True, True, False], [False, False, True]]) == [
        True,
        False,
    ]
    assert judges.majority_vote([[True, False]]) == [None]


def test_self_preference_difference():
    result = judges.self_preference_rate([5, 4], [3, 2])
    assert result["difference"] == pytest.approx(2.0)
