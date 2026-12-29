"""Judge validation.

A model that scores another model's output is an instrument, and an unvalidated
instrument is not ground truth. The literature reports position flips at
roughly 25-50% across judges and tasks, verbosity bias, and self-preference.
This module makes those checks explicit:

* a judge record cannot be created without a model id and a prompt hash;
* agreement with human labels is reported as kappa as well as raw accuracy;
* position consistency is measured by comparing both answer orders;
* the correlation between length and score is reported, not assumed away.

The output of this module is *evidence about the judge*. It is never a reason
to skip human labels on the claims that matter.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

from . import stats


@dataclass(frozen=True)
class JudgeProvenance:
    """Everything needed to reproduce one judge call."""

    model: str
    prompt_hash: str
    rubric: str
    temperature: float = 0.0
    provider: str | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("a judge record requires a model id")
        if len(self.prompt_hash) != 64:
            raise ValueError("a judge record requires a SHA-256 prompt hash")
        if not self.rubric.strip():
            raise ValueError("a judge record requires a rubric name")


def prompt_hash(prompt: str) -> str:
    """SHA-256 of a judge prompt."""
    return hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()


def validate_binary_judge(
    human: Sequence[bool], judge: Sequence[bool]
) -> dict[str, Any]:
    """Agreement between a judge and human labels on a binary rubric."""
    if not human or len(human) != len(judge):
        return {
            "n": 0,
            "agreement": None,
            "kappa": None,
            "false_positives": 0,
            "false_negatives": 0,
            "reason": "no matched labels",
        }
    agreement = sum(1 for a, b in zip(human, judge) if bool(a) == bool(b)) / len(human)
    kappa = stats.cohens_kappa([bool(a) for a in human], [bool(b) for b in judge])
    false_positives = sum(1 for a, b in zip(human, judge) if not a and b)
    false_negatives = sum(1 for a, b in zip(human, judge) if a and not b)
    return {
        "n": len(human),
        "agreement": agreement,
        "kappa": kappa,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "human_positive_rate": sum(bool(a) for a in human) / len(human),
        "judge_positive_rate": sum(bool(b) for b in judge) / len(judge),
        "caveat": (
            "Agreement is measured against the human labels supplied. It does "
            "not make the rubric valid for a different question."
        ),
    }


def validate_scalar_judge(
    human: Sequence[float], judge: Sequence[float]
) -> dict[str, Any]:
    """Agreement between a judge and human scores on a numeric rubric."""
    if not human or len(human) != len(judge):
        return {
            "n": 0,
            "mae": None,
            "correlation": None,
            "mean_human": None,
            "mean_judge": None,
        }
    differences = [abs(a - b) for a, b in zip(human, judge)]
    return {
        "n": len(human),
        "mae": stats.mean(differences),
        "correlation": stats.pearson(list(human), list(judge)),
        "mean_human": stats.mean(list(human)),
        "mean_judge": stats.mean(list(judge)),
        "caveat": (
            "A high correlation can coexist with a constant offset. Read the "
            "MAE beside it."
        ),
    }


def position_flip_rate(
    forward: Sequence[bool], reverse: Sequence[bool]
) -> dict[str, Any]:
    """Share of pairwise comparisons that change verdict when order is swapped.

    ``forward[i]`` is whether the judge preferred the first-listed answer;
    ``reverse[i]`` is whether it preferred the same answer when listed second.
    A consistent judge returns the same preference in both orders. Ties are
    caller-defined; pass booleans only.
    """
    if not forward or len(forward) != len(reverse):
        return {
            "n": 0,
            "flips": 0,
            "flip_rate": None,
            "consistency": None,
            "reason": "no matched comparisons",
        }
    flips = sum(1 for a, b in zip(forward, reverse) if bool(a) != bool(b))
    return {
        "n": len(forward),
        "flips": flips,
        "flip_rate": flips / len(forward),
        "consistency": 1 - flips / len(forward),
        "caveat": (
            "Position consistency is necessary, not sufficient. A judge can be "
            "consistent and consistently wrong."
        ),
    }


def verbosity_bias(lengths: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    """Pearson correlation between response length and judge score."""
    if not lengths or len(lengths) != len(scores):
        return {"n": 0, "correlation": None}
    return {
        "n": len(lengths),
        "correlation": stats.pearson(
            [float(value) for value in lengths], list(scores)
        ),
        "caveat": (
            "A positive correlation is consistent with verbosity bias; it does "
            "not prove the judge is rewarding length over substance."
        ),
    }


def self_preference_rate(
    same_family: Sequence[float], other_family: Sequence[float]
) -> dict[str, Any]:
    """Difference in mean score for a judge's own model family vs others."""
    mean_same = stats.mean(same_family)
    mean_other = stats.mean(other_family)
    return {
        "n_same": len(same_family),
        "n_other": len(other_family),
        "mean_same": mean_same,
        "mean_other": mean_other,
        "difference": (
            mean_same - mean_other
            if mean_same is not None and mean_other is not None
            else None
        ),
        "caveat": (
            "A positive difference may reflect genuine quality or self-preference. "
            "It cannot distinguish them without a blinded human comparison."
        ),
    }


def majority_vote(labels: Sequence[Sequence[bool]]) -> list[bool | None]:
    """Majority vote across judges/runs, with ties returned as ``None``.

    ``labels`` is one sequence per item, each containing that item's votes.
    A tie is not broken by a coin flip: it is reported as no majority.
    """
    if not labels:
        return []
    # The output has one entry per *item*, not per vote. Using the longest
    # vote list as the width padded the result with spurious ``None`` items.
    result: list[bool | None] = []
    for item in labels:
        if not item:
            result.append(None)
            continue
        votes = sum(1 for vote in item if vote)
        if votes * 2 == len(item):
            result.append(None)
        else:
            result.append(votes * 2 > len(item))
    return result
