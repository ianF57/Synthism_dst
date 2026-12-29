"""Agent fidelity: do synthetic agents resemble the groups they claim to model?

The methods here are descriptive. A distribution can be close on the mean and
far on the variance, and the literature on silicon sampling says that is the
common failure: models reproduce the average persona and suppress the tails
(Wu et al., 2026; Bisbee et al., 2024).

Three unit choices matter and are explicit in the signatures:

* group-level distributions, not individual exact match;
* variance as well as mean;
* the same-spec repeat noise as the reference for "the persona moved this",
  not zero.

No function in this module claims that a synthetic panel is representative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from . import stats


@dataclass(frozen=True)
class DistributionComparison:
    """Synthetic and human distributions over the same ordered categories."""

    synthetic: tuple[float, ...]
    human: tuple[float, ...]
    labels: tuple[str, ...] = ()
    #: Numeric score for each category. Defaults to 0, 1, 2, ... which is the
    #: right choice for an ordinal scale and a transparent convention for a
    #: nominal one. The mean and variance are computed on these scores, not on
    #: the raw counts. Treating the counts as observations makes the variance a
    #: property of the category list, which is not what a distribution's
    #: variance means.
    category_scores: tuple[float, ...] = ()

    def _scores(self) -> tuple[float, ...]:
        if self.category_scores:
            if len(self.category_scores) != len(self.synthetic):
                raise ValueError("category_scores must match the number of categories")
            return self.category_scores
        return tuple(float(index) for index in range(len(self.synthetic)))

    def as_dict(self) -> dict[str, Any]:
        if len(self.synthetic) != len(self.human):
            raise ValueError("distributions must have the same number of categories")
        synthetic_total = sum(self.synthetic)
        human_total = sum(self.human)
        p = [value / synthetic_total for value in self.synthetic] if synthetic_total else []
        q = [value / human_total for value in self.human] if human_total else []
        scores = self._scores()

        def weighted_mean(weights: Sequence[float]) -> float | None:
            if not weights:
                return None
            return sum(weight * score for weight, score in zip(weights, scores))

        def weighted_variance(weights: Sequence[float]) -> float | None:
            centre = weighted_mean(weights)
            if centre is None:
                return None
            return sum(
                weight * (score - centre) ** 2
                for weight, score in zip(weights, scores)
            )

        mean_syn = weighted_mean(p)
        mean_hum = weighted_mean(q)
        var_syn = weighted_variance(p)
        var_hum = weighted_variance(q)
        variance_ratio = (
            var_syn / var_hum
            if var_syn is not None and var_hum is not None and var_hum > 0
            else None
        )
        return {
            "labels": list(self.labels),
            "n_categories": len(self.synthetic),
            "synthetic_total": synthetic_total,
            "human_total": human_total,
            "tv_distance": stats.total_variation_distance(p, q),
            "js_divergence": stats.jensen_shannon_divergence(p, q),
            "mean_synthetic": mean_syn,
            "mean_human": mean_hum,
            "mean_difference": (
                mean_syn - mean_hum
                if mean_syn is not None and mean_hum is not None
                else None
            ),
            "variance_synthetic": var_syn,
            "variance_human": var_hum,
            "variance_ratio": variance_ratio,
            "category_scores": list(scores),
            "caveat": (
                "Descriptive comparison with a supplied human distribution. "
                "It is not evidence that the panel represents the population."
            ),
        }


def compare_categorical(
    synthetic: Sequence[float],
    human: Sequence[float],
    *,
    labels: Sequence[str] | None = None,
    category_scores: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Distribution comparison for ordered categories (Likert, choices, actions)."""
    if len(synthetic) != len(human):
        raise ValueError("synthetic and human must have the same number of categories")
    return DistributionComparison(
        tuple(float(value) for value in synthetic),
        tuple(float(value) for value in human),
        tuple(labels or ()),
        tuple(float(value) for value in (category_scores or ())),
    ).as_dict()


def compare_numeric(synthetic: Sequence[float], human: Sequence[float]) -> dict[str, Any]:
    """Distribution comparison for numeric outcomes (stance, price, counts)."""
    mean_syn = stats.mean(synthetic)
    mean_hum = stats.mean(human)
    sd_syn = stats.sample_sd(synthetic)
    sd_hum = stats.sample_sd(human)
    return {
        "n_synthetic": len(synthetic),
        "n_human": len(human),
        "mean_synthetic": mean_syn,
        "mean_human": mean_hum,
        "mean_difference": (
            mean_syn - mean_hum
            if mean_syn is not None and mean_hum is not None
            else None
        ),
        "sd_synthetic": sd_syn,
        "sd_human": sd_hum,
        "variance_ratio": (
            (sd_syn**2) / (sd_hum**2)
            if sd_syn is not None and sd_hum is not None and sd_hum > 0
            else None
        ),
        "ks_statistic": stats.ks_statistic(synthetic, human),
        "wasserstein_1d": stats.wasserstein_1d(synthetic, human),
        "caveat": (
            "Descriptive comparison with a supplied human sample. "
            "A close mean does not imply a close distribution."
        ),
    }


def association_table(
    pairs: Sequence[tuple[str, str]],
    *,
    row_order: Sequence[str] | None = None,
    column_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Cramér's V over paired categorical observations."""
    if not pairs:
        return {"n": 0, "cramers_v": None, "table": []}
    rows = list(row_order or sorted({left for left, _ in pairs}))
    cols = list(column_order or sorted({right for _, right in pairs}))
    row_index = {value: index for index, value in enumerate(rows)}
    col_index = {value: index for index, value in enumerate(cols)}
    table = [[0 for _ in cols] for _ in rows]
    for left, right in pairs:
        if left in row_index and right in col_index:
            table[row_index[left]][col_index[right]] += 1
    return {
        "n": len(pairs),
        "rows": rows,
        "columns": cols,
        "table": table,
        "cramers_v": stats.cramers_v(table),
    }


def cronbach_consistency(items: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Cronbach's alpha for a persons x items matrix.

    ``items`` is a list of persons, each a list of item scores. A panel that is
    internally consistent has a high alpha; a negative value means the items
    disagree, which is a finding rather than a number to clip.
    """
    alpha = stats.cronbach_alpha(items)
    if not items:
        return {"n_persons": 0, "n_items": 0, "alpha": None}
    return {
        "n_persons": len(items),
        "n_items": len(items[0]) if items else 0,
        "alpha": alpha,
        "caveat": (
            "Cronbach's alpha measures internal consistency of the items used, "
            "not whether the construct is the right one."
        ),
    }


def repeated_persona_reliability(
    groups: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """ICC(1,1) for repeated probes of the same persona."""
    return {
        "n_personas": len([group for group in groups if group]),
        "icc_1_1": stats.icc_1_1(groups),
        "caveat": (
            "Reliability of a single measurement. A high value means the persona "
            "repeats itself; it does not mean the persona is realistic."
        ),
    }


def _vectorise(
    rows: Sequence[Mapping[str, float]], keys: Sequence[str]
) -> list[list[float]]:
    return [[float(row.get(key, 0.0)) for key in keys] for row in rows]


def nearest_centroid_accuracy(
    rows: Sequence[Mapping[str, float]],
    labels: Sequence[str],
    *,
    keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Leave-one-out nearest-centroid accuracy for persona discriminability.

    A simple, dependency-free classifier. It answers one question: can the
    segment be recovered from the output features? Far above chance means the
    persona is a performed stereotype; at chance means the persona is not being
    used. Both are informative, and neither is a fairness result.
    """
    if not rows or len(rows) != len(labels):
        return {"n": 0, "accuracy": None, "chance": None, "reason": "no rows"}
    feature_keys = list(keys or sorted({key for row in rows for key in row}))
    vectors = _vectorise(rows, feature_keys)
    classes = sorted(set(labels))
    if len(classes) < 2:
        return {"n": len(rows), "accuracy": None, "chance": None, "reason": "one class"}
    correct = 0
    for index, vector in enumerate(vectors):
        centroids: dict[str, list[float]] = {}
        counts: dict[str, int] = {}
        for other, (other_vector, label) in enumerate(zip(vectors, labels)):
            if other == index:
                continue
            centroid = centroids.setdefault(label, [0.0] * len(feature_keys))
            for position, value in enumerate(other_vector):
                centroid[position] += value
            counts[label] = counts.get(label, 0) + 1
        if not centroids:
            continue
        best_label = None
        best_distance = math.inf
        for label, centroid in centroids.items():
            mean_vector = [value / counts[label] for value in centroid]
            distance = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(vector, mean_vector))
            )
            if distance < best_distance:
                best_distance = distance
                best_label = label
        correct += int(best_label == labels[index])
    accuracy = correct / len(rows)
    low, high = stats.wilson_interval(correct, len(rows))
    return {
        "n": len(rows),
        "classes": classes,
        "features": feature_keys,
        "accuracy": accuracy,
        "ci_low": low,
        "ci_high": high,
        "chance": 1 / len(classes),
        "caveat": (
            "Discriminability is not fairness. It measures whether the segment "
            "is recoverable from the output, which can be either a signal that "
            "the persona is used or a signal that it is a stereotype."
        ),
    }


def distributional_collapse(labels: Sequence[str]) -> dict[str, Any]:
    """Entropy, effective number of categories and modal share."""
    from collections import Counter

    if not labels:
        return {
            "n": 0,
            "entropy_bits": None,
            "effective_categories": None,
            "modal_share": None,
            "counts": {},
        }
    counts = Counter(labels)
    total = len(labels)
    return {
        "n": total,
        "entropy_bits": stats.entropy(counts.values()),
        "effective_categories": stats.effective_number(counts.values()),
        "modal_share": max(counts.values()) / total,
        "counts": dict(counts),
        "caveat": (
            "Low entropy is the average-persona pattern. It is a property of the "
            "generated output, not a statement about any real population."
        ),
    }


def persona_swap_sensitivity(
    deltas: Sequence[float], noise_sd: float | None
) -> dict[str, Any]:
    """Effect of swapping only the persona, in repeat-noise units."""
    mean_delta = stats.mean(deltas)
    sd_delta = stats.sample_sd(deltas)
    effect = (
        abs(mean_delta) / noise_sd
        if mean_delta is not None and noise_sd is not None and noise_sd > 0
        else None
    )
    return {
        "n": len(deltas),
        "mean_delta": mean_delta,
        "sd_delta": sd_delta,
        "effect_in_noise_units": effect,
        "caveat": (
            "A persona effect larger than the repeat noise means the label "
            "changes the output. It does not mean the output is realistic."
        ),
    }
