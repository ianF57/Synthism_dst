"""Small, auditable statistics helpers for evaluation.

Nothing here is a modelling framework. Every function is a formula that can be
recomputed by hand from the values a caller passes, which is the same discipline
``synthsim.validation`` applies to forecast scoring.

Two rules are enforced by the shapes rather than by comments:

* an undefined result is ``None``, never ``0.0``. A correlation on a constant
  series has no value, and returning zero would read as "no relationship" when
  the truth is "not estimable".
* intervals are reported beside the point estimate, and the sample size is a
  required input, so a caller cannot print a rate without saying what it is a
  rate over.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Iterable, Sequence

#: Deterministic bootstrap seed, matching the validation module's discipline.
BOOTSTRAP_SEED = 20261112
BOOTSTRAP_ITERATIONS = 2000


# --------------------------------------------------------------------------- #
# Basic summaries
# --------------------------------------------------------------------------- #


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def sample_sd(values: Sequence[float]) -> float | None:
    """Sample standard deviation (n-1). ``None`` for fewer than two values."""
    if len(values) < 2:
        return None
    centre = mean(values)
    assert centre is not None
    variance = sum((value - centre) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def quantile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation quantile. ``q`` is clamped to [0, 1]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    q = min(1.0, max(0.0, q))
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = min(len(ordered) - 1, lower + 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def percentile_interval(
    values: Sequence[float],
    ci: float = 0.95,
    *,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | tuple[None, None]:
    """Percentile bootstrap interval for the mean.

    Deterministic: the same values and seed give the same interval. Returns
    ``(None, None)`` for an empty sample. A one-value sample has a degenerate
    interval at that value, which is honest rather than useful.
    """
    if not values:
        return (None, None)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(iterations):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    alpha = (1.0 - ci) / 2.0
    return (quantile(means, alpha) or 0.0, quantile(means, 1 - alpha) or 0.0)


def wilson_interval(
    successes: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval for a binomial proportion.

    ``(None, None)`` at ``n == 0``: an interval on no observations is not an
    interval. The formula is the same one used by ``synthsim.validation``.
    """
    if n <= 0:
        return (None, None)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def wilson_half_width(n: int, p: float = 0.5, z: float = 1.959963984540054) -> float | None:
    """Half-width of the Wilson interval, useful for planning a sample size."""
    low, high = wilson_interval(int(round(p * n)), n, z)
    if low is None or high is None:
        return None
    return (high - low) / 2.0


# --------------------------------------------------------------------------- #
# Distance and diversity
# --------------------------------------------------------------------------- #


def _normalise_weights(values: Sequence[float]) -> list[float]:
    total = sum(values)
    if total <= 0:
        return []
    return [value / total for value in values]


def total_variation_distance(
    synthetic: Sequence[float], human: Sequence[float]
) -> float | None:
    """Total variation distance between two categorical distributions.

    ``0.5 * sum |p - q|``. Range 0 to 1; 0 means identical. ``None`` when either
    side is empty or either side sums to zero.
    """
    if not synthetic or not human or len(synthetic) != len(human):
        return None
    p = _normalise_weights(synthetic)
    q = _normalise_weights(human)
    if not p or not q:
        return None
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def jensen_shannon_divergence(
    synthetic: Sequence[float], human: Sequence[float], *, base: float = 2.0
) -> float | None:
    """Jensen-Shannon divergence. Symmetric, bounded by ``log(base)``."""
    if not synthetic or not human or len(synthetic) != len(human):
        return None
    p = _normalise_weights(synthetic)
    q = _normalise_weights(human)
    if not p or not q:
        return None
    m = [(a + b) / 2.0 for a, b in zip(p, q)]

    def kl(x: Sequence[float], y: Sequence[float]) -> float:
        total = 0.0
        for a, b in zip(x, y):
            if a > 0 and b > 0:
                total += a * math.log(a / b, base)
        return total

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ks_statistic(synthetic: Sequence[float], human: Sequence[float]) -> float | None:
    """Two-sample Kolmogorov-Smirnov statistic for numeric samples."""
    if not synthetic or not human:
        return None
    a = sorted(synthetic)
    b = sorted(human)
    n = len(a)
    m = len(b)
    i = j = 0
    distance = 0.0
    while i < n or j < m:
        # Equal values advance both empirical CDFs together. Advancing only one
        # side on a tie manufactures a step that neither sample has, which made
        # identical samples score 1/n instead of 0.
        if j >= m or (i < n and a[i] < b[j]):
            i += 1
        elif i >= n or b[j] < a[i]:
            j += 1
        else:
            i += 1
            j += 1
        distance = max(distance, abs(i / n - j / m))
    return distance


def wasserstein_1d(synthetic: Sequence[float], human: Sequence[float]) -> float | None:
    """1-Wasserstein distance between two empirical 1-D distributions.

    Computed from the pooled order statistics, which is exact for equal-weight
    empirical measures.
    """
    if not synthetic or not human:
        return None
    a = sorted(synthetic)
    b = sorted(human)
    n = len(a)
    m = len(b)
    i = j = 0
    # Walk the merged order; each step contributes the gap times the mass
    # difference currently held by the two empirical CDFs.
    total = 0.0
    previous = None
    while i < n or j < m:
        next_a = a[i] if i < n else math.inf
        next_b = b[j] if j < m else math.inf
        value = min(next_a, next_b)
        if previous is not None:
            mass_a = i / n
            mass_b = j / m
            total += abs(mass_a - mass_b) * (value - previous)
        previous = value
        if next_a <= next_b:
            i += 1
        else:
            j += 1
    return total


def entropy(counts: Iterable[int], *, base: float = 2.0) -> float | None:
    """Shannon entropy in bits by default. ``None`` for no observations."""
    values = [count for count in counts if count > 0]
    total = sum(values)
    if total <= 0:
        return None
    return -sum((count / total) * math.log(count / total, base) for count in values)


def effective_number(counts: Iterable[int], *, base: float = 2.0) -> float | None:
    """Effective number of categories (exp of entropy) in the same base."""
    value = entropy(counts, base=base)
    if value is None:
        return None
    return base**value


def gini(values: Sequence[float]) -> float | None:
    """Gini coefficient of a non-negative distribution.

    ``None`` for an empty list or a series summing to zero. A negative value is
    rejected rather than silently folded, because a negative engagement count is
    a data error.
    """
    if not values:
        return None
    if any(value < 0 for value in values):
        raise ValueError("gini requires non-negative values")
    total = sum(values)
    if total <= 0:
        return None
    ordered = sorted(values)
    n = len(ordered)
    cumulative = sum((index + 1) * value for index, value in enumerate(ordered))
    return (2 * cumulative) / (n * total) - (n + 1) / n


def cramers_v(table: Sequence[Sequence[int]]) -> float | None:
    """Cramér's V for a contingency table.

    ``None`` when the table has no rows/columns, fewer than two of either, or a
    zero total. No continuity correction: the value is descriptive.
    """
    if not table or not table[0]:
        return None
    rows = len(table)
    cols = len(table[0])
    if rows < 2 or cols < 2:
        return None
    if any(len(row) != cols for row in table):
        return None
    total = sum(sum(row) for row in table)
    if total <= 0:
        return None
    row_totals = [sum(row) for row in table]
    col_totals = [sum(table[r][c] for r in range(rows)) for c in range(cols)]
    chi2 = 0.0
    for r in range(rows):
        for c in range(cols):
            expected = row_totals[r] * col_totals[c] / total
            if expected > 0:
                chi2 += (table[r][c] - expected) ** 2 / expected
    denominator = total * min(rows - 1, cols - 1)
    if denominator <= 0:
        return None
    return math.sqrt(chi2 / denominator)


# --------------------------------------------------------------------------- #
# Agreement and reliability
# --------------------------------------------------------------------------- #


def cohens_kappa(left: Sequence[object], right: Sequence[object]) -> float | None:
    """Cohen's kappa for two raters over nominal labels.

    ``None`` when the inputs differ in length, are empty, or the expected
    agreement is 1 (a constant label set), where kappa is undefined.
    """
    if not left or len(left) != len(right):
        return None
    n = len(left)
    observed = sum(1 for a, b in zip(left, right) if a == b) / n
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts[label] / n) * (right_counts[label] / n)
        for label in set(left_counts) | set(right_counts)
    )
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def krippendorff_alpha_nominal(
    ratings: Sequence[Sequence[object | None]],
) -> float | None:
    """Krippendorff's alpha for nominal data with missing values.

    ``ratings`` is a list of units, each a list of rater labels (``None`` for a
    missing rating). Implements the standard coincidence-matrix form. ``None``
    when the expected disagreement is zero or fewer than two pairable values
    exist.
    """
    units = [[value for value in unit if value is not None] for unit in ratings]
    units = [unit for unit in units if len(unit) >= 2]
    if not units:
        return None
    value_counts: Counter[object] = Counter()
    coincidence: dict[tuple[object, object], float] = {}
    total_pairable = 0
    for unit in units:
        m = len(unit)
        total_pairable += m
        for i, left in enumerate(unit):
            value_counts[left] += 1
            for j, right in enumerate(unit):
                if i == j:
                    continue
                coincidence[(left, right)] = coincidence.get((left, right), 0.0) + 1.0 / (m - 1)
    if total_pairable < 2:
        return None
    n = total_pairable
    observed_disagreement = 0.0
    for (left, right), count in coincidence.items():
        if left != right:
            observed_disagreement += count / n
    expected_disagreement = 0.0
    for left, left_count in value_counts.items():
        for right, right_count in value_counts.items():
            if left != right:
                expected_disagreement += (left_count * right_count) / (n * (n - 1))
    if expected_disagreement <= 0:
        return None
    return 1.0 - observed_disagreement / expected_disagreement


def pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Pearson correlation. ``None`` on empty, unequal, or constant input."""
    if not left or len(left) != len(right) or len(left) < 2:
        return None
    mean_left = mean(left)
    mean_right = mean(right)
    assert mean_left is not None and mean_right is not None
    numerator = sum(
        (a - mean_left) * (b - mean_right) for a, b in zip(left, right)
    )
    denom_left = math.sqrt(sum((a - mean_left) ** 2 for a in left))
    denom_right = math.sqrt(sum((b - mean_right) ** 2 for b in right))
    if denom_left == 0 or denom_right == 0:
        return None
    return numerator / (denom_left * denom_right)


def icc_1_1(groups: Sequence[Sequence[float]]) -> float | None:
    """ICC(1,1): one-way random-effects intraclass correlation.

    ``groups`` is one sequence per target (for example, repeated stance values
    for the same agent under different runs). ``None`` when there are fewer than
    two groups or no within-group variance to compare against.

    This is the reliability of a *single* measurement, which is the relevant
    figure when one run is used to make a claim.
    """
    cleaned = [list(group) for group in groups if group]
    k = len(cleaned)
    if k < 2:
        return None
    n_total = sum(len(group) for group in cleaned)
    if n_total <= k:
        return None
    grand = sum(sum(group) for group in cleaned) / n_total
    ss_between = sum(len(group) * (mean(group) - grand) ** 2 for group in cleaned)
    ss_within = sum(
        sum((value - mean(group)) ** 2 for value in group) for group in cleaned
    )
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_total - k) if n_total > k else 0.0
    # Unequal group sizes: use the average group size in the denominator.
    n_bar = n_total / k
    denominator = ms_between + (n_bar - 1) * ms_within
    if denominator <= 0:
        return None
    return (ms_between - ms_within) / denominator


def cronbach_alpha(matrix: Sequence[Sequence[float]]) -> float | None:
    """Cronbach's alpha for a persons x items matrix.

    ``None`` when fewer than two items, fewer than two persons, or no total
    variance. A negative alpha is returned rather than clipped: it means the
    items do not covary in the expected direction, which is a finding.
    """
    if len(matrix) < 2:
        return None
    items = len(matrix[0])
    if items < 2 or any(len(row) != items for row in matrix):
        return None
    item_variances = []
    for column in range(items):
        values = [row[column] for row in matrix]
        variance = sample_sd(values)
        if variance is None:
            return None
        item_variances.append(variance**2)
    totals = [sum(row) for row in matrix]
    total_variance = sample_sd(totals)
    if total_variance is None or total_variance == 0:
        return None
    return (items / (items - 1)) * (1 - sum(item_variances) / (total_variance**2))
