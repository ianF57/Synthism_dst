"""Sample-size and power arithmetic for evaluation planning.

These are planning tools, not results. They answer "how many paired runs would
this design need to see an effect of this size", so a study can be specified
before it is run instead of rationalised afterwards.

The formulas are the normal-approximation ones. For the small samples this
product can afford they are optimistic, which is why the caller is told to use
them as a floor and to report the realised interval as the honest statement.
"""

from __future__ import annotations

import math
from statistics import NormalDist


def _z(probability: float) -> float:
    return NormalDist().inv_cdf(probability)


def minimum_detectable_effect(
    n: int,
    *,
    sd: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.8,
    paired: bool = True,
) -> float | None:
    """Smallest standardised effect detectable with ``n`` observations.

    For a paired design the standard deviation is that of the *differences*.
    ``None`` for ``n < 2``, a non-positive SD, or probabilities outside (0, 1).
    """
    if n < 2 or sd <= 0 or not 0 < alpha < 1 or not 0 < power < 1:
        return None
    z_alpha = _z(1 - alpha / 2)
    z_power = _z(power)
    factor = 1.0 if paired else math.sqrt(2.0)
    return factor * (z_alpha + z_power) * sd / math.sqrt(n)


def required_n(
    effect: float,
    *,
    sd: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.8,
    paired: bool = True,
) -> int | None:
    """Observations needed to detect ``effect`` at the stated error rates."""
    if effect <= 0 or sd <= 0 or not 0 < alpha < 1 or not 0 < power < 1:
        return None
    z_alpha = _z(1 - alpha / 2)
    z_power = _z(power)
    factor = 1.0 if paired else math.sqrt(2.0)
    n = (factor * (z_alpha + z_power) * sd / effect) ** 2
    return max(2, int(math.ceil(n)))


def achieved_power(
    effect: float,
    n: int,
    *,
    sd: float = 1.0,
    alpha: float = 0.05,
    paired: bool = True,
) -> float | None:
    """Approximate power for a given effect and sample size."""
    if n < 2 or sd <= 0 or not 0 < alpha < 1 or effect <= 0:
        return None
    z_alpha = _z(1 - alpha / 2)
    factor = 1.0 if paired else math.sqrt(2.0)
    noncentral = effect * math.sqrt(n) / (factor * sd)
    return 1.0 - NormalDist().cdf(z_alpha - noncentral)


def planning_table(
    sample_sizes: tuple[int, ...] = (10, 30, 60, 100, 400, 1000),
    *,
    sd: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> list[dict[str, float | int | None]]:
    """A small table for a pre-registration document."""
    return [
        {
            "n": n,
            "mde_paired": minimum_detectable_effect(
                n, sd=sd, alpha=alpha, power=power, paired=True
            ),
            "mde_independent": minimum_detectable_effect(
                n, sd=sd, alpha=alpha, power=power, paired=False
            ),
        }
        for n in sample_sizes
    ]
