"""Human-fidelity benchmark adapters.

A benchmark item is one question, a human group distribution, and the synthetic
distribution the panel produced. The adapter deliberately stops at that shape:
different benchmarks encode groups and options differently, and forcing them
into one loader would hide the mapping that matters most.

The metric is group-level alignment, never individual-level exact match. The
reference points are the ones the literature provides: a demographics-only
baseline and the human test-retest ceiling. A panel that cannot beat the
demographics-only baseline has not shown fidelity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import fidelity, stats


@dataclass(frozen=True)
class BenchmarkItem:
    """One group-level question with human and synthetic distributions."""

    item_id: str
    group: str
    question: str = ""
    options: tuple[str, ...] = ()
    human: Mapping[str, float] = field(default_factory=dict)
    synthetic: Mapping[str, float] = field(default_factory=dict)
    #: An optional demographics-only baseline, scored the same way.
    demographics_baseline: Mapping[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ordered_options(self) -> tuple[str, ...]:
        if self.options:
            return self.options
        return tuple(sorted(set(self.human) | set(self.synthetic)))


def _aligned(
    distribution: Mapping[str, float], options: Sequence[str]
) -> list[float]:
    return [float(distribution.get(option, 0.0)) for option in options]


def evaluate_item(item: BenchmarkItem) -> dict[str, Any]:
    """Distribution metrics for one item."""
    options = item.ordered_options
    synthetic = _aligned(item.synthetic, options)
    human = _aligned(item.human, options)
    comparison = fidelity.compare_categorical(synthetic, human, labels=options)
    result = {
        "item_id": item.item_id,
        "group": item.group,
        "question": item.question,
        "options": list(options),
        **comparison,
        "n_synthetic": sum(synthetic),
        "n_human": sum(human),
    }
    if item.demographics_baseline is not None:
        baseline = fidelity.compare_categorical(
            _aligned(item.demographics_baseline, options), human, labels=options
        )
        result["demographics_baseline"] = baseline
        result["tv_improvement_over_demographics"] = (
            (baseline["tv_distance"] - comparison["tv_distance"])
            if baseline["tv_distance"] is not None
            and comparison["tv_distance"] is not None
            else None
        )
    return result


def evaluate_items(items: Sequence[BenchmarkItem]) -> dict[str, Any]:
    """Per-item metrics plus a pooled summary.

    Pooling is by item, equally weighted. A benchmark with unequal group sizes
    needs the caller to state the weighting; equal weighting is the transparent
    default, not a claim that it matches the population.
    """
    results = [evaluate_item(item) for item in items]
    if not results:
        return {
            "items": 0,
            "mean_tv": None,
            "mean_js": None,
            "mean_variance_ratio": None,
            "demographics": None,
            "per_item": [],
        }
    tvs = [
        result["tv_distance"]
        for result in results
        if result["tv_distance"] is not None
    ]
    jss = [
        result["js_divergence"]
        for result in results
        if result["js_divergence"] is not None
    ]
    variance_ratios = [
        result["variance_ratio"]
        for result in results
        if result["variance_ratio"] is not None
    ]
    improvements = [
        result["tv_improvement_over_demographics"]
        for result in results
        if result.get("tv_improvement_over_demographics") is not None
    ]
    return {
        "items": len(results),
        "mean_tv": stats.mean(tvs),
        "mean_js": stats.mean(jss),
        "mean_variance_ratio": stats.mean(variance_ratios),
        "mean_tv_improvement_over_demographics": stats.mean(improvements),
        "items_beating_demographics": sum(1 for value in improvements if value > 0),
        "items_with_demographics_baseline": len(improvements),
        "per_item": results,
        "caveat": (
            "Group-level alignment with a supplied human distribution. It does "
            "not establish representativeness, and a mean match can hide a "
            "variance collapse."
        ),
    }


def load_items(path: str | Path) -> list[BenchmarkItem]:
    """Load benchmark items from JSON.

    Accepted shape: a list of objects with ``item_id``, ``group``,
    ``options``, ``human`` and ``synthetic``. ``demographics_baseline`` is
    optional. The loader validates the distributions are non-negative and that
    at least one side is non-empty; it does not silently renormalise them.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("items", [])
    if not isinstance(raw, list):
        raise ValueError("benchmark JSON must be a list or an object with 'items'")
    items: list[BenchmarkItem] = []
    for index, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"benchmark item {index} is not an object")
        human = row.get("human") or {}
        synthetic = row.get("synthetic") or {}
        if not human or not synthetic:
            raise ValueError(
                f"benchmark item {index} needs non-empty 'human' and 'synthetic' distributions"
            )
        for name, distribution in (("human", human), ("synthetic", synthetic)):
            if any(float(value) < 0 for value in distribution.values()):
                raise ValueError(f"benchmark item {index} has a negative {name} value")
        items.append(
            BenchmarkItem(
                item_id=str(row.get("item_id") or f"item-{index}"),
                group=str(row.get("group") or "all"),
                question=str(row.get("question") or ""),
                options=tuple(row.get("options") or ()),
                human={str(key): float(value) for key, value in human.items()},
                synthetic={
                    str(key): float(value) for key, value in synthetic.items()
                },
                demographics_baseline=(
                    {
                        str(key): float(value)
                        for key, value in (row.get("demographics_baseline") or {}).items()
                    }
                    or None
                ),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return items


def group_summary(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-item results by ``group`` with equal item weighting."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(result["group"], []).append(result)
    rows = []
    for group, items in sorted(grouped.items()):
        tvs = [item["tv_distance"] for item in items if item["tv_distance"] is not None]
        rows.append(
            {
                "group": group,
                "items": len(items),
                "mean_tv": stats.mean(tvs),
                "min_tv": min(tvs) if tvs else None,
                "max_tv": max(tvs) if tvs else None,
            }
        )
    return rows
