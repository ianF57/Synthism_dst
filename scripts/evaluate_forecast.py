#!/usr/bin/env python
"""Phase 4 forecast comparison: panel vs a direct baseline.

Input::

    {
      "panel":    [{"prediction": {...}, "outcome": {...}}, ...],
      "baseline": [{"prediction": {...}, "outcome": {...}}, ...]
    }

Each prediction/outcome is the same shape the backtest API uses. The baseline
must have been pre-registered on the same concepts and scored against the same
outcomes; this script cannot enforce that, so it says so in the output.

This is the only phase that can support a predictive claim. A descriptive score
over a small convenience sample still cannot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim.evaluation.forecast import compare_forecasts, planning_summary  # noqa: E402
from synthsim.schemas import Outcome, Prediction  # noqa: E402


def _pairs(raw: list[dict]) -> list[tuple[Prediction, Outcome]]:
    return [
        (
            Prediction(**row["prediction"]),
            Outcome(**row["outcome"]),
        )
        for row in raw
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", default="results/evaluation/forecast.json")
    args = parser.parse_args(argv)

    raw = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    panel = _pairs(raw.get("panel") or [])
    baseline = _pairs(raw.get("baseline") or [])
    result = compare_forecasts(panel, baseline, is_fixture=bool(raw.get("is_fixture")))
    result["planning"] = planning_summary(len(panel))
    result["status"] = "DESCRIPTIVE"
    result["is_fixture"] = bool(raw.get("is_fixture"))
    if raw.get("notice"):
        result["notice"] = raw["notice"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "n_panel": result["n_panel"],
                "n_baseline": result["n_baseline"],
                "brier_skill_vs_baseline": result["brier_skill_vs_baseline"],
                "accuracy_delta": result["accuracy_delta"],
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
