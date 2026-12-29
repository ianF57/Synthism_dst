#!/usr/bin/env python
"""Phase 2 board-dynamics report for one or more traces.

This computes the social metrics from saved traces. It does not fetch public
platform data: that is an input the study must supply, and the script accepts it
as a reference JSON so the comparison is visible rather than implied.

    python scripts/evaluate_boards.py --trace results/poc/runs/run_x/trace.json --table
    python scripts/evaluate_boards.py --trace with.json \
        --without-interaction without.json --out results/evaluation/boards.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim.evaluation import dynamics  # noqa: E402
from synthsim.evaluation.report import evaluate_trace  # noqa: E402
from synthsim.schemas import Trace  # noqa: E402


def _load(path: str) -> Trace:
    return Trace(**json.loads(Path(path).read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--without-interaction", help="a no-interaction trace")
    parser.add_argument("--reference", help="JSON reference distributions")
    parser.add_argument("--out", default="results/evaluation/boards.json")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args(argv)

    trace = _load(args.trace)
    reference = (
        json.loads(Path(args.reference).read_text(encoding="utf-8"))
        if args.reference
        else None
    )
    evaluation = evaluate_trace(trace, reference=reference)
    result = {
        "status": "DESCRIPTIVE",
        "run_id": trace.run_id,
        "social": dynamics.social_report(trace),
        "evaluation": evaluation.model_dump(mode="json"),
        "caveat": (
            "Board metrics are properties of a synthetic trace. A resemblance to a "
            "real platform is not evidence that the simulation reproduces it."
        ),
    }
    if args.without_interaction:
        without = _load(args.without_interaction)
        result["interaction_ablation"] = dynamics.interaction_ablation(
            trace, without
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.table:
        print(f"boards: {result['social']['boards']['turns']} turns")
        for platform, metrics in result["social"]["boards"]["boards"].items():
            print(
                f"  {platform:<12} turns={metrics['turns']:>3} "
                f"gini={metrics['engagement_gini']} "
                f"depth={metrics['max_depth']} "
                f"stance_mean={metrics['stance_mean']}"
            )
        print("separation:", json.dumps(result["social"]["board_separation"], indent=2))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
