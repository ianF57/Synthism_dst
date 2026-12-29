#!/usr/bin/env python
"""Phase 5 report-usefulness scoring.

Reads a JSON list of human ratings and reports per-dimension means, inter-rater
reliability and the paired decision comparison. It never substitutes a model
judge for a human rating.

    python scripts/evaluate_usability.py --ratings ratings.json --out out.json

Each rating row::

    {"condition": "simulation", "rater_id": "r1", "item_id": "report-1",
     "dimension": "clarity", "score": 4, "decision_changed": false}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim.evaluation import usability  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--out", default="results/evaluation/usability.json")
    args = parser.parse_args(argv)

    raw = json.loads(Path(args.ratings).read_text(encoding="utf-8"))
    rows = raw.get("ratings") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise SystemExit("ratings JSON must be a list or an object with 'ratings'")
    result = usability.summary(rows)
    result["status"] = "DESCRIPTIVE"
    if isinstance(raw, dict):
        result["is_fixture"] = bool(raw.get("is_fixture"))
        if raw.get("notice"):
            result["notice"] = raw["notice"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
