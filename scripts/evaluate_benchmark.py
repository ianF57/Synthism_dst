#!/usr/bin/env python
"""Phase 3 human-fidelity scoring.

Reads group-level benchmark items and reports distributional alignment. The
input format is documented in ``synthsim.evaluation.benchmark.load_items``.

    python scripts/evaluate_benchmark.py --items my_items.json --out out.json

This does not download SimBench or any other benchmark. Those datasets have
their own licences and schemas; download and map them deliberately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim.evaluation import benchmark  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", default="results/evaluation/benchmark.json")
    args = parser.parse_args(argv)

    raw = json.loads(Path(args.items).read_text(encoding="utf-8"))
    items = benchmark.load_items(args.items)
    result = benchmark.evaluate_items(items)
    result["status"] = "DESCRIPTIVE"
    result["is_fixture"] = bool(
        isinstance(raw, dict) and raw.get("is_fixture") is True
    )
    if isinstance(raw, dict) and raw.get("notice"):
        result["notice"] = raw["notice"]
    result["groups"] = benchmark.group_summary(result["per_item"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("items", "mean_tv", "mean_js", "mean_variance_ratio", "items_beating_demographics")}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
