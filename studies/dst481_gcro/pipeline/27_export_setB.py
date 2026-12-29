"""Export the blind Set B annotation file from real C0 agent reasons."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from pipeline.study import DOMAIN_ORDER

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw" / "formal_deepseek.jsonl"
PASSAGES = ROOT / "data" / "derived" / "context_passages.json"
OUT = ROOT / "annotation" / "verifier_setB_blind.csv"


def main() -> None:
    rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("condition") == "C0" and r.get("parse_status") == "ok"]
    passages = {p["domain"]: p for p in json.loads(PASSAGES.read_text())}
    rng = random.Random(20261116)
    picked = []
    for domain in DOMAIN_ORDER:
        pool = [r for r in rows if r["domain"] == domain]
        picked.extend(rng.sample(pool, min(50, len(pool))))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "domain", "claim", "passage", "source", "page", "label"])
        for i, r in enumerate(picked, 1):
            p = passages[r["domain"]]
            w.writerow([
                f"B{i:03d}",
                r["domain"],
                r["parsed_reason"] or "",
                p["text"],
                p["source"],
                p["page"],
                "[PENDING HUMAN ANNOTATION: VERIFIER SET B]",
            ])
    print(f"{len(picked)} rows -> {OUT}")


if __name__ == "__main__":
    main()
