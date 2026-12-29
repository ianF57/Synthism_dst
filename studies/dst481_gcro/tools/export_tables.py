"""Export the key result tables as CSV for the appendix and audit."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "results" / "processed"
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def copy(name: str, out: str) -> None:
    src = PROC / name
    if src.exists():
        shutil.copy(src, OUT / out)


def json_rows(name: str, out: str, prefix: str = "") -> None:
    src = PROC / name
    if not src.exists():
        return
    data = json.loads(src.read_text())
    rows = []
    for k, v in data.items():
        if isinstance(v, dict):
            row = {"key": k}
            for kk, vv in v.items():
                if not isinstance(vv, (dict, list)):
                    row[kk] = vv
            rows.append(row)
        elif not isinstance(v, list):
            rows.append({"key": k, "value": v})
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with (OUT / out).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def main() -> None:
    copy("decision_table.csv", "T-R3_primary_decisions.csv")
    copy("domain_metrics.csv", "T-R4_diversity_metrics.csv")
    copy("baseline_metrics.csv", "T-R2_baselines.csv")
    copy("paired_deltas.csv", "T-R7_per_seed_deltas.csv")
    copy("oracle_floor.csv", "T-R2_oracle_floor.csv")
    json_rows("profile_checks.json", "T-R1_profile_margins.csv")
    json_rows("subgroups.json", "T-R6_subgroups.csv")
    json_rows("privacy.json", "T-R9_privacy.csv")
    v = PROC / "verifier_metrics.json"
    if v.exists():
        d = json.loads(v.read_text())
        rows = []
        for k in ("llm", "flag_all", "flag_none", "random", "lexical"):
            row = {"classifier": k}
            row.update({kk: vv for kk, vv in d.get(k, {}).items() if not isinstance(vv, (dict, list))})
            rows.append(row)
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with (OUT / "T-R8_verifier.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print("tables exported to", OUT)


if __name__ == "__main__":
    main()
