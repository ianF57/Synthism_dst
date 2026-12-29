"""Compare generated profile marginals with the DDI marginals."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
COV = ROOT / "data" / "derived" / "covariates.json"
OUT = ROOT / "results" / "processed" / "profile_checks.json"


def main() -> None:
    cov = json.loads(COV.read_text())
    profiles = []
    for f in sorted(RAW.glob("profiles_seed*.json")):
        profiles.extend(json.loads(f.read_text()))
    out = {"n_profiles": len(profiles), "tv": {}}
    for key, meta in cov.items():
        gen = Counter(p[key] for p in profiles)
        n = sum(gen.values())
        tv = 0.0
        for c in meta["categories"]:
            tv += abs(gen.get(c["label"], 0) / n - c["p"])
        out["tv"][key] = tv / 2
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
