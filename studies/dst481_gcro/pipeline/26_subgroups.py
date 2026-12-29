"""Exploratory municipality-level summaries for the C1 condition.

Computes per-municipality Jensen-Shannon divergence (base-2) against the
provincial GCRO QoL 7 benchmark for each domain using the primary
deepseek-v4.1-flash trace (`results/raw/formal_deepseek.jsonl`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline.study import load

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE = ROOT / "results" / "raw" / "formal_deepseek.jsonl"
OUT = ROOT / "results" / "processed" / "subgroups.json"

SLUG = {
    "City of Johannesburg": "joburg",
    "City of Ekurhuleni": "ekurhuleni",
    "City of Tshwane": "tshwane",
    "Emfuleni": "emfuleni",
    "Lesedi": "lesedi",
    "Midvaal": "midvaal",
    "Merafong": "merafong",
    "Mogale City": "mogale",
    "Rand West": "randwest",
}


def js(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    p = (p + eps) / (1.0 + eps * len(p))
    q = (q + eps) / (1.0 + eps * len(q))
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a * np.log2(a / b)))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def compute_subgroups(rows: list[dict], domains: dict, condition: str = "C1") -> dict:
    filtered = [
        r for r in rows
        if r.get("parse_status") == "ok" and r.get("condition") == condition
    ]
    out: dict[str, dict] = {}
    for muni, slug in SLUG.items():
        sub = [r for r in filtered if r["profile"]["municipality"] == muni]
        if not sub:
            continue
        vals: list[float] = []
        per_domain: dict[str, float] = {}
        for d, meta in domains.items():
            sub_d = [r for r in sub if r["domain"] == d]
            if not sub_d:
                continue
            cats = [c["label"] for c in meta["categories"]]
            p = np.array([c["p"] for c in meta["categories"]], dtype=float)
            q = np.array(
                [sum(1 for r in sub_d if r["parsed_category"] == c) / len(sub_d) for c in cats],
                dtype=float,
            )
            d_js = js(p, q)
            per_domain[d] = d_js
            vals.append(d_js)
        life = Counter(r["parsed_category"] for r in sub if r["domain"] == "D1_life_satisfaction")
        mode = life.most_common(1)[0][0] if life else ""
        out[slug] = {
            "municipality": muni,
            "n_profiles": len({(r["seed"], r["agent_id"]) for r in sub}),
            "n": len({r["agent_id"] for r in sub}),
            "responses": len(sub),
            "mean_js": float(np.mean(vals)) if vals else float("nan"),
            "domain_js": per_domain,
            "mode_life": mode,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=str(DEFAULT_TRACE))
    ap.add_argument("--condition", default="C1")
    args = ap.parse_args()
    trace_path = Path(args.trace)
    if not trace_path.is_absolute():
        trace_path = ROOT / trace_path
    rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    domains, _ = load()
    out = compute_subgroups(rows, domains, condition=args.condition)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
