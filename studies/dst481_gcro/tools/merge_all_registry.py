"""Merge every processed artefact into results/registry.json.

The registry is the single source of truth for the numeric QA gate.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "results" / "registry.json"
PROC = ROOT / "results" / "processed"


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}." if prefix else f"{k}."))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = obj
    return out


def main() -> None:
    reg = json.loads(REG.read_text())
    for name, prefix in [
        ("profile_checks.json", "profile_checks."),
        ("subgroups.json", "subgroups."),
        ("verifier_metrics.json", "verifier."),
        ("privacy.json", "privacy."),
    ]:
        p = PROC / name
        if p.exists():
            for k, v in flatten(json.loads(p.read_text())).items():
                reg[prefix + k] = v

    # Category distributions and per-domain metrics.
    for name, prefix in [("distributions.csv", "dist."), ("domain_metrics.csv", "metrics.")]:
        p = PROC / name
        if p.exists():
            for row in csv.DictReader(p.open()):
                key = f"{prefix}{row.get('domain')}.{row.get('seed')}.{row.get('condition')}"
                if "category" in row:
                    key += f".{row['category']}"
                    for k in ("p",):
                        if row.get(k):
                            reg[f"{key}.{k}"] = float(row[k])
                else:
                    for k, v in row.items():
                        if k in ("domain", "seed", "condition"):
                            continue
                        try:
                            reg[f"{key}.{k}"] = float(v)
                        except (TypeError, ValueError):
                            reg[f"{key}.{k}"] = v

    # Run manifest values.
    man = ROOT / "results" / "raw" / "formal_deepseek_manifest.json"
    if not man.exists():
        man = ROOT / "results" / "raw" / "formal_manifest.json"
    if man.exists():
        for k, v in flatten(json.loads(man.read_text())).items():
            reg[f"run.{k}"] = v

    # Design constants and quoted survey facts.
    reg.update({
        "design.agents_per_seed": 300,
        "design.seeds": [1000, 1001, 1002],
        "design.oracle_draws": 1000,
        "design.confidence": 0.95,
        "design.verifier_claims": 200,
        "design.verifier_supported": 100,
        "design.interviews": 13795,
        "design.wards": 529,
        "design.temperature": 0.7,
        "design.top_p": 0.95,
        "design.max_tokens": 512,
        "design.concurrency": 8,
        "design.seed_1000": 1000,
        "design.seed_1001": 1001,
        "design.seed_1002": 1002,
        "benchmark.D1.satisfied_or_very": 0.653,
        "benchmark.D1.dissatisfied_or_very": 0.229,
        "benchmark.D2.distrust_or_strongly": 0.692,
        "benchmark.D2.trust_or_strongly": 0.143,
        "benchmark.D2.neither": 0.164,
        "benchmark.D3.satisfied_or_very": 0.779,
        "benchmark.D3.dissatisfied_or_very": 0.159,
        "benchmark.D4.satisfied_or_very": 0.178,
        "benchmark.D4.dissatisfied_or_very": 0.754,
        "benchmark.D4.dissatisfied": 0.458,
        "benchmark.D4.very_dissatisfied": 0.296,
        "benchmark.D4.neutral": 0.068,
    })
    REG.write_text(json.dumps(reg, indent=2, ensure_ascii=False))
    print(f"registry keys: {len(reg)}")


if __name__ == "__main__":
    main()
