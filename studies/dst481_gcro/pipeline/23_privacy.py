"""Privacy-by-design checks over the generated profiles and prompts.

These are design tests, not a legal opinion.  The linkage probe is
synthetic-to-synthetic because no construction microdata are held.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "processed" / "privacy.json"

QI = ["age", "sex", "education", "employment", "household_size", "income_band",
      "housing", "water_source", "electricity", "sanitation", "language", "municipality"]


def k_anonymity(profiles: list[dict], keys: list[str]) -> dict:
    groups = Counter(tuple(p[k] for k in keys) for p in profiles)
    ks = list(groups.values())
    return {
        "n": len(profiles),
        "n_classes": len(groups),
        "min_k": min(ks),
        "median_k": sorted(ks)[len(ks) // 2],
        "max_k": max(ks),
        "share_k1": sum(1 for k in ks if k == 1) / len(ks),
        "share_k_lt5": sum(1 for k in ks if k < 5) / len(ks),
    }


def generalise(p: dict) -> dict:
    age = p["age"]
    if age in ("18-19", "20-24", "25-29"):
        age_g = "18-29"
    elif age in ("30-34", "35-39"):
        age_g = "30-39"
    elif age in ("40-44", "45-49"):
        age_g = "40-49"
    elif age in ("50-54", "55-59"):
        age_g = "50-59"
    else:
        age_g = "60+"
    inc = p["income_band"]
    if inc in ("R1 - R800", "R801 - R3 200"):
        inc_g = "Low"
    elif inc == "R3 201 - R12 800":
        inc_g = "Middle"
    elif inc in ("R12 801 - R25 600", "R25 601 - R51 200"):
        inc_g = "Upper-middle"
    elif inc == "R51 201 and more":
        inc_g = "High"
    else:
        inc_g = "Not stated"
    edu = p["education"]
    if edu in ("No education", "Primary only", "Secondary incomplete"):
        edu_g = "School incomplete"
    elif edu == "Matric":
        edu_g = "Matric"
    else:
        edu_g = "Post-school"
    return {
        "age": age_g, "sex": p["sex"], "education": edu_g,
        "employment": p["employment"], "household_size": p["household_size"],
        "income_band": inc_g, "housing": p["housing"],
        "water_source": p["water_source"], "electricity": p["electricity"],
        "sanitation": p["sanitation"], "municipality": p["area_cluster"],
    }


def scans() -> dict:
    id_re = re.compile(r"(?<![\d.])\d{13}(?![\d.])")
    phone_re = re.compile(r"(?<![\d.])(?:\+27|0)\d{9}(?![\d.])")
    email_re = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    url_re = re.compile(r"https?://\S+")
    files = list(RAW.glob("*.jsonl"))
    counts = Counter()
    for f in files:
        for line in f.read_text(errors="ignore").splitlines():
            counts["lines"] += 1
            try:
                row = json.loads(line)
            except Exception:
                continue
            text = json.dumps(
                {k: row.get(k) for k in ("raw_output", "parsed_reason", "profile")},
                ensure_ascii=False,
            )
            counts["id13"] += len(id_re.findall(text))
            counts["phone"] += len(phone_re.findall(text))
            counts["email"] += len(email_re.findall(text))
            counts["url"] += len(url_re.findall(text))
    return dict(counts)


def main() -> None:
    target_seeds = {1000, 1001, 1002}
    files = [RAW / f"profiles_seed{s}.json" for s in sorted(target_seeds)]
    files = [f for f in files if f.exists()]
    profiles = []
    for f in files:
        profiles.extend(json.loads(f.read_text()))
    if not profiles:
        raise SystemExit("no profiles found")
    full = k_anonymity(profiles, QI)
    gen = [generalise(p) for p in profiles]
    gen_keys = ["age", "sex", "education", "employment", "household_size",
                "income_band", "housing", "water_source", "electricity",
                "sanitation", "municipality"]
    reduced = k_anonymity(gen, gen_keys)
    ladder = {}
    for label, keys in [
        ("age_sex", ["age", "sex"]),
        ("age_sex_employment", ["age", "sex", "employment"]),
        ("plus_income", ["age", "sex", "employment", "income_band"]),
        ("plus_municipality", ["age", "sex", "employment", "income_band", "municipality"]),
        ("plus_education_housing", ["age", "sex", "employment", "income_band", "municipality", "education", "housing"]),
    ]:
        ladder[label] = k_anonymity(gen, keys)

    # Synthetic-to-synthetic exact linkage: how many seed-1000 profiles have an
    # exact quasi-identifier twin in the other seeds?
    by_seed = {}
    for f in files:
        seed = int(f.stem.replace("profiles_seed", ""))
        by_seed[seed] = json.loads(f.read_text())
    seeds = sorted(by_seed)
    base = by_seed[seeds[0]]
    others = [p for s in seeds[1:] for p in by_seed[s]]
    other_keys = {tuple(p[k] for k in QI) for p in others}
    linked = sum(1 for p in base if tuple(p[k] for k in QI) in other_keys)
    linkage_rate = linked / len(base) if base else 0.0

    passages = json.loads((ROOT / "data" / "derived" / "context_passages.json").read_text())
    leak_phrases = [
        "life as a whole", "trust the current leaders", "water you currently have access",
        "amount of money you have available", "very satisfied", "very dissatisfied",
        "strongly trust", "strongly distrust", "neither satisfied nor dissatisfied",
    ]
    passage_leaks = {
        p["id"]: [ph for ph in leak_phrases if ph in p["text"].lower()]
        for p in passages
    }

    result = {
        "n_profiles": len(profiles),
        "seed_files": [f.name for f in files],
        "quasi_identifiers_full": QI,
        "k_full": full,
        "k_generalised": reduced,
        "k_suppression_ladder": ladder,
        "passage_leak_scan": {
            "phrases_checked": leak_phrases,
            "passages_with_hits": {k: v for k, v in passage_leaks.items() if v},
            "n_passages": len(passages),
        },
        "synthetic_linkage_rate": linkage_rate,
        "synthetic_linkage_note": "Exact quasi-identifier match between the first seed and the other seeds; no real construction records are held.",
        "identifier_scan": scans(),
        "egress": {
            "endpoint": "https://opencode.ai/inference/go/openai/v1",
            "payload": "synthetic profiles and public GCRO passages only",
            "raw_survey_records_sent": False,
        },
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
