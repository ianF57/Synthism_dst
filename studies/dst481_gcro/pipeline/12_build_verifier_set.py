"""Build verifier Set A from the public GCRO corpus.

The verifier sees one claim and one passage.  Supported claims are factual
sentences from the passage.  Contradicted claims alter a number, reverse a
comparative or swap a municipality.  The label is stored only in this file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "derived" / "corpus.json"
OUT = ROOT / "annotation" / "verifier_setA.jsonl"

MUNIS = [
    "City of Johannesburg", "City of Ekurhuleni", "City of Tshwane",
    "Emfuleni", "Lesedi", "Midvaal", "Merafong", "Mogale City", "Rand West",
]
LEAK = [
    "life as a whole", "trust the current leaders", "water you currently have access",
    "amount of money you have available", "very satisfied", "very dissatisfied",
    "strongly trust", "strongly distrust", "neither satisfied nor dissatisfied",
]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 60 <= len(s.strip()) <= 320]


def domain_for(source: str) -> str:
    s = source.upper()
    if "BASIC SERVICES" in s or "ENVIRONMENT" in s:
        return "D3_basic_services_water"
    if "GOVERNMENT PERFORMANCE" in s:
        return "D2_trust_national_government"
    if "INCLUSIVE ECONOMIES" in s or "POVERTY" in s:
        return "D4_household_financial_situation"
    return "D1_life_satisfaction"


def paraphrase(s: str) -> str:
    s = re.sub(r"^FINDINGS FROM THE GCRO’S QUALITY OF LIFE SURVEY 7 \(2023/24\)\s*", "", s, flags=re.I)
    s = s.replace("respondents", "people").replace("QoL 7 (2023/24)", "the 2023/24 survey")
    return s.strip()


def corrupt(s: str) -> str | None:
    m = re.search(r"(\d+(?:\.\d+)?)%", s)
    if m:
        val = float(m.group(1))
        new = val + 10 if val <= 60 else val - 10
        new_s = f"{new:.0f}" if new == int(new) else f"{new:.1f}"
        return s[: m.start()] + new_s + "%" + s[m.end():]
    for a, b in [("highest", "lowest"), ("lowest", "highest"), ("more", "less"), ("less", "more")]:
        if a in s:
            return s.replace(a, b, 1)
    for muni in MUNIS:
        if muni in s:
            other = MUNIS[(MUNIS.index(muni) + 3) % len(MUNIS)]
            return s.replace(muni, other, 1)
    return None


def main() -> None:
    docs = json.loads(CORPUS.read_text())
    row_pool = []
    seen = set()
    for d in docs:
        low = d["text"].lower()
        if any(x in low for x in LEAK):
            continue
        if "doi.org" in low or "http" in low:
            continue
        for sent in sentences(d["text"]):
            key = re.sub(r"\W+", "", sent.lower())[:80]
            if key in seen:
                continue
            if any(k in low for k in ["foreword", "pleasure", "appreciation", "acknowledg", "thank", "copyright"]):
                continue
            transformable = (
                bool(re.search(r"\d+(?:\.\d+)?%", sent))
                or any(k in sent for k in ["highest", "lowest", "more", "less"])
                or any(m in sent for m in MUNIS)
            )
            if not transformable:
                continue
            if corrupt(sent) is None:
                continue
            seen.add(key)
            row_pool.append((d, sent))
    # Take a balanced spread across domains.
    by_domain: dict[str, list] = {}
    for d, sent in row_pool:
        by_domain.setdefault(domain_for(d["source"]), []).append((d, sent))
    target = 100
    picked = []
    per = target // max(len(by_domain), 1)
    for domain, items in by_domain.items():
        picked.extend((domain, d, s) for d, s in items[: max(per, 12)])
    picked = picked[:target]
    rows = []
    for domain, d, sent in picked:
        supported = paraphrase(sent)
        rows.append({
            "id": f"A{len(rows):03d}", "domain": domain, "passage_id": d["id"],
            "source": d["source"], "page": d["page"], "passage": d["text"],
            "claim": supported, "label": 1,
        })
        bad = corrupt(sent)
        if bad:
            rows.append({
                "id": f"A{len(rows):03d}", "domain": domain, "passage_id": d["id"],
                "source": d["source"], "page": d["page"], "passage": d["text"],
                "claim": paraphrase(bad), "label": 0,
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"{len(rows)} claims; supported={sum(r['label'] for r in rows)}; contradicted={sum(1-r['label'] for r in rows)}")
    from collections import Counter
    print(Counter(r["domain"] for r in rows))
    for r in rows[:3]:
        print(r["label"], "|", r["claim"][:160])


if __name__ == "__main__":
    main()
