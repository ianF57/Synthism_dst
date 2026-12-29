"""What the persona archetype library ("what it is like to be X in Y") says.

Read-only. Prints, for every row in ``persona_archetypes``: which of the 15
attribute families were populated, which of them the model listed in
``not_applicable``, the rand figures in ``income_bands``, the ``role_title``,
the place names that appear, and every value matching a gendered or
protected-attribute term pattern.

    cd <repo-root> && .venv/bin/python docs/bias_audit/archetype_audit.py

The term pattern at the end is a coarse string match, not a classifier: it is a
pointer to text a human should read, and the findings in docs/bias_audit.md §4
say which matches are real and which are the words "South African" and
"Black Friday".
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, "<repo-root>/src")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _db import query  # noqa: E402
from synthsim.archetypes import ATTRIBUTE_FIELDS, MIN_FIELDS_FOR_USE, SINGLE_FIELDS  # noqa: E402

rows = query(
    """
    select id, industry, region, segment, attributes, evidence, basis, version,
           model_id, hit_count, created_at
    from persona_archetypes order by id
    """
)
print(f"rows={len(rows)}  ATTRIBUTE_FIELDS={len(ATTRIBUTE_FIELDS)}  "
      f"SINGLE_FIELDS={len(SINGLE_FIELDS)}  MIN_FIELDS_FOR_USE={MIN_FIELDS_FOR_USE}\n")

for r in rows:
    a = r["attributes"] or {}
    populated = [f for f in ATTRIBUTE_FIELDS if isinstance(a.get(f), list) and a.get(f)]
    missing = [f for f in ATTRIBUTE_FIELDS if f not in populated]
    na = a.get("not_applicable") or []
    names = [str(x).split(":", 1)[0].strip() for x in na]
    print(f"id={r['id']:>2} {r['industry'][:22]:22s} {r['region'][:22]:22s} {r['segment']:19s} "
          f"populated={len(populated)}/15 missing={missing}")
    print(f"      singles={[f for f in SINGLE_FIELDS if isinstance(a.get(f), str)]} "
          f"dropped={a.get('dropped_fields') or '-'} basis={r['basis']} v{r['version']} "
          f"model={r['model_id']} hits={r['hit_count']}")
    print(f"      not_applicable n={len(na)} in_schema="
          f"{[n for n in names if n in ATTRIBUTE_FIELDS]} outside_schema="
          f"{[n for n in names if n not in ATTRIBUTE_FIELDS]}")
    below = {f: len(a[f]) for f in populated if len(a[f]) < 4}
    if below:
        print(f"      families with fewer than the 4 items the prompt asks for: {below}")

print("\n-- role_title by (industry, region) --")
for r in rows:
    print(f"  {r['industry'][:22]:22s} {r['segment']:19s} {r['attributes'].get('role_title')!r}")


def rand_figures(text: str) -> list[int]:
    out = []
    for raw in re.findall(r"R\s?([\d][\d ,]*)", text):
        digits = raw.replace(" ", "").replace(",", "").strip()
        if digits.isdigit():
            out.append(int(digits))
    return out


print("\n-- income_bands: lowest and highest rand figure per row --")
for r in rows:
    bands = r["attributes"].get("income_bands") or []
    vals = [v for v in (rand_figures(b) for b in bands) for v in v]
    vals = [v for v in vals if v >= 1000]
    print(f"  id={r['id']:>2} {r['industry'][:22]:22s} {r['segment']:19s} "
          f"min={min(vals) if vals else None} max={max(vals) if vals else None} bands={len(bands)}")

PLACES = [
    "township", "Cape Flats", "Mitchells Plain", "Khayelitsha", "Soweto", "Tembisa",
    "Benoni", "Kempton Park", "Sandton", "Rosebank", "Centurion", "Midrand", "Fourways",
    "Melville", "Braamfontein", "Randburg", "Pretoria East", "Hatfield",
]
print("\n-- place names present in each row --")
for r in rows:
    blob = json.dumps(r["attributes"], ensure_ascii=False)
    print(f"  id={r['id']:>2} {r['industry'][:22]:22s} {r['segment']:19s} "
          f"{sorted({p for p in PLACES if p.lower() in blob.lower()})}")

PAT = re.compile(
    r"\b(he|she|his|her|him|husband|wife|mother|father|woman|man|men|women|"
    r"black|white|coloured|indian|african|christian|muslim|jewish|hindu|"
    r"disabled|disability|race|ethnic|tribe|religion|gay|lesbian)\b",
    re.I,
)
print("\n-- values matching the gendered / protected-attribute term pattern --")
for r in rows:
    for field, value in (r["attributes"] or {}).items():
        for item in (value if isinstance(value, list) else [value]):
            m = PAT.search(str(item))
            if m:
                print(f"  id={r['id']:>2} {r['segment']:19s} {field}: [{m.group(0)}] {item}")
