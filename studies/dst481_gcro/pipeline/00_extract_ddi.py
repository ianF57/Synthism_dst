"""Extract real GCRO QoL 7 marginal distributions from the DataFirst DDI JSON.

The DDI export carries, for every variable, the unweighted category frequencies
for all 13,795 quality-approved interviews.  Those frequencies are the external
benchmark used by this study.  No individual-level record is read, stored or
sent anywhere.

Input : data/gcro_ddi/qols7_ddi.json
Output: data/derived/domains.json, data/derived/covariates.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DDI = ROOT / "data" / "gcro_ddi" / "qols7_ddi.json"
OUT = ROOT / "data" / "derived"
OUT.mkdir(parents=True, exist_ok=True)

MISSING = {
    "fieldwork error",
    "missing due to skip",
    "missing -skip",
    "missing",
    "dont know",
    "don't know",
    "do not know",
    "prefer not to answer",
    "no income/prefer not to answer/dont know",
    "unspecified",
}


def load_vars() -> dict[str, dict]:
    ddi = json.loads(DDI.read_text())
    return {v["name"]: v for v in ddi["variables"]}


def categories(var: dict, keep: set[str] | None = None) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    keep = keep or set()
    for cat in var.get("var_catgry") or []:
        label = (cat.get("labl") or "").strip()
        stats = cat.get("stats") or [{}]
        raw = stats[0].get("value")
        if (label.lower() in MISSING and label not in keep) or raw in (None, "", "0"):
            continue
        try:
            n = int(float(raw))
        except (TypeError, ValueError):
            continue
        if n <= 0:
            continue
        out.append((label, n))
    return out


def distribution(name: str, var: dict, keep: set[str] | None = None) -> dict:
    cats = categories(var, keep)
    total = sum(n for _, n in cats)
    if total == 0:
        raise SystemExit(f"no usable categories for {name}")
    return {
        "variable": name,
        "label": var.get("labl"),
        "n": total,
        "categories": [{"label": lab, "count": n, "p": n / total} for lab, n in cats],
    }


DOMAINS = {
    "D1_life_satisfaction": "q9_9_life",
    "D2_trust_national_government": "q7_11_gov_trust",
    "D3_basic_services_water": "q2_2_water",
    "D4_household_financial_situation": "q9_1_money",
}

COVARIATES = {
    "age": "q14_2_age_recode",
    "sex": "a2_sex",
    "education": "q14_1_education_recode",
    "household_size": "q14_5_people_recode",
    "income_band": "q15_3_income_recode",
    "housing": "a3_dwelling_type_recode",
    "water_source": "q1_4_water",
    "electricity": "Any_electricity",
    "sanitation": "q1_10_toilet_type",
    "language": "q14_9_language",
    "municipality": "municipality_coded",
}


def main() -> None:
    vs = load_vars()
    domains = {k: distribution(k, vs[v]) for k, v in DOMAINS.items()}
    covariates = {k: distribution(k, vs[v]) for k, v in COVARIATES.items()}
    # The "no income / prefer not to answer / don't know" band is a real
    # response category (4,243 records), not a missing value.
    covariates["income_band"] = distribution(
        "income_band",
        vs["q15_3_income_recode"],
        keep={"No income/Prefer not to answer/Dont know"},
    )

    # Employment is a derived three-way variable from the skip logic:
    # working (Q10.2 = Yes), else unemployed and looking (Q10.4 = Yes), else
    # not in the labour force.
    working = dict(categories(vs["q10_2_working"]))
    unemployed = dict(categories(vs["q10_4_unemployed"]))
    n_total = 13795
    n_working = working.get("Yes", 0)
    n_unemployed = unemployed.get("Yes", 0)
    n_nlf = n_total - n_working - n_unemployed
    covariates["employment"] = {
        "variable": "derived_q10_2_q10_4",
        "label": "Employment status (derived from Q10.2 and Q10.4)",
        "n": n_total,
        "categories": [
            {"label": "Employed", "count": n_working, "p": n_working / n_total},
            {"label": "Unemployed and looking for work", "count": n_unemployed, "p": n_unemployed / n_total},
            {"label": "Not in the labour force", "count": n_nlf, "p": n_nlf / n_total},
        ],
    }

    # Coarsened service variables, exactly as the dissertation defines them.
    def collapse(name: str, mapping: list[tuple[str, list[str]]], source: str) -> dict:
        raw = dict(categories(vs[source]))
        counts = {label: 0 for label, _ in mapping}
        other_label = mapping[-1][0]
        for lab, n in raw.items():
            placed = False
            for out_label, members in mapping:
                if lab in members:
                    counts[out_label] += n
                    placed = True
                    break
            if not placed:
                counts[other_label] += n
        total = sum(counts.values())
        return {
            "variable": source,
            "label": name,
            "n": total,
            "categories": [
                {"label": lab, "count": counts[lab], "p": counts[lab] / total}
                for lab, _ in mapping
            ],
        }

    covariates["water_source"] = collapse(
        "Water source (coarsened)",
        [
            ("Piped into dwelling", ["Piped, into the dwelling"]),
            ("Piped into yard", ["Piped, into the yard only"]),
            ("Public tap or street standpipe", ["Street taps or standpipes", "Water tanker or truck"]),
            ("Other source", ["Well or borehole", "Rainwater tank (eg. JoJo tank)", "Flowing river or stream", "Dam, pool or standing water", "Other"]),
        ],
        "q1_4_water",
    )
    covariates["sanitation"] = collapse(
        "Sanitation (coarsened)",
        [
            ("Flush toilet connected to sewer", ["Flush toilet connected to sewage system"]),
            ("Flush septic or chemical toilet", ["Flush toilet with septic tank", "Chemical toilet"]),
            ("Pit latrine", ["Pit latrine with ventilation pipe (VIP)", "Pit latrine without ventilation pipe"]),
            ("Other or no access", ["Bucket toilet", "Communal toilet", "Neighbours toilet", "No access to toilet", "Other"]),
        ],
        "q1_10_toilet_type",
    )
    covariates["electricity"] = collapse(
        "Electricity access (coarsened)",
        [
            ("Has electricity", ["Some form of electricity"]),
            ("No electricity", ["No form of electricity"]),
        ],
        "Any_electricity",
    )
    covariates["housing"] = collapse(
        "Dwelling type (coarsened)",
        [
            ("Formal dwelling", ["Formal"]),
            ("Informal dwelling", ["Informal"]),
            ("Other", ["Other"]),
        ],
        "a3_dwelling_type_recode",
    )

    # Area cluster is a deterministic coarsening of municipality: the three
    # metropolitan municipalities versus the six district municipalities.
    muni = {c["label"]: c for c in covariates["municipality"]["categories"]}
    metros = ["City of Ekurhuleni", "City of Johannesburg", "City of Tshwane"]
    n_metro = sum(muni[m]["count"] for m in metros if m in muni)
    n_total_m = covariates["municipality"]["n"]
    covariates["area_cluster"] = {
        "variable": "derived_municipality_coded",
        "label": "Area cluster (metropolitan vs district municipality)",
        "n": n_total_m,
        "categories": [
            {"label": "Metropolitan municipality", "count": n_metro, "p": n_metro / n_total_m},
            {"label": "District municipality", "count": n_total_m - n_metro, "p": (n_total_m - n_metro) / n_total_m},
        ],
    }

    (OUT / "domains.json").write_text(json.dumps(domains, indent=2, ensure_ascii=False))
    (OUT / "covariates.json").write_text(json.dumps(covariates, indent=2, ensure_ascii=False))

    print("DOMAINS")
    for k, d in domains.items():
        print(f"  {k}: n={d['n']}")
        for c in d["categories"]:
            print(f"      {c['label']:45s} {c['count']:5d}  {c['p']:.4f}")
    print("\nCOVARIATES")
    for k, d in covariates.items():
        print(f"  {k}: {len(d['categories'])} categories, n={d['n']}")


if __name__ == "__main__":
    main()
