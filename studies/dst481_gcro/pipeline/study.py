"""Profiles, prompts and parsing for the DST481 C0/C1 study."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"

DOMAIN_ORDER = [
    "D1_life_satisfaction",
    "D2_trust_national_government",
    "D3_basic_services_water",
    "D4_household_financial_situation",
]

DOMAIN_QUESTIONS = {
    "D1_life_satisfaction": "How satisfied are you with your life AS A WHOLE these days?",
    "D2_trust_national_government": "How much do you trust the current leaders of our government?",
    "D3_basic_services_water": "How satisfied are you with the water you currently have access to?",
    "D4_household_financial_situation": (
        "I am now going to ask you a few questions about your life. Can you tell me how "
        "satisfied or dissatisfied you are with the following part of your life: the amount "
        "of money you have available to you personally?"
    ),
}

DOMAIN_SHORT = {
    "D1_life_satisfaction": "life satisfaction",
    "D2_trust_national_government": "trust in national government",
    "D3_basic_services_water": "satisfaction with water services",
    "D4_household_financial_situation": "satisfaction with the money available to you",
}

NEUTRAL_TEXT = (
    "Gauteng is one of the nine provinces of South Africa. It is a landlocked province "
    "that lies on the Highveld and is bordered by several other provinces. The province "
    "has a temperate climate with summer rainfall and cool, dry winters. Its landscape "
    "is mostly grassland with scattered trees and rocky ridges. The province contains "
    "a network of roads, rail lines and public institutions that connect its towns and "
    "cities. Public services are organised by national, provincial and local government. "
    "The survey is conducted every two years and asks adult residents about their "
    "circumstances and views. Participation is voluntary and responses are anonymised. "
    "The questionnaire is administered face to face by trained fieldworkers. The data "
    "are used for research and planning. The information in this passage describes the "
    "survey setting and does not describe any particular respondent."
)


def load() -> tuple[dict, dict]:
    domains = json.loads((DERIVED / "domains.json").read_text())
    covariates = json.loads((DERIVED / "covariates.json").read_text())
    return domains, covariates


def sample_profiles(n: int, seed: int) -> list[dict]:
    _, cov = load()
    rng = np.random.default_rng(seed)

    def draw(key: str) -> str:
        cats = cov[key]["categories"]
        p = np.array([c["p"] for c in cats], dtype=float)
        p = p / p.sum()
        return str(rng.choice([c["label"] for c in cats], p=p))

    municipalities = {c["label"] for c in cov["municipality"]["categories"]}
    metros = {"City of Ekurhuleni", "City of Johannesburg", "City of Tshwane"}
    profiles = []
    for i in range(n):
        while True:
            age = draw("age")
            education = draw("education")
            if age == "18-19" and education == "More":
                continue
            break
        muni = draw("municipality")
        if muni not in municipalities:
            muni = "City of Johannesburg"
        profiles.append(
            {
                "agent_id": f"A{i:04d}",
                "age": age,
                "sex": draw("sex"),
                "education": education,
                "employment": draw("employment"),
                "household_size": draw("household_size"),
                "income_band": draw("income_band"),
                "housing": draw("housing"),
                "water_source": draw("water_source"),
                "electricity": draw("electricity"),
                "sanitation": draw("sanitation"),
                "language": draw("language"),
                "municipality": muni,
                "area_cluster": "Metropolitan municipality" if muni in metros else "District municipality",
            }
        )
    return profiles


def _household_block(p: dict) -> str:
    return (
        f"Your household has {p['household_size']} member(s). "
        f"Monthly household income band: {p['income_band']}. "
        f"Dwelling: {p['housing']}. Water source: {p['water_source']}. "
        f"Electricity: {p['electricity']}. Sanitation: {p['sanitation']}. "
        f"Home language: {p['language']}."
    )


def _municipality_block(p: dict) -> str:
    return f"You live in {p['municipality']} ({p['area_cluster']})."


def _passages_block(passages: list[dict] | None) -> str:
    if not passages:
        return ""
    out = "Public local evidence (provenance shown):\n"
    for i, pas in enumerate(passages, start=1):
        out += f"[{i}] ({pas['source']}, p. {pas['page']}) {pas['text']}\n"
    return out


def _neutral_block(target_chars: int) -> str:
    text = ""
    while len(text) < target_chars:
        text += NEUTRAL_TEXT + " "
    # Cut at the last sentence boundary before the target.
    cut = text[:target_chars]
    if ". " in cut:
        cut = cut[: cut.rfind(". ") + 1]
    return "Neutral background text:\n" + cut


def build_prompt(
    p: dict,
    domain: str,
    condition: str,
    categories: list[str],
    passages: list[dict] | None = None,
) -> str:
    q = DOMAIN_QUESTIONS[domain]
    cat_text = "; ".join(categories)
    common = (
        "You are a synthetic survey respondent in Gauteng, South Africa. "
        "You are not a real person and your answer is used only for research.\n"
        f"Profile: age {p['age']}; sex {p['sex']}; highest education {p['education']}; "
        f"employment status {p['employment']}.\n"
    )
    if condition == "C0":
        context = ""
    elif condition == "C1":
        context = "\nLocal context:\n" + _municipality_block(p) + " " + _household_block(p) + "\n" + _passages_block(passages)
    elif condition == "A1_household":
        context = "\nHousehold context:\n" + _household_block(p) + "\n"
    elif condition == "A2_passages":
        context = "\nDocumentary context:\n" + _passages_block(passages)
    elif condition == "A3_neutral":
        target = len("\nLocal context:\n" + _municipality_block(p) + " " + _household_block(p) + "\n" + _passages_block(passages))
        context = "\n" + _neutral_block(target)
    else:
        raise ValueError(f"unknown condition {condition}")

    return (
        common
        + context
        + f"\nA survey interviewer asks you:\n\"{q}\"\n\n"
        + f"Choose exactly one of these categories: {cat_text}.\n"
        + "Answer as this respondent would, using the information above. "
        + "Do not choose a neutral category unless you judge that it is the most accurate answer.\n"
        + "Return JSON only, with two keys: \"category\" (copy one category exactly) and "
        + "\"reason\" (one short sentence, at most 25 words)."
    )


def parse_response(text: str, categories: list[str]) -> tuple[str | None, str | None, str]:
    raw = (text or "").strip()
    if not raw:
        return None, None, "empty"
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    obj = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None
    if not isinstance(obj, dict):
        # Recover a truncated JSON object: the category is often complete even
        # when the closing brace or the reason is cut off by the token limit.
        m = re.search(r'"category"\s*:\s*"([^"]+)"', raw)
        if m:
            r = re.search(r'"reason"\s*:\s*"([^"]*)', raw)
            cat = m.group(1).strip()
            reason = r.group(1).strip() if r else ""
            if cat in categories:
                return cat, reason, "ok"
        return None, None, "unparseable"
    cat = str(obj.get("category", "")).strip()
    reason = str(obj.get("reason", "")).strip()
    if cat in categories:
        return cat, reason, "ok"
    low = cat.lower()
    for c in categories:
        if c.lower() == low:
            return cat, reason, "ok"
    hits = [c for c in categories if c.lower() in low or low in c.lower()]
    if len(hits) == 1:
        return hits[0], reason, "ok"
    for c in categories:
        if c.lower().replace(" ", "") in low.replace(" ", ""):
            return c, reason, "ok"
    return None, reason, "invalid_category"
