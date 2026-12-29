"""Offline unit tests for DST481 preprocessing, profile sampling, retrieval, and env loading."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import llm_client, retrieval, study


def _load_ddi_module():
    spec = importlib.util.spec_from_file_location("extract_ddi", ROOT / "pipeline" / "00_extract_ddi.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ddi_extraction_categories_and_distributions():
    ddi = _load_ddi_module()
    vs = ddi.load_vars()
    assert len(vs) >= 300
    for domain, var_name in ddi.DOMAINS.items():
        dist = ddi.distribution(domain, vs[var_name])
        assert dist["n"] == 13795
        assert len(dist["categories"]) == 5
        assert sum(c["count"] for c in dist["categories"]) == 13795
        assert sum(c["p"] for c in dist["categories"]) == pytest.approx(1.0, abs=1e-9)

    edu = ddi.distribution("education", vs["q14_1_education_recode"])
    assert edu["n"] == 13703
    elec = ddi.distribution("electricity", vs["Any_electricity"])
    assert elec["n"] == 13603
    inc = ddi.distribution(
        "income_band",
        vs["q15_3_income_recode"],
        keep={"No income/Prefer not to answer/Dont know"},
    )
    assert inc["n"] == 13795
    assert any(c["label"] == "No income/Prefer not to answer/Dont know" for c in inc["categories"])


def test_ddi_categories_ignores_missing_and_zero():
    ddi = _load_ddi_module()
    fake_var = {
        "labl": "Test var",
        "var_catgry": [
            {"labl": "Yes", "stats": [{"value": "100"}]},
            {"labl": "No", "stats": [{"value": "50"}]},
            {"labl": "Fieldwork error", "stats": [{"value": "5"}]},
            {"labl": "Missing due to skip", "stats": [{"value": "0"}]},
            {"labl": "Zero cat", "stats": [{"value": "0"}]},
            {"labl": "Bad num", "stats": [{"value": "not-a-num"}]},
        ],
    }
    cats = ddi.categories(fake_var)
    assert cats == [("Yes", 100), ("No", 50)]
    dist = ddi.distribution("test", fake_var)
    assert dist["n"] == 150
    assert dist["categories"][0]["p"] == pytest.approx(2 / 3)


def test_sample_profiles_deterministic_and_plausible():
    p1 = study.sample_profiles(60, seed=1000)
    p2 = study.sample_profiles(60, seed=1000)
    assert p1 == p2
    assert len(p1) == 60
    for prof in p1:
        assert not (prof["age"] == "18-19" and prof["education"] == "More")
        if prof["municipality"].startswith("City of "):
            assert prof["area_cluster"] == "Metropolitan municipality"
        else:
            assert prof["area_cluster"] == "District municipality"


def test_build_prompt_all_conditions():
    domains, _ = study.load()
    prof = study.sample_profiles(1, seed=1000)[0]
    cats = [c["label"] for c in domains["D1_life_satisfaction"]["categories"]]
    ret = retrieval.Retriever()
    passages = ret.search("D1_life_satisfaction", prof["municipality"], k=3)

    p_c0 = study.build_prompt(prof, "D1_life_satisfaction", "C0", cats)
    p_c1 = study.build_prompt(prof, "D1_life_satisfaction", "C1", cats, passages=passages)
    p_a1 = study.build_prompt(prof, "D1_life_satisfaction", "A1_household", cats)
    p_a2 = study.build_prompt(prof, "D1_life_satisfaction", "A2_passages", cats, passages=passages)
    p_a3 = study.build_prompt(prof, "D1_life_satisfaction", "A3_neutral", cats, passages=passages)

    assert "Local context:" not in p_c0
    assert "Local context:" in p_c1 and "[1]" in p_c1
    assert "Household context:" in p_a1 and "[1]" not in p_a1
    assert "Documentary context:" in p_a2 and "Monthly household income" not in p_a2
    assert "Neutral background text:" in p_a3
    assert len(p_c1) > len(p_c0)

    with pytest.raises(ValueError):
        study.build_prompt(prof, "D1_life_satisfaction", "C2_UNKNOWN", cats)


@pytest.mark.parametrize(
    "raw,expected_cat,expected_status",
    [
        ('{"category": "Satisfied", "reason": "Life is okay."}', "Satisfied", "ok"),
        ('```json\n{"category": "dissatisfied", "reason": "Tough year."}\n```', "dissatisfied", "ok"),
        ('Sure! {"category": "Very satisfied", "reason": "Great"}', "Very satisfied", "ok"),
        ('{"category": "Satisfied", "reason": "Truncated reason', "Satisfied", "ok"),
        ('{"category": "Mostly Satisfied", "reason": "Substring"}', "Satisfied", "ok"),
        ("", None, "empty"),
        ("not json at all", None, "unparseable"),
        ('{"category": "Alien Option", "reason": "Invalid"}', None, "invalid_category"),
    ],
)
def test_parse_response_variants(raw: str, expected_cat: str | None, expected_status: str):
    cats = ["Very satisfied", "Satisfied", "Neither satisfied nor dissatisfied", "Dissatisfied", "Very dissatisfied"]
    cat, _, status = study.parse_response(raw, cats)
    assert status == expected_status
    if expected_cat is not None:
        assert cat is not None and cat.lower() == expected_cat.lower()
    else:
        assert cat is None


def test_parse_response_whitespace_fallback():
    cats = ["Strongly trust", "Neutral"]
    cat, _, status = study.parse_response('{"category": "StronglyTrust", "reason": "No space"}', cats)
    assert status == "ok"
    assert cat == "Strongly trust"


def test_retriever_prioritises_local_municipality():
    ret = retrieval.Retriever()
    for domain in study.DOMAIN_ORDER:
        res = ret.search(domain, "City of Johannesburg", k=3)
        assert len(res) == 3
        assert all(p["domain"] == domain for p in res)
        scores = [p["score"] for p in res]
        assert scores == sorted(scores, reverse=True)


def test_llm_client_env_loading_no_hardcoded_synthsim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENCODE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENCODE_BASE_URL=https://example.invalid/v1\nOPENCODE_API_KEY=test-key\n")
    loaded = llm_client.load_env(env_file)
    assert loaded["OPENCODE_BASE_URL"] == "https://example.invalid/v1"
    assert loaded["OPENCODE_API_KEY"] == "test-key"

    client = llm_client.OpenCodeClient(env_path=env_file)
    assert client.base_url == "https://example.invalid/v1"
    assert client.model == "deepseek-v4.1-flash"

    missing_file = tmp_path / "does_not_exist.env"
    with pytest.raises(RuntimeError):
        llm_client.OpenCodeClient(env_path=missing_file)
