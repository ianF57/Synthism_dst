"""Offline unit tests for DST481 privacy checks (23_privacy.py) and M8-M12 ops/privacy metrics."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import compute_ops_privacy_metrics as ops
from pipeline import study


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_privacy_k_anonymity_and_generalisation():
    priv = _load("privacy", "pipeline/23_privacy.py")
    sample = [
        {"age": "18-19", "sex": "Male", "education": "No education", "employment": "Employed", "household_size": "2", "income_band": "R1 - R800", "housing": "Formal dwelling", "water_source": "Piped into dwelling", "electricity": "Has electricity", "sanitation": "Flush toilet connected to sewer", "language": "English", "municipality": "City of Johannesburg", "area_cluster": "Metropolitan municipality"},
        {"age": "25-29", "sex": "Male", "education": "Primary only", "employment": "Employed", "household_size": "2", "income_band": "R801 - R3 200", "housing": "Formal dwelling", "water_source": "Piped into dwelling", "electricity": "Has electricity", "sanitation": "Flush toilet connected to sewer", "language": "IsiZulu", "municipality": "City of Tshwane", "area_cluster": "Metropolitan municipality"},
        {"age": "35-39", "sex": "Female", "education": "Matric", "employment": "Employed", "household_size": "3", "income_band": "R3 201 - R12 800", "housing": "Formal dwelling", "water_source": "Piped into dwelling", "electricity": "Has electricity", "sanitation": "Flush toilet connected to sewer", "language": "Afrikaans", "municipality": "Midvaal", "area_cluster": "District municipality"},
        {"age": "45-49", "sex": "Female", "education": "More", "employment": "Employed", "household_size": "4", "income_band": "R12 801 - R25 600", "housing": "Formal dwelling", "water_source": "Piped into dwelling", "electricity": "Has electricity", "sanitation": "Flush toilet connected to sewer", "language": "English", "municipality": "Midvaal", "area_cluster": "District municipality"},
        {"age": "55-59", "sex": "Male", "education": "More", "employment": "Employed", "household_size": "1", "income_band": "R51 201 and more", "housing": "Formal dwelling", "water_source": "Piped into dwelling", "electricity": "Has electricity", "sanitation": "Flush toilet connected to sewer", "language": "English", "municipality": "Midvaal", "area_cluster": "District municipality"},
        {"age": "65+", "sex": "Female", "education": "Matric", "employment": "Not in the labour force", "household_size": "2", "income_band": "No income/Prefer not to answer/Dont know", "housing": "Formal dwelling", "water_source": "Piped into dwelling", "electricity": "Has electricity", "sanitation": "Flush toilet connected to sewer", "language": "English", "municipality": "Midvaal", "area_cluster": "District municipality"},
    ]
    k_full = priv.k_anonymity(sample, priv.QI)
    assert k_full["n"] == 6
    assert k_full["n_classes"] == 6
    assert k_full["min_k"] == 1
    assert k_full["share_k1"] == pytest.approx(1.0)

    gen = [priv.generalise(p) for p in sample]
    assert gen[0]["age"] == "18-29" and gen[1]["age"] == "18-29"
    assert gen[0]["income_band"] == "Low" and gen[1]["income_band"] == "Low"
    assert gen[0]["education"] == "School incomplete"
    assert gen[2]["age"] == "30-39" and gen[2]["income_band"] == "Middle"
    assert gen[3]["age"] == "40-49" and gen[3]["income_band"] == "Upper-middle"
    assert gen[4]["age"] == "50-59" and gen[4]["income_band"] == "High"
    assert gen[5]["age"] == "60+" and gen[5]["income_band"] == "Not stated"
    # First two rows collapse into the same generalised equivalence class
    k_gen = priv.k_anonymity(gen, ["age", "sex", "education", "employment", "income_band", "municipality"])
    assert k_gen["n_classes"] == 5
    assert k_gen["max_k"] == 2


def test_privacy_identifier_scans_regex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    priv = _load("privacy", "pipeline/23_privacy.py")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "sample.jsonl").write_text(
        json.dumps(
            {
                "raw_output": "Call 0821234567 or test@example.org or https://example.com ID 9001015009087",
                "parsed_reason": "clean text",
                "profile": {"age": "30-34"},
            }
        )
        + "\n"
        + "not-json\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(priv, "RAW", raw_dir)
    counts = priv.scans()
    assert counts["lines"] == 2
    assert counts["id13"] == 1
    assert counts["phone"] == 1
    assert counts["email"] == 1
    assert counts["url"] == 1


def test_ops_helpers_rebin_active_duration_and_k_stats():
    assert ops._rebin_age_10yr("20-24") == "18-29"
    assert ops._rebin_age_10yr("35-39") == "30-39"
    assert ops._rebin_age_10yr("45-49") == "40-49"
    assert ops._rebin_age_10yr("50-54") == "50-59"
    assert ops._rebin_age_10yr("65+") == "60+"

    assert ops._rebin_age_3band("30-34") == "18-34"
    assert ops._rebin_age_3band("45-49") == "35-54"
    assert ops._rebin_age_3band("55-59") == "55+"

    active, n_gaps, max_gap = ops._active_duration_seconds([0.0, 10.0, 20.0, 1020.0, 1035.0], gap_threshold_s=300.0)
    assert active == pytest.approx(35.0)
    assert n_gaps == 1
    assert max_gap == pytest.approx(1000.0)

    st = ops._k_stats([{"a": 1}, {"a": 1}, {"a": 2}], ["a"])
    assert st["min_k"] == 1 and st["max_k"] == 2 and st["n_classes"] == 2
    assert st["pct_classes_k1"] == pytest.approx(50.0)
    assert st["pct_profiles_k1"] == pytest.approx(33.33, abs=0.01)


def test_ops_m8_to_m12_end_to_end_reconciliation(tmp_path: Path):
    combined = ops.run_all(ROOT, tmp_path)

    # M8: 100% SHA-256 prompt hash reconstruction on primary DeepSeek traces
    m8_primary = [c for c in combined["M8"]["conditions"] if c["series"] == "primary_deepseek"]
    assert len(m8_primary) == 6
    for c in m8_primary:
        assert c["prompt_hash_reconstructed_matches"] == c["prompt_hash_checked"]
        assert c["components"]["system_prompt"]["mean_chars"] == 0.0

    # M9: exact DDI N=13,795 and profile reproducibility
    assert combined["M9"]["ddi_survey_n"] == 13795
    assert combined["M9"]["synthetic_profile_sampling"]["total_accepted_formal"] == 900
    assert all(s["exact_match_stored_profiles"] for s in combined["M9"]["synthetic_profile_sampling"]["by_seed"])

    # M10: ward_code absent, 0 municipalities suppressed at k<5
    assert combined["M10"]["ddi_ward_code_categories_published"] == 0
    assert combined["M10"]["municipalities_suppressed_at_k_lt_5_pooled"] == 0
    assert combined["M10"]["municipalities_suppressed_at_k_lt_5_any_seed"] == 0

    # M11: exact cross-check against privacy.json
    xc = combined["M11"]["privacy_json_crosscheck"]
    assert xc["matches_privacy_json_k_full_n_classes"] is True
    assert xc["matches_privacy_json_k_full_min_k"] is True
    assert xc["matches_privacy_json_k_gen_n_classes"] is True
    assert xc["matches_privacy_json_k_gen_max_k"] is True

    # M12: exact manifest call & retry reconciliation and null cost
    formal = next(r for r in combined["M12"]["runs"] if r["run_label"] == "primary_deepseek_formal")
    assert formal["logical_tasks"] == 7200
    assert formal["total_api_calls_reconstructed"] == 7698
    assert formal["manifest_reported_calls"] == 7698
    assert formal["rows_retried_and_succeeded"] == 360
    assert formal["manifest_reported_retried_ok"] == 360
    assert formal["rows_with_any_retry"] == 397
    assert formal["total_retry_attempts"] == 498
    assert formal["cost_usd"] is None

    # Output artifacts written
    for fname in (
        "m8_prompt_tokens.json",
        "m8_prompt_tokens.csv",
        "m9_ddi_filtering.json",
        "m9_ddi_filtering.csv",
        "m10_spatial_suppression.json",
        "m10_spatial_suppression.csv",
        "m11_k_anonymity.json",
        "m11_k_anonymity.csv",
        "m12_runtime_retries.json",
        "m12_runtime_retries.csv",
        "ops_privacy_summary.json",
        "M8_M13_OPS_PRIVACY_REPORT.md",
    ):
        assert (tmp_path / fname).exists()
