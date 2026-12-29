"""Offline unit tests for DST481 distributional metrics (20_analyse.py) and subgroup analysis (26_subgroups.py)."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_js_kl_tv_emd_entropy_properties():
    an = _load("analyse", "pipeline/20_analyse.py")
    p = np.array([0.2, 0.3, 0.25, 0.15, 0.10])
    q = np.array([0.0, 0.5, 0.0, 0.5, 0.0])

    # Identity & non-negativity (double additive smoothing eps=1e-6 gives ~3e-12 residual)
    assert an.js(p, p) == pytest.approx(0.0, abs=1e-10)
    assert an.tv(p, p) == pytest.approx(0.0, abs=1e-12)
    assert an.emd(p, p) == pytest.approx(0.0, abs=1e-12)
    assert an.kl(p, p) == pytest.approx(0.0, abs=1e-12)

    # Symmetry and bounds of base-2 JS divergence
    assert an.js(p, q) == pytest.approx(an.js(q, p), abs=1e-12)
    assert 0.0 < an.js(p, q) <= 1.0
    assert an.tv(p, q) == pytest.approx(an.tv(q, p), abs=1e-12)
    assert 0.0 <= an.tv(p, q) <= 1.0

    # Exact 1D ordinal Wasserstein (EMD): shifting all mass from index 0 to index 4 has EMD = 4.0
    left = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    right = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    assert an.emd(left, right) == pytest.approx(4.0, abs=1e-12)
    assert an.tv(left, right) == pytest.approx(1.0, abs=1e-12)

    # Uniform entropy over 5 categories is log2(5)
    unif = np.full(5, 0.2)
    assert an.entropy(unif) == pytest.approx(math.log2(5), abs=1e-5)


def test_metrics_bundle_and_mean_bias_sign():
    an = _load("analyse", "pipeline/20_analyse.py")
    p = np.array([0.0, 0.0, 1.0, 0.0, 0.0])  # score = 2
    q_high = np.array([1.0, 0.0, 0.0, 0.0, 0.0])  # score = 4
    m = an.metrics(p, q_high)
    assert m["mean_bias"] == pytest.approx(2.0, abs=1e-9)
    assert m["emd"] == pytest.approx(2.0, abs=1e-9)
    assert m["coverage_q"] == 1
    assert m["modal_share_q"] == pytest.approx(1.0)
    assert m["gini_simpson_q"] == pytest.approx(0.0)


def test_probs_empty_falls_back_to_uniform():
    an = _load("analyse", "pipeline/20_analyse.py")
    cats = ["A", "B", "C", "D"]
    assert np.allclose(an.probs(Counter(), cats), [0.25, 0.25, 0.25, 0.25])
    assert np.allclose(an.probs(Counter({"A": 3, "B": 1}), cats), [0.75, 0.25, 0.0, 0.0])


def test_oracle_floor_and_bootstrap_helpers():
    an = _load("analyse", "pipeline/20_analyse.py")
    rng = np.random.default_rng(42)
    p = np.array([0.1, 0.5, 0.15, 0.2, 0.05])
    fl = an.oracle_floor(p, n=300, rng=rng)
    assert fl["n_draws"] == an.ORACLE_DRAWS
    assert 0.0 < fl["js_mean"] < 0.05
    assert fl["er_lo"] < fl["er_mean"] < fl["er_hi"]

    q0 = np.array([0.0, 0.8, 0.0, 0.2, 0.0])
    q1 = p.copy()
    med, lo, hi = an.boot_seed_delta(q0, q1, n=300, p=p, rng=rng, draws=200)
    assert lo <= med <= hi
    assert med > 0.0  # q1 matches p, so js(p, q0) - js(p, q1) > 0

    med_m, lo_m, hi_m = an.boot_median_delta(
        {1000: q0, 1001: q0},
        {1000: q1, 1001: q1},
        {1000: 300, 1001: 300},
        p=p,
        rng=rng,
        draws=200,
    )
    assert lo_m <= med_m <= hi_m
    assert med_m > 0.0


def test_subgroups_uses_per_domain_denominator_not_all_domains():
    sg = _load("subgroups", "pipeline/26_subgroups.py")
    domains = {
        "D1_life_satisfaction": {
            "categories": [{"label": "Satisfied", "p": 1.0}, {"label": "Dissatisfied", "p": 0.0}]
        },
        "D2_trust_national_government": {
            "categories": [{"label": "Trust", "p": 0.0}, {"label": "Distrust", "p": 1.0}]
        },
    }
    # If denominator erroneously used len(sub) = 4 instead of len(sub_d) = 2,
    # q would be [0.5, 0.0] instead of [1.0, 0.0] and JS would be wildly non-zero!
    rows = [
        {"seed": 1000, "agent_id": "A0000", "condition": "C1", "domain": "D1_life_satisfaction", "parsed_category": "Satisfied", "parse_status": "ok", "profile": {"municipality": "City of Johannesburg"}},
        {"seed": 1000, "agent_id": "A0001", "condition": "C1", "domain": "D1_life_satisfaction", "parsed_category": "Satisfied", "parse_status": "ok", "profile": {"municipality": "City of Johannesburg"}},
        {"seed": 1000, "agent_id": "A0000", "condition": "C1", "domain": "D2_trust_national_government", "parsed_category": "Distrust", "parse_status": "ok", "profile": {"municipality": "City of Johannesburg"}},
        {"seed": 1000, "agent_id": "A0001", "condition": "C1", "domain": "D2_trust_national_government", "parsed_category": "Distrust", "parse_status": "ok", "profile": {"municipality": "City of Johannesburg"}},
    ]
    res = sg.compute_subgroups(rows, domains, condition="C1")
    assert "joburg" in res
    assert res["joburg"]["n_profiles"] == 2
    assert res["joburg"]["responses"] == 4
    assert res["joburg"]["mean_js"] == pytest.approx(0.0, abs=1e-5)
    assert res["joburg"]["mode_life"] == "Satisfied"


def test_ablation_metrics_on_real_trace():
    an = _load("analyse", "pipeline/20_analyse.py")
    domains = an.load_domains()
    m_rows, cmp_rows = an.ablation_metrics(ROOT / "results" / "raw" / "ablations_deepseek.jsonl", domains)
    assert len(m_rows) == 12  # 4 domains x 3 ablation conditions
    assert isinstance(cmp_rows, list)
    assert {r["condition"] for r in m_rows} == {"A1_household", "A2_passages", "A3_neutral"}
    assert all(0.0 <= r["js"] <= 1.0 for r in m_rows)
