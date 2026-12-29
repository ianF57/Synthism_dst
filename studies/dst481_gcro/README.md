# DST481 — Context-Grounded Generative Agent-Based Modelling (GCRO QoL 7 Study)

**Author:** Ian Faasen (600148)
**Institution:** Belgium Campus iTversity — Bachelor of Computing (DST481 Dissertation)
**Title:** *Context-Grounded Generative Agent-Based Modelling: Testing Socio-Economic Representativeness in Gauteng*

---

## 1. Strict Separation from SynthSim

This directory (`studies/dst481_gcro/`) is a **self-contained academic dissertation study** packaged alongside, but strictly isolated from, the SynthSim multi-agent simulation library at the repository root:

- `studies/dst481_gcro/` **never imports** `synthsim` and shares no runtime code or evaluation outputs with `src/synthsim/evaluation/`.
- In the original working directory, `pipeline/llm_client.py` read API credentials from `~/synthsim/.env`; that coupling has been removed so this study uses standard environment variables (`OPENCODE_BASE_URL`, `OPENCODE_API_KEY`) or an optional local `.env` file only if live inference is explicitly requested.
- SynthSim evaluation metrics and DST481 dissertation metrics must **never** be mixed or relabelled as one another.

---

## 2. Study Design & Data Provenance

| Component | Exact As-Built Specification | Source File(s) |
|---|---|---|
| **Empirical Benchmark ($P$)** | Unweighted marginal frequencies from the public GCRO Quality of Life Survey 7 (2023/24) DataFirst DDI metadata (**$N = 13,795$** interviews; 368 variables). Individual-level microdata are gated at DataFirst and are not held. | `data/gcro_ddi/qols7_ddi.json` → `data/derived/{domains,covariates}.json` |
| **Target Domains (4 × 5-pt ordinal)** | `D1_life_satisfaction` (`q9_9_life`), `D2_trust_national_government` (`q7_11_gov_trust`), `D3_basic_services_water` (`q2_2_water`), `D4_household_financial_situation` (`q9_1_money`) | `data/derived/domains.json` |
| **Synthetic Population** | $n = 300$ profiles/seed × 3 formal seeds (`1000`, `1001`, `1002`; $900$ pooled profile instances) drawn independently from 12 DDI covariate marginals with plausibility rejection (`age == "18-19" and education == "More"`). | `results/raw/profiles_seed{1000..1002}.json` |
| **Local-Context Corpus** | 12 provenance-labelled passages curated from 14 public GCRO QoL 7 Data Briefs (2024), scanned to verify zero target-item wording leakage. Lightweight plain-text extractions of all 14 briefs + 7 GCRO methodology reports are committed in `data/gcro_docs/`. | `data/gcro_docs/`, `data/derived/{corpus,context_passages}.json` |
| **Primary Formal Trace** | `deepseek-v4.1-flash` (OpenCode Console Go endpoint; `temperature=0.7`, `top_p=0.95`, `max_tokens=768`), comparing **C0** (demographic-only) vs **C1** (local-context): 7,200 logical tasks (7,698 total API calls incl. 498 retry attempts; 7,163 parsed OK; 0.51% parse-failure rate). | `results/raw/formal_deepseek.jsonl`, `formal_deepseek_manifest.json` |
| **Baselines & Ablations** | Uniform distribution baseline; Direct-LLM baseline (`direct_deepseek.jsonl`, 400 calls, 398 OK); 3 exploratory ablations (`ablations_deepseek.jsonl`, 50 agents × 3 seeds × 4 domains × 3 conditions = 1,800 calls: `A1_household`, `A2_passages`, `A3_neutral`). | `results/raw/{direct,ablations}_deepseek.jsonl` |
| **Archived Earlier Model** | Initial 3-seed `glm-5.3-flash` run (`formal.jsonl`, `direct.jsonl`, `pilot.jsonl`), discarded when the study moved to `deepseek-v4.1-flash` and retained solely for auditability. | `results/raw/{formal,direct,pilot}.jsonl` |
| **Claim Verifier** | Constructed 200-claim Set A (`verifier_setA.jsonl`, 100 supported / 100 contradicted; LLM F1 = 0.935 vs best baseline 0.667) + blind unlabelled Set B export (`verifier_setB_blind.csv`, 200 real C0 reasons; human labels pending). | `annotation/`, `results/processed/verifier_metrics.json` |
| **Pre-Registration & Deviations** | Frozen design record (`freeze-v1`, commit `afe2472`) and full 14-point deviation log vs original microdata/Concordia/GraphRAG proposal. | `prereg/FREEZE_v1.md`, `prereg/DEVIATIONS.md` |

---

## 3. Directory Structure

```text
studies/dst481_gcro/
├── README.md                                  # This file
├── data/
│   ├── gcro_ddi/qols7_ddi.json                # Public GCRO QoL 7 DDI metadata (N=13,795)
│   ├── gcro_docs/                             # Extracted plain-text GCRO briefs & docs
│   └── derived/                               # Extracted domains, covariates, corpus, passages
├── pipeline/                                  # End-to-end study scripts (00_..29_, study, retrieval)
├── tools/                                     # reproduce_all.py, registry/table builders, QA checks
├── analysis/
│   ├── compute_response_metrics.py            # Offline M1–M7 statistical & qualitative metrics
│   └── compute_ops_privacy_metrics.py         # Offline M8–M12 operational, preprocessing & privacy metrics
├── annotation/                                # Verifier Set A claims/predictions & blind Set B CSV
├── prereg/                                    # Freeze record & documented design deviations
├── results/
│   ├── raw/                                   # Raw JSONL LLM traces, manifests, logs, profile JSONs
│   ├── processed/                             # Primary metrics, distributions, privacy, subgroups
│   ├── tables/                                # Publication CSV tables (T-R1..T-R9, DeepSeek-consistent)
│   ├── figures/                               # Reproducible matplotlib figures (PNG)
│   ├── registry.json                          # Single source of truth (1,213 verified keys)
│   ├── extended/                              # M1–M7 outputs & M1_M7_METRICS_REPORT.md
│   └── ops_privacy/                           # M8–M13 outputs & M8_M13_OPS_PRIVACY_REPORT.md
└── tests/                                     # Offline pytest unit-test suite (M13: 25/25 passing)
```

---

## 4. Offline Reproduction (Zero API Calls)

All primary results, CSV tables, figures, and M1–M13 extended/operational/privacy metrics reproduce **100% deterministically offline** from the stored raw traces without making any external API call.

```bash
cd studies/dst481_gcro

# 1. Reproduce ALL processed artefacts, registry, tables, figures, and extended/ops metrics:
python tools/reproduce_all.py

# Optional: skip matplotlib figure regeneration
python tools/reproduce_all.py --skip-figures

# 2. Run only the M8–M12 operational, preprocessing, and privacy metrics:
python analysis/compute_ops_privacy_metrics.py

# 3. Run only the M1–M7 statistical and qualitative response metrics:
python analysis/compute_response_metrics.py --root .

# 4. Run the M13 offline unit-test suite with line coverage:
coverage run \
  --include="pipeline/00_extract_ddi.py,pipeline/study.py,pipeline/retrieval.py,pipeline/llm_client.py,pipeline/20_analyse.py,pipeline/23_privacy.py,pipeline/26_subgroups.py,analysis/compute_ops_privacy_metrics.py" \
  -m pytest -v tests/
coverage report -m
```

> **Live re-execution warning:** Do **not** pass `--run-llm` unless you explicitly intend to incur API calls against an OpenAI-compatible endpoint (`OPENCODE_BASE_URL` and `OPENCODE_API_KEY`).

---

## 5. Summary of Recorded Metrics & Schema-Gap Transparency

| Metric Group | Report & Machine-Readable Outputs | Highlights (Verified Offline) |
|---|---|---|
| **Primary DST481 Results** | `results/processed/decision_table.csv`, `domain_metrics.csv`, `tables/T-R*.csv`, `results/registry.json` | C1 beats C0 in 2/4 domains (`D2` trust $\Delta\text{JS}=+0.054$, `D3` water $\Delta\text{JS}=+0.201$) and worsens 2/4 (`D1` life $-0.020$, `D4` money $-0.020$). Uniform baseline beats both C0 & C1 in 3/4 domains (**P1 NOT SUPPORTED**). Entropy ratio moves closer in 3/4 domains but remains well below 1.0 (**P2 DIRECTIONAL, NEGLIGIBLE**). |
| **M1–M7 (Response & Qualitative)** | `results/extended/M1_M7_METRICS_REPORT.md` + CSV/JSONs | Full category distributions, Bisbee dispersion ratios ($\sigma_r$), directional biases, per-domain & sub-cohort JSD/Wasserstein, paired bootstrap 95% CIs & BH-FDR permutation $p$-values across $n=900$ profiles, 9-municipality breakdown, and coded qualitative hallucination audit over `parsed_reason`. |
| **M8 (Prompt-Token Breakdown)** | `results/ops_privacy/m8_prompt_tokens.{json,csv}` & `M8_M13_OPS_PRIVACY_REPORT.md` | Exact logged `deepseek-v4.1-flash` prompt tokens: **C0 = 191.8**, **C1 = 620.3** ($\Delta = +428.5$), **direct = 144.5**, **A1 = 253.7**, **A2 = 550.5**, **A3 = 528.3**. Single `user` message (0 system tokens); 100% (9,400/9,400) SHA-256 prompt-hash reconstruction match. |
| **M9 (DDI Filtering & Frame)** | `results/ops_privacy/m9_ddi_filtering.{json,csv}` | Unweighted DDI marginals ($N=13,795$); all 4 targets have 0 exclusions; `education` excludes 92, `electricity` excludes 192. Synthetic plausibility rule (`18-19` & `More`) rejected exactly **13** draws across seeds 1000–1002 (900 accepted, 100% profile match). |
| **M10 (Spatial Suppression)** | `results/ops_privacy/m10_spatial_suppression.{json,csv}` | `ward_code` has 0 published DDI categories (sub-place/ward suppression N/A without microdata). Across all 9 municipalities: min pooled $k = 39$, min single-seed $k = 10$ (**0 municipalities suppressed** at $k < 5$). |
| **M11 ($k$-Anonymity Profile)** | `results/ops_privacy/m11_k_anonymity.{json,csv}` & `results/processed/privacy.json` | On $n=900$ pooled profiles: 12 QIs give $\min k=1$, $\text{median }k=1$, 100% classes $k<5$ (899/900 unique); 8 persona attributes give $\min k=1$, 100% $k<5$ under 5-yr, 10-yr, and 3-band age. Safe aggregate release ($k \ge 5$) holds up to `age + sex + employment` ($\min k=12$). Zero direct identifiers across 17,184 trace lines. |
| **M12 (Runtime, Retries & Cost)** | `results/ops_privacy/m12_runtime_retries.{json,csv}` | `formal_deepseek`: 7,200 logical tasks → **7,698** API calls (498 retry attempts across 397 rows: C0=128 rows/155 attempts/7 fail; C1=269 rows/343 attempts/30 fail; 360 retried-and-succeeded matching manifest). Wall-clock 1,244.38 min (includes 1,191.85 min idle/rate-limit gap in seed 1000); active execution **52.48 min** (2.44 calls/s; median latency 3,493 ms). `cost_usd = null` (OpenCode Console Go has no published USD rate). |
| **M13 (Unit Tests & Coverage)** | `results/ops_privacy/m13_test_coverage.json` & `tests/` | **25/25 tests passing (100%)** offline in ~3.4 s; **73.07% line coverage** (898/1,229 statements) across preprocessing, prompt/parsing, retrieval, distributional metrics, subgroups, privacy, and ops/privacy analysis (`study.py` 97%, `compute_ops_privacy_metrics.py` 93%). |

### Documented Gaps vs Alternative Microdata / OpenAI Checklist Items
Where external audit checklists expect microdata or OpenAI-specific fields not present in DST481, no values are fabricated:
- No gated GCRO individual microdata (`N=13,616` listwise drop, sub-place/ward $k \ge 5$ suppression, integer age, stratum-specific empirical benchmarks, or `q1_race`/`a1_pop_group` in synthetic profiles).
- No `C2` prompt condition, `sat_waste`, `sat_muni`, or `policy_prior` LLM runs (generating them would require new API calls).
- Primary traces come from `deepseek-v4.1-flash` on OpenCode Console Go (not OpenAI `usage.prompt_tokens` 740/320/185 or 18 malformed JSON retries).

---

## 6. Bug Fixes & Consistency Improvements vs Original Workspace

When packaging this reproducible version from the original DST481 working repository, five concrete reproducibility defects were identified and fixed:

1. **Primary trace default in `tools/reproduce_all.py`:** Updated from the discarded `glm-5.3-flash` trace (`results/raw/formal.jsonl`) to the primary `deepseek-v4.1-flash` traces (`formal_deepseek.jsonl`, `direct_deepseek.jsonl`, `ablations_deepseek.jsonl`), using `sys.executable` instead of a hardcoded `.venv` path.
2. **Ablations default in `pipeline/20_analyse.py`:** Fixed `--ablations` default from nonexistent `results/raw/ablations.jsonl` to `results/raw/ablations_deepseek.jsonl`.
3. **Subgroup trace & denominator bug in `pipeline/26_subgroups.py`:** Original script read discarded `formal.jsonl` and divided per-domain category counts by `len(sub)` (all 4 domains combined) rather than `len(sub_d)` (the domain-specific response count), inflating reported subgroup JS distances. Fixed to read `formal_deepseek.jsonl` and normalize per domain (`len(sub_d)`), covered by a dedicated regression test in `tests/test_metrics_and_subgroups.py`.
4. **Decoupled credentials in `pipeline/llm_client.py`:** Removed hardcoded `~/synthsim/.env` path; now reads standard environment variables with optional local `.env` fallback.
5. **Regenerated `results/tables/T-R*.csv` & lightweight corpus text:** Original `results/tables/` still held Nov 16 `glm-5.3-flash` exports; all tables have been regenerated from `formal_deepseek.jsonl` so `results/processed/`, `results/tables/`, and `results/registry.json` are 100% mutually consistent. `pipeline/10_build_corpus.py` now reads the lightweight extracted `.txt` Data Briefs directly (1.3 MB vs 132 MB of binary PDFs/`briefs.zip`), reproducing all 678 corpus chunks deterministically.
