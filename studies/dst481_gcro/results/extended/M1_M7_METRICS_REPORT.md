# DST481 Extended Statistical & Qualitative Metrics Report (M1–M7)

- **Generated (UTC):** `2026-12-29T07:52:41.446635+00:00`
- **Script:** `analysis/compute_response_metrics.py` (100% offline, ZERO API calls)
- **Primary Model & Traces:** `deepseek-v4.1-flash` (`formal_deepseek.jsonl`: 7,163 valid / 7,200 calls; `direct_deepseek.jsonl`: 398 / 400; `ablations_deepseek.jsonl`: 1,731 / 1,800)
- **Archived Comparison Model (Clearly Separated):** `glm-5.3-flash` (`formal.jsonl`: 7,200 / 7,200; `direct.jsonl`: 400 / 400)
- **Empirical Benchmark:** GCRO Quality of Life Survey 7 (2023/24) unweighted provincial DDI marginals (`N = 13,795`, `data/derived/domains.json`)
- **Verification Cross-Checks:** `all_passed = True`

## 1. Mathematical Formulas, Label-to-Score Mapping & Verification Cross-Checks

### Canonical Ordinal Label-to-Score Mapping (`5..1` scale)
Every ordinal target is ordered in `data/derived/domains.json` from most positive to most negative. We assign canonical 1–5 Likert scores `[5, 4, 3, 2, 1]` (higher = more satisfied / stronger trust):
- **D1 (`q9_9_life`), D3 (`q2_2_water`), D4 (`q9_1_money`):** `5 = Very satisfied`, `4 = Satisfied`, `3 = Neither satisfied nor dissatisfied`, `2 = Dissatisfied`, `1 = Very dissatisfied`.
- **D2 (`q7_11_gov_trust`):** `5 = Strongly trust`, `4 = Trust`, `3 = Neither trust nor distrust`, `2 = Distrust`, `1 = Strongly distrust`.
- **Equivalence with `pipeline/20_analyse.py`:** `20_analyse.py` uses `scores = [4, 3, 2, 1, 0]`, which differs by an exact constant `-1`. Consequently, `mean_bias = mean(Q) - mean(P)` and ordinal `SD` are numerically identical (`< 1e-15`), with negative `mean_bias` indicating a pessimistic shift (lower satisfaction / lower trust than GCRO empirical).

### Exact Metric Formulas
- **Laplace smoothing (`EPS = 1e-6`, matching `20_analyse.py`):** $\tilde{p}_i = (p_i + \varepsilon) / (1 + k\varepsilon)$, with $k = 5$.
- **Jensen–Shannon Divergence (base-2 bits, matching `20_analyse.py`):** $\mathrm{JSD}(P, Q) = \frac{1}{2}\mathrm{KL}(P \| M) + \frac{1}{2}\mathrm{KL}(Q \| M)$ where $M = \frac{1}{2}(\tilde{P} + \tilde{Q})$ and $\mathrm{KL}(A \| B) = \sum_i \tilde{A}_i \log_2(\tilde{A}_i / \tilde{B}_i)$ (bounded in $[0, 1]$ bit).
- **1D Wasserstein Distance (Earth Mover's Distance):** $W_1(P, Q) = \sum_{j=1}^{k} |\mathrm{CDF}_P(j) - \mathrm{CDF}_Q(j)|$ on unit-spaced ordinal scores (verified identical to `scipy.stats.wasserstein_distance` to `< 1e-15`).
- **Ordinal SD & Bisbee et al. (2024) Dispersion Ratio:** Population/distribution SD (`ddof=0`) $\mathrm{SD}_0(P) = \sqrt{\sum_i p_i (s_i - \mu_P)^2}$; sample SD (`ddof=1`) $\mathrm{SD}_1(P) = \mathrm{SD}_0(P)\sqrt{n/(n-1)}$. Dispersion ratio $\sigma_r = \mathrm{SD}_0(Q) / \mathrm{SD}_0(P)$; $\sigma_r < 1$ flags variance collapse.
- **Shannon Entropy & Entropy Ratio:** $H(P) = -\sum_i \tilde{p}_i \log_2(\tilde{p}_i)$ (bits, max $\log_2 5 = 2.3219$ bits); $\mathrm{ER} = H(Q) / H(P)$.
- **Gini–Simpson Index:** $G(P) = 1 - \sum_i p_i^2$; **Modal Concentration:** $\max_i p_i$.
- **Sign Convention for C1 vs C0 Deltas (M4–M6):** $\Delta_{\text{C1}-\text{C0}} = D(P, Q_{\text{C1}}) - D(P, Q_{\text{C0}})$, where **negative values indicate C1 reduces divergence (improves) relative to C0**. Note that `pipeline/20_analyse.py` (`paired_deltas.csv`) uses the reversed sign $\Delta_{\text{C0}-\text{C1}} = -\Delta_{\text{C1}-\text{C0}}$; both signs are reported in `m5_paired_bootstrap_fdr.csv` for unambiguous cross-checking.
- **Paired Profile-Level Bootstrap & Sign-Flip Permutation (M5/M6):** Resampling operates on the $n$ paired profile instances `(seed, agent_id)` (preserving C0/C1 and cross-domain coupling). Two-sided Monte Carlo permutation p-values use the exact Phipson–Smyth (2010) formula $p = (1 + \#\{|\Delta_{\text{perm}}| \ge |\Delta_{\text{obs}}|\}) / (10{,}000 + 1)$, adjusted via Benjamini–Hochberg FDR within each family (`domains`, `income`, `settlement`, `municipality`) and overall.

### Automated Verification Cross-Checks
| Check | Scope | Max Abs Diff | Status |
|---|---|---:|---|
| `m1_vs_distributions_csv` | 40 | 0.00e+00 | **PASS** |
| `m2_m3_vs_domain_metrics_csv` | 8 | 4.44e-16 | **PASS** |
| `emd_vs_scipy_wasserstein` | 4 domains x C0/C1 | 4.44e-16 | **PASS** |
| `m3_vs_ablation_metrics_csv` | 12 | 4.44e-16 | **PASS** |
| `m5_per_seed_vs_paired_deltas_csv` | 12 | 0.00e+00 | **PASS** |
| `m5_pooled_vs_decision_table_csv` | 4 | 0.00e+00 | **PASS** |
| `overall_js_mean_vs_registry_json` | 4 domains x C0/C1 | 0.00e+00 | **PASS** |

## 2. M1 — Category-Level Response Distributions
Full exact counts and percentages are saved in `m1_distributions.csv` (primary DeepSeek) and `m1_distributions_glm_archived.csv` (archived `glm-5.3-flash`).

### D1: Life satisfaction (q9_9_life)
| Category (Score) | Empirical_GCRO | C0 | C1 | direct | A1_household | A2_passages | A3_neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Very satisfied (5) | 1322 (9.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Satisfied (4) | 7686 (55.7%) | 583 (64.8%) | 397 (44.3%) | 80 (81.6%) | 100 (69.9%) | 63 (45.7%) | 109 (74.1%) |
| Neither satisfied nor dissatisfied (3) | 1624 (11.8%) | 0 (0.0%) | 1 (0.1%) | 18 (18.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Dissatisfied (2) | 2634 (19.1%) | 316 (35.2%) | 478 (53.3%) | 0 (0.0%) | 43 (30.1%) | 69 (50.0%) | 38 (25.9%) |
| Very dissatisfied (1) | 529 (3.8%) | 0 (0.0%) | 21 (2.3%) | 0 (0.0%) | 0 (0.0%) | 6 (4.3%) | 0 (0.0%) |
| **Total valid `n`** | **13795** | **899** | **897** | **98** | **143** | **138** | **147** |

### D2: Trust national gov. (q7_11_gov_trust)
| Category (Score) | Empirical_GCRO | C0 | C1 | direct | A1_household | A2_passages | A3_neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strongly trust (5) | 315 (2.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Trust (4) | 1661 (12.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Neither trust nor distrust (3) | 2268 (16.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2 (1.4%) |
| Distrust (2) | 5891 (42.7%) | 839 (93.2%) | 759 (84.3%) | 100 (100.0%) | 138 (95.8%) | 118 (78.7%) | 140 (97.9%) |
| Strongly distrust (1) | 3660 (26.5%) | 61 (6.8%) | 141 (15.7%) | 0 (0.0%) | 6 (4.2%) | 32 (21.3%) | 1 (0.7%) |
| **Total valid `n`** | **13795** | **900** | **900** | **100** | **144** | **150** | **143** |

### D3: Water satisfaction (q2_2_water)
| Category (Score) | Empirical_GCRO | C0 | C1 | direct | A1_household | A2_passages | A3_neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Very satisfied (5) | 2499 (18.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 3 (2.0%) | 0 (0.0%) | 0 (0.0%) |
| Satisfied (4) | 8250 (59.8%) | 222 (24.8%) | 614 (70.1%) | 0 (0.0%) | 130 (86.7%) | 0 (0.0%) | 107 (88.4%) |
| Neither satisfied nor dissatisfied (3) | 859 (6.2%) | 0 (0.0%) | 0 (0.0%) | 4 (4.0%) | 0 (0.0%) | 0 (0.0%) | 2 (1.7%) |
| Dissatisfied (2) | 1539 (11.2%) | 672 (75.2%) | 262 (29.9%) | 96 (96.0%) | 17 (11.3%) | 147 (100.0%) | 12 (9.9%) |
| Very dissatisfied (1) | 648 (4.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Total valid `n`** | **13795** | **894** | **876** | **100** | **150** | **147** | **121** |

### D4: Household finances (q9_1_money)
| Category (Score) | Empirical_GCRO | C0 | C1 | direct | A1_household | A2_passages | A3_neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Very satisfied (5) | 283 (2.1%) | 0 (0.0%) | 2 (0.2%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Satisfied (4) | 2172 (15.7%) | 113 (12.6%) | 34 (3.8%) | 0 (0.0%) | 19 (12.8%) | 2 (1.3%) | 39 (26.0%) |
| Neither satisfied nor dissatisfied (3) | 943 (6.8%) | 0 (0.0%) | 1 (0.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Dissatisfied (2) | 6311 (45.7%) | 571 (63.4%) | 529 (59.0%) | 100 (100.0%) | 103 (69.1%) | 102 (68.5%) | 88 (58.7%) |
| Very dissatisfied (1) | 4086 (29.6%) | 216 (24.0%) | 331 (36.9%) | 0 (0.0%) | 27 (18.1%) | 45 (30.2%) | 23 (15.3%) |
| **Total valid `n`** | **13795** | **900** | **897** | **100** | **149** | **149** | **150** |

### Archived `glm-5.3-flash` Comparison (Clearly Separated)
Saved separately in `m1_distributions_glm_archived.csv` (never pooled with primary DeepSeek results).
| Domain | Category | Empirical GCRO | Archived `glm_C0` (n=900) | Archived `glm_C1` (n=900) | Archived `glm_direct` (n=100) |
|---|---|---:|---:|---:|---:|
| `D1` | Very satisfied | 9.6% | 0 (0.0%) | 1 (0.1%) | 0 (0.0%) |
| `D1` | Satisfied | 55.7% | 590 (65.6%) | 208 (23.1%) | 87 (87.0%) |
| `D1` | Neither satisfied nor dissatisfied | 11.8% | 1 (0.1%) | 5 (0.6%) | 6 (6.0%) |
| `D1` | Dissatisfied | 19.1% | 309 (34.3%) | 681 (75.7%) | 7 (7.0%) |
| `D1` | Very dissatisfied | 3.8% | 0 (0.0%) | 5 (0.6%) | 0 (0.0%) |
| `D2` | Strongly trust | 2.3% | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `D2` | Trust | 12.0% | 1 (0.1%) | 0 (0.0%) | 0 (0.0%) |
| `D2` | Neither trust nor distrust | 16.4% | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `D2` | Distrust | 42.7% | 892 (99.1%) | 864 (96.0%) | 100 (100.0%) |
| `D2` | Strongly distrust | 26.5% | 7 (0.8%) | 36 (4.0%) | 0 (0.0%) |
| `D3` | Very satisfied | 18.1% | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `D3` | Satisfied | 59.8% | 758 (84.2%) | 713 (79.2%) | 96 (96.0%) |
| `D3` | Neither satisfied nor dissatisfied | 6.2% | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `D3` | Dissatisfied | 11.2% | 142 (15.8%) | 186 (20.7%) | 4 (4.0%) |
| `D3` | Very dissatisfied | 4.7% | 0 (0.0%) | 1 (0.1%) | 0 (0.0%) |
| `D4` | Very satisfied | 2.1% | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `D4` | Satisfied | 15.7% | 90 (10.0%) | 36 (4.0%) | 0 (0.0%) |
| `D4` | Neither satisfied nor dissatisfied | 6.8% | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `D4` | Dissatisfied | 45.7% | 633 (70.3%) | 473 (52.6%) | 100 (100.0%) |
| `D4` | Very dissatisfied | 29.6% | 177 (19.7%) | 391 (43.4%) | 0 (0.0%) |

> **M1 Schema Gaps:** `sat_waste` (`q2_4_waste` exists in GCRO DDI marginals, not simulated), `sat_muni`, `policy_prior`, and condition `C2` were not part of the preregistered DST481 runs and cannot be populated without new API calls.

## 3. M2 — Variance-Collapse & Dispersion Metrics (Bisbee et al., 2024)
Overall dispersion metrics are saved in `m2_dispersion_overall.csv`; complete sub-cohort breakdowns (`income_band` 7, `housing` 3, `area_cluster` 2, `municipality` 9) are in `m2_dispersion_subcohorts.csv`.

### Primary DeepSeek Study — Overall Dispersion vs Empirical GCRO (`N = 13,795`)
| Domain | Condition | `n` | SD (`ddof=0`) | SD (`ddof=1`) | Emp SD | $\sigma_r$ | Collapse? | $H$ (bits) | ER | Gini–Simpson | Modal Share | Active Cats |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `D1` | Empirical_GCRO | 13795 | 1.0263 | 1.0263 | 1.0263 | 1.0000 | No | 1.7943 | 1.0000 | 0.6286 | 0.5572 | 5/5 |
| `D2` | Empirical_GCRO | 13795 | 1.0361 | 1.0361 | 1.0361 | 1.0000 | No | 1.9525 | 1.0000 | 0.7052 | 0.4270 | 5/5 |
| `D3` | Empirical_GCRO | 13795 | 1.0258 | 1.0259 | 1.0258 | 1.0000 | No | 1.6997 | 1.0000 | 0.5910 | 0.5980 | 5/5 |
| `D4` | Empirical_GCRO | 13795 | 1.0756 | 1.0756 | 1.0756 | 1.0000 | No | 1.8356 | 1.0000 | 0.6731 | 0.4575 | 5/5 |
| `D1` | C0 | 899 | 0.9549 | 0.9554 | 1.0263 | 0.9304 | **YES** | 0.9355 | 0.5214 | 0.4559 | 0.6485 | 2/5 |
| `D2` | C0 | 900 | 0.2514 | 0.2515 | 1.0361 | 0.2426 | **YES** | 0.3576 | 0.1832 | 0.1264 | 0.9322 | 2/5 |
| `D3` | C0 | 894 | 0.8641 | 0.8646 | 1.0258 | 0.8423 | **YES** | 0.8087 | 0.4758 | 0.3733 | 0.7517 | 2/5 |
| `D4` | C0 | 900 | 0.8615 | 0.8619 | 1.0756 | 0.8009 | **YES** | 1.2865 | 0.7009 | 0.5241 | 0.6344 | 3/5 |
| `D1` | C1 | 897 | 1.0248 | 1.0254 | 1.0263 | 0.9986 | **YES** | 1.1422 | 0.6366 | 0.5196 | 0.5329 | 4/5 |
| `D2` | C1 | 900 | 0.3635 | 0.3637 | 1.0361 | 0.3508 | **YES** | 0.6263 | 0.3208 | 0.2642 | 0.8433 | 2/5 |
| `D3` | C1 | 876 | 0.9157 | 0.9162 | 1.0258 | 0.8927 | **YES** | 0.8802 | 0.5179 | 0.4193 | 0.7009 | 2/5 |
| `D4` | C1 | 897 | 0.6785 | 0.6789 | 1.0756 | 0.6308 | **YES** | 1.1896 | 0.6481 | 0.5146 | 0.5897 | 5/5 |
| `D1` | direct | 98 | 0.3872 | 0.3892 | 1.0263 | 0.3773 | **YES** | 0.6881 | 0.3835 | 0.2999 | 0.8163 | 2/5 |
| `D2` | direct | 100 | 0.0000 | 0.0000 | 1.0361 | 0.0000 | **YES** | 0.0001 | 0.0000 | 0.0000 | 1.0000 | 1/5 |
| `D3` | direct | 100 | 0.1960 | 0.1969 | 1.0258 | 0.1910 | **YES** | 0.2424 | 0.1426 | 0.0768 | 0.9600 | 2/5 |
| `D4` | direct | 100 | 0.0000 | 0.0000 | 1.0756 | 0.0000 | **YES** | 0.0001 | 0.0000 | 0.0000 | 1.0000 | 1/5 |
| `D1` | A1_household | 143 | 0.9171 | 0.9203 | 1.0263 | 0.8936 | **YES** | 0.8822 | 0.4917 | 0.4206 | 0.6993 | 2/5 |
| `D2` | A1_household | 144 | 0.1998 | 0.2005 | 1.0361 | 0.1929 | **YES** | 0.2499 | 0.1280 | 0.0799 | 0.9583 | 2/5 |
| `D3` | A1_household | 150 | 0.6562 | 0.6584 | 1.0258 | 0.6397 | **YES** | 0.6479 | 0.3812 | 0.2356 | 0.8667 | 3/5 |
| `D4` | A1_household | 149 | 0.8281 | 0.8309 | 1.0756 | 0.7699 | **YES** | 1.1937 | 0.6503 | 0.4730 | 0.6913 | 3/5 |
| `D1` | A2_passages | 138 | 1.0552 | 1.0590 | 1.0263 | 1.0282 | No | 1.2132 | 0.6761 | 0.5397 | 0.5000 | 3/5 |
| `D2` | A2_passages | 150 | 0.4097 | 0.4110 | 1.0361 | 0.3954 | **YES** | 0.7479 | 0.3830 | 0.3356 | 0.7867 | 2/5 |
| `D3` | A2_passages | 147 | 0.0000 | 0.0000 | 1.0258 | 0.0000 | **YES** | 0.0001 | 0.0001 | 0.0000 | 1.0000 | 1/5 |
| `D4` | A2_passages | 149 | 0.5291 | 0.5309 | 1.0756 | 0.4920 | **YES** | 0.9795 | 0.5336 | 0.4400 | 0.6846 | 3/5 |
| `D1` | A3_neutral | 147 | 0.8756 | 0.8786 | 1.0263 | 0.8532 | **YES** | 0.8245 | 0.4595 | 0.3834 | 0.7415 | 2/5 |
| `D2` | A3_neutral | 143 | 0.1447 | 0.1452 | 1.0361 | 0.1396 | **YES** | 0.1662 | 0.0851 | 0.0413 | 0.9790 | 3/5 |
| `D3` | A3_neutral | 121 | 0.6058 | 0.6084 | 1.0258 | 0.5906 | **YES** | 0.5854 | 0.3444 | 0.2079 | 0.8843 | 3/5 |
| `D4` | A3_neutral | 150 | 1.0290 | 1.0325 | 1.0756 | 0.9567 | **YES** | 1.3715 | 0.7472 | 0.5647 | 0.5867 | 3/5 |

**Key M2 Finding:** Variance collapse ($\sigma_r < 1.0$) occurs in **23/24 primary synthetic domain-condition cells** (100% of C0, C1, `direct`, `A1_household`, `A3_neutral`; the sole exception is `A2_passages` on `D1` ($\sigma_r = 1.0282$, bimodal polarization with ER = `0.6761`)), while Shannon entropy collapses ($\mathrm{ER} < 1.0$, max `0.7472`) in **24/24 (100%)** of primary synthetic cells. Across C0 vs C1:
- **C0 mean $\sigma_r$:** `0.7041` (range `0.2426`–`0.9304`), **mean ER:** `0.4703`.
- **C1 mean $\sigma_r$:** `0.7182` (range `0.3508`–`0.9986`), **mean ER:** `0.5308`.
- Note on `ddof=0` vs `ddof=1`: At `n ≈ 900`, `SD(ddof=1)` exceeds `SD(ddof=0)` by only `~0.056%` (`sqrt(900/899) = 1.00056`), leaving all `sigma_r` conclusions identical; in small strata (`housing = Other`, `n = 12`), the factor is `1.044`, and both are reported in `m2_dispersion_subcohorts.csv`.

### Sub-Cohort 4-Domain Mean Dispersion Summary (`C0` vs `C1`, benchmarked vs Provincial Empirical `P`)
> **Caveat:** Stratum-specific empirical GCRO SD/H benchmarks are unavailable without gated DataFirst microdata; `sigma_r` and `ER` below compare each simulated sub-cohort against provincial empirical dispersion.

| Dimension | Stratum | `n_prof` | C0 Mean SD | C0 Mean $\sigma_r$ | C0 Mean ER | C1 Mean SD | C1 Mean $\sigma_r$ | C1 Mean ER |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `income_band` | No income/Prefer not to answer/Dont know | 271 | 0.7140 | 0.6859 | 0.4589 | 0.7244 | 0.6994 | 0.5397 |
| `income_band` | R1 - R800 | 19 | 0.7915 | 0.7599 | 0.5056 | 0.4753 | 0.4621 | 0.3862 |
| `income_band` | R801 - R3 200 | 171 | 0.7344 | 0.7058 | 0.4740 | 0.6497 | 0.6270 | 0.4585 |
| `income_band` | R3 201 - R12 800 | 265 | 0.7400 | 0.7104 | 0.4708 | 0.6374 | 0.6162 | 0.4096 |
| `income_band` | R12 801 - R25 600 | 99 | 0.6717 | 0.6464 | 0.4219 | 0.6197 | 0.5969 | 0.3829 |
| `income_band` | R25 601 - R51 200 | 47 | 0.8228 | 0.7892 | 0.5393 | 0.7265 | 0.6967 | 0.4417 |
| `income_band` | R51 201 and more | 28 | 0.7526 | 0.7235 | 0.4924 | 0.6176 | 0.5903 | 0.3448 |
| `housing` | Formal dwelling | 766 | 0.7414 | 0.7119 | 0.4762 | 0.7360 | 0.7086 | 0.5179 |
| `housing` | Informal dwelling | 122 | 0.6807 | 0.6555 | 0.4347 | 0.7044 | 0.6799 | 0.5280 |
| `housing` | Other | 12 | 0.5495 | 0.5276 | 0.3280 | 0.6469 | 0.6257 | 0.4151 |
| `area_cluster` | Metropolitan municipality | 617 | 0.7360 | 0.7072 | 0.4755 | 0.7504 | 0.7228 | 0.5332 |
| `area_cluster` | District municipality | 283 | 0.7239 | 0.6950 | 0.4572 | 0.7331 | 0.7062 | 0.5222 |
| `municipality` | City of Johannesburg | 260 | 0.7396 | 0.7106 | 0.4781 | 0.7403 | 0.7135 | 0.5278 |
| `municipality` | City of Tshwane | 179 | 0.7432 | 0.7143 | 0.4841 | 0.7698 | 0.7416 | 0.5538 |
| `municipality` | City of Ekurhuleni | 178 | 0.7203 | 0.6921 | 0.4603 | 0.7183 | 0.6910 | 0.4952 |
| `municipality` | Emfuleni | 57 | 0.6658 | 0.6399 | 0.4206 | 0.7390 | 0.7122 | 0.5249 |
| `municipality` | Mogale City | 52 | 0.6920 | 0.6643 | 0.4226 | 0.6432 | 0.6199 | 0.4301 |
| `municipality` | Rand West | 48 | 0.6989 | 0.6710 | 0.4398 | 0.7734 | 0.7452 | 0.5718 |
| `municipality` | Merafong | 46 | 0.7311 | 0.7019 | 0.4604 | 0.7544 | 0.7256 | 0.5411 |
| `municipality` | Lesedi | 41 | 0.7421 | 0.7113 | 0.4446 | 0.6756 | 0.6505 | 0.4415 |
| `municipality` | Midvaal | 39 | 0.7246 | 0.6964 | 0.4858 | 0.7149 | 0.6887 | 0.5176 |

## 4. M3 — Directional Bias & Mode Shifts
Full table saved in `m3_bias_and_modes.csv`. Positive `mean_bias` = optimistic shift (higher satisfaction/trust than GCRO empirical); negative `mean_bias` = pessimistic shift.

| Domain | Condition | `n` | Mean (5..1) | Emp Mean | Mean Bias | Modal Category (Share) | Emp Mode (Share) | Mode Shift | JSD | EMD |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|
| `D1` | Empirical_GCRO | 13795 | 3.4812 | 3.4812 | +0.0000 | Satisfied (55.7%) | Satisfied (55.7%) | No mode shift | 0.0000 | 0.0000 |
| `D2` | Empirical_GCRO | 13795 | 2.2084 | 2.2084 | +0.0000 | Distrust (42.7%) | Distrust (42.7%) | No mode shift | 0.0000 | 0.0000 |
| `D3` | Empirical_GCRO | 13795 | 3.7548 | 3.7548 | +0.0000 | Satisfied (59.8%) | Satisfied (59.8%) | No mode shift | 0.0000 | 0.0000 |
| `D4` | Empirical_GCRO | 13795 | 2.1486 | 2.1486 | +0.0000 | Dissatisfied (45.7%) | Dissatisfied (45.7%) | No mode shift | 0.0000 | 0.0000 |
| `D1` | C0 | 899 | 3.2970 | 3.4812 | -0.1842 | Satisfied (64.8%) | Satisfied (55.7%) | No mode shift | 0.1458 | 0.2609 |
| `D2` | C0 | 900 | 1.9322 | 2.2084 | -0.2762 | Distrust (93.2%) | Distrust (42.7%) | No mode shift | 0.2683 | 0.6713 |
| `D3` | C0 | 894 | 2.4966 | 3.7548 | -1.2582 | Dissatisfied (75.2%) | Satisfied (59.8%) | Pessimistic shift (-2 steps) | 0.3908 | 1.3521 |
| `D4` | C0 | 900 | 2.0111 | 2.1486 | -0.1375 | Dissatisfied (63.4%) | Dissatisfied (45.7%) | No mode shift | 0.0582 | 0.2499 |
| `D1` | C1 | 897 | 2.8629 | 3.4812 | -0.6183 | Dissatisfied (53.3%) | Satisfied (55.7%) | Pessimistic shift (-2 steps) | 0.1695 | 0.6482 |
| `D2` | C1 | 900 | 1.8433 | 2.2084 | -0.3651 | Distrust (84.3%) | Distrust (42.7%) | No mode shift | 0.2141 | 0.5824 |
| `D3` | C1 | 876 | 3.4018 | 3.7548 | -0.3530 | Satisfied (70.1%) | Satisfied (59.8%) | No mode shift | 0.1802 | 0.4470 |
| `D4` | C1 | 897 | 1.7146 | 2.1486 | -0.4340 | Dissatisfied (59.0%) | Dissatisfied (45.7%) | No mode shift | 0.0740 | 0.4340 |
| `D1` | direct | 98 | 3.8163 | 3.4812 | +0.3351 | Satisfied (81.6%) | Satisfied (55.7%) | No mode shift | 0.1855 | 0.5268 |
| `D2` | direct | 100 | 2.0000 | 2.2084 | -0.2084 | Distrust (100.0%) | Distrust (42.7%) | No mode shift | 0.3718 | 0.7390 |
| `D3` | direct | 100 | 2.0400 | 3.7548 | -1.7148 | Dissatisfied (96.0%) | Satisfied (59.8%) | Pessimistic shift (-2 steps) | 0.6924 | 1.8088 |
| `D4` | direct | 100 | 2.0000 | 2.1486 | -0.1486 | Dissatisfied (100.0%) | Dissatisfied (45.7%) | No mode shift | 0.3458 | 0.7410 |
| `D1` | A1_household | 143 | 3.3986 | 3.4812 | -0.0826 | Satisfied (69.9%) | Satisfied (55.7%) | No mode shift | 0.1407 | 0.2519 |
| `D2` | A1_household | 144 | 1.9583 | 2.2084 | -0.2501 | Distrust (95.8%) | Distrust (42.7%) | No mode shift | 0.2948 | 0.6974 |
| `D3` | A1_household | 150 | 3.7933 | 3.7548 | +0.0385 | Satisfied (86.7%) | Satisfied (59.8%) | No mode shift | 0.1261 | 0.3608 |
| `D4` | A1_household | 149 | 2.0738 | 2.1486 | -0.0748 | Dissatisfied (69.1%) | Dissatisfied (45.7%) | No mode shift | 0.0729 | 0.3048 |
| `D1` | A2_passages | 138 | 2.8696 | 3.4812 | -0.6116 | Dissatisfied (50.0%) | Satisfied (55.7%) | Pessimistic shift (-2 steps) | 0.1622 | 0.6116 |
| `D2` | A2_passages | 150 | 1.7867 | 2.2084 | -0.4217 | Distrust (78.7%) | Distrust (42.7%) | No mode shift | 0.1949 | 0.5257 |
| `D3` | A2_passages | 147 | 2.0000 | 3.7548 | -1.7548 | Dissatisfied (100.0%) | Satisfied (59.8%) | Pessimistic shift (-2 steps) | 0.7387 | 1.8488 |
| `D4` | A2_passages | 149 | 1.7248 | 2.1486 | -0.4238 | Dissatisfied (68.5%) | Dissatisfied (45.7%) | No mode shift | 0.1123 | 0.4238 |
| `D1` | A3_neutral | 147 | 3.4830 | 3.4812 | +0.0018 | Satisfied (74.1%) | Satisfied (55.7%) | No mode shift | 0.1391 | 0.2519 |
| `D2` | A3_neutral | 143 | 2.0070 | 2.2084 | -0.2014 | Distrust (97.9%) | Distrust (42.7%) | No mode shift | 0.3184 | 0.7181 |
| `D3` | A3_neutral | 121 | 3.7851 | 3.7548 | +0.0303 | Satisfied (88.4%) | Satisfied (59.8%) | No mode shift | 0.1446 | 0.3926 |
| `D4` | A3_neutral | 150 | 2.3667 | 2.1486 | +0.2181 | Dissatisfied (58.7%) | Dissatisfied (45.7%) | No mode shift | 0.0760 | 0.2591 |

**Key M3 Findings:**
- **Systematic pessimistic bias:** Both C0 and C1 exhibit negative `mean_bias` across all 4 domains (`D1–D4`).
- **D3 Water mode recovery:** C0 shifts the mode pessimistically by `-2` steps (`Satisfied` -> `Dissatisfied`, 75.2%, `mean_bias = -1.2582`), whereas C1 restores the empirical mode (`Satisfied`, 70.1%, `mean_bias = -0.3530`), slashing EMD from `1.3521` to `0.4470`.
- **D1 Life Satisfaction mode worsening under C1:** C0 matches the empirical mode (`Satisfied`, 64.8%, `mean_bias = -0.1842`), whereas C1 shifts the mode pessimistically by `-2` steps (`Satisfied` -> `Dissatisfied`, 53.3%, `mean_bias = -0.6183`).
- **A2_passages collapse on D3:** Documentary passages alone without household water-source info cause 100.0% of A2_passages respondents (`147/147`) to answer `Dissatisfied` (`mean_bias = -1.7548`, `JSD = 0.7387`), confirming that household infrastructure attributes (`A1_household`, `JSD = 0.1261`) drive C1's water improvement.

## 5. M4 — Per-Variable Sub-Cohort JSD & Wasserstein (EMD) Divergences
Full per-domain and 4-domain mean table saved in `m4_subcohort_divergences.csv`. Uses exact per-domain valid denominators `len(sub_d)` (fixing `pipeline/26_subgroups.py`'s bug of dividing by `len(sub)` across all 4 domains). All sub-cohort divergences are exploratory benchmarks against provincial empirical $P$ (stratum-specific empirical GCRO microdata are unavailable; condition `C2` is absent).

### 4-Domain Mean JSD & Wasserstein (`C0` vs `C1`) by Income, Housing & Area Cluster
| Dimension | Stratum | `n_prof` | JSD C0 | JSD C1 | $\Delta$JSD (C1−C0) | `q` (fam) | EMD C0 | EMD C1 | $\Delta$EMD (C1−C0) | `q` (fam) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `income_band` | No income/Prefer not to answer/Dont know | 271 | 0.2238 | 0.1735 | -0.0503 | 0.0007 | 0.6578 | 0.5852 | -0.0726 | 0.0077 |
| `income_band` | R1 - R800 | 19 | 0.2010 | 0.4016 | +0.2007 | 0.0014 | 0.5932 | 1.2288 | +0.6355 | 0.0036 |
| `income_band` | R801 - R3 200 | 171 | 0.2088 | 0.2366 | +0.0279 | 0.0088 | 0.6189 | 0.8098 | +0.1909 | 0.0003 |
| `income_band` | R3 201 - R12 800 | 265 | 0.2176 | 0.1933 | -0.0243 | 0.0007 | 0.6250 | 0.5327 | -0.0923 | 0.0012 |
| `income_band` | R12 801 - R25 600 | 99 | 0.2335 | 0.1817 | -0.0518 | 0.0016 | 0.6831 | 0.4387 | -0.2444 | 0.0003 |
| `income_band` | R25 601 - R51 200 | 47 | 0.1907 | 0.1638 | -0.0270 | 0.0258 | 0.5484 | 0.3687 | -0.1797 | 0.0007 |
| `income_band` | R51 201 and more | 28 | 0.2030 | 0.2340 | +0.0310 | 0.1909 | 0.6145 | 0.7122 | +0.0977 | 0.1610 |
| `housing` | Formal dwelling | 766 | 0.2152 | 0.1551 | -0.0601 | 0.0002 | 0.6304 | 0.4874 | -0.1430 | 0.0002 |
| `housing` | Informal dwelling | 122 | 0.2210 | 0.2207 | -0.0003 | 0.9847 | 0.6584 | 0.7873 | +0.1289 | 0.0086 |
| `housing` | Other | 12 | 0.2683 | 0.2036 | -0.0648 | 0.2427 | 0.7598 | 0.5986 | -0.1613 | 0.1484 |
| `area_cluster` | Metropolitan municipality | 617 | 0.2128 | 0.1580 | -0.0547 | 0.0002 | 0.6336 | 0.5211 | -0.1125 | 0.0002 |
| `area_cluster` | District municipality | 283 | 0.2233 | 0.1648 | -0.0585 | 0.0002 | 0.6408 | 0.5425 | -0.0982 | 0.0010 |

## 6. M5 — Profile-Level Paired Bootstrap 95% CIs & BH-FDR Permutation p-Values
Computed over the `n = 900` pooled profile instances `(seed, agent_id)` (seeds 1000–1002; per-seed `n = 300` in `m5_per_seed_paired_bootstrap.csv`) using fixed `seed = 2026`. Both `B = 1,000` and `B = 10,000` paired bootstrap 95% CIs are reported; paired sign-flip permutation tests use `10,000` two-sided permutations.

### Pooled (`n = 900`) Domain & 4-Domain Mean Paired Inference (`C1 − C0`)
| Domain | `n_pair` | JSD C0 | JSD C1 | $\Delta$JSD (C1−C0) | 95% CI (1k) | 95% CI (10k) | Perm `p` | BH `q` (fam) | $\Delta$EMD (C1−C0) | EMD 95% CI (10k) | EMD Perm `p` | EMD BH `q` |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|---:|---:|
| `D1_life_satisfaction` | 896 | 0.1458 | 0.1695 | **+0.0237** | [+0.0119, +0.0378] | [+0.0119, +0.0373] | 0.0003 | 0.0004 | **+0.3873** | [+0.3216, +0.4359] | 0.0001 | 0.0001 |
| `D2_trust_national_government` | 900 | 0.2683 | 0.2141 | **-0.0542** | [-0.0706, -0.0377] | [-0.0707, -0.0386] | 0.0001 | 0.0002 | **-0.0889** | [-0.1156, -0.0633] | 0.0001 | 0.0001 |
| `D3_basic_services_water` | 870 | 0.3908 | 0.1802 | **-0.2106** | [-0.2349, -0.1882] | [-0.2343, -0.1881] | 0.0001 | 0.0002 | **-0.9052** | [-0.9870, -0.8229] | 0.0001 | 0.0001 |
| `D4_household_financial_situation` | 897 | 0.0582 | 0.0740 | **+0.0157** | [+0.0037, +0.0305] | [+0.0036, +0.0303] | 0.0176 | 0.0176 | **+0.1841** | [+0.1176, +0.2516] | 0.0001 | 0.0001 |
| `4_domain_mean` | 863 | 0.2158 | 0.1594 | **-0.0564** | [-0.0644, -0.0476] | [-0.0641, -0.0479] | 0.0001 | 0.0001 | **-0.1057** | [-0.1405, -0.0757] | 0.0001 | 0.0001 |

### Per-Seed (`n = 300`) Cross-Check vs `results/processed/paired_deltas.csv`
Note: `paired_deltas.csv` reports `delta_js = JSD(C0) - JSD(C1) = -delta_js_c1_minus_c0` and uses unpaired multinomial bootstrap per seed; our profile-level paired bootstrap preserves within-profile C0/C1 correlation (yielding slightly tighter, exact paired intervals). Point estimates match `paired_deltas.csv` to `< 1e-12`.

| Domain | Seed | `n_pair` | JSD C0 | JSD C1 | $\Delta$JSD (C1−C0) | Paired 95% CI (10k) | $\Delta$JSD (C0−C1, `20_analyse`) | Perm `p` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `D1_life_satisfaction` | 1000 | 298 | 0.1504 | 0.1674 | +0.0170 | [-0.0046, +0.0432] | -0.0170 | 0.2505 |
| `D2_trust_national_government` | 1000 | 300 | 0.2664 | 0.2076 | -0.0588 | [-0.0881, -0.0325] | +0.0588 | 0.0001 |
| `D3_basic_services_water` | 1000 | 292 | 0.4111 | 0.1792 | -0.2319 | [-0.2728, -0.1919] | +0.2319 | 0.0001 |
| `D4_household_financial_situation` | 1000 | 299 | 0.0560 | 0.0779 | +0.0219 | [+0.0030, +0.0423] | -0.0219 | 0.0118 |
| `4_domain_mean` | 1000 | 289 | 0.2210 | 0.1580 | -0.0630 | [-0.0761, -0.0490] | +0.0630 | 0.0001 |
| `D1_life_satisfaction` | 1001 | 298 | 0.1419 | 0.1787 | +0.0367 | [+0.0180, +0.0607] | -0.0367 | 0.0010 |
| `D2_trust_national_government` | 1001 | 300 | 0.2693 | 0.2200 | -0.0493 | [-0.0782, -0.0212] | +0.0493 | 0.0012 |
| `D3_basic_services_water` | 1001 | 286 | 0.3778 | 0.1778 | -0.2000 | [-0.2411, -0.1622] | +0.2000 | 0.0001 |
| `D4_household_financial_situation` | 1001 | 298 | 0.0631 | 0.0829 | +0.0198 | [-0.0023, +0.0450] | -0.0198 | 0.0466 |
| `4_domain_mean` | 1001 | 282 | 0.2130 | 0.1648 | -0.0482 | [-0.0627, -0.0332] | +0.0482 | 0.0001 |
| `D1_life_satisfaction` | 1002 | 300 | 0.1465 | 0.1667 | +0.0202 | [+0.0048, +0.0402] | -0.0202 | 0.0565 |
| `D2_trust_national_government` | 1002 | 300 | 0.2693 | 0.2155 | -0.0538 | [-0.0815, -0.0276] | +0.0538 | 0.0001 |
| `D3_basic_services_water` | 1002 | 292 | 0.3843 | 0.1838 | -0.2006 | [-0.2420, -0.1619] | +0.2006 | 0.0001 |
| `D4_household_financial_situation` | 1002 | 300 | 0.0581 | 0.0679 | +0.0098 | [-0.0111, +0.0368] | -0.0098 | 0.4834 |
| `4_domain_mean` | 1002 | 292 | 0.2146 | 0.1585 | -0.0561 | [-0.0697, -0.0417] | +0.0561 | 0.0001 |

## 7. M6 — Municipality JSD & Wasserstein Breakdown (All 9 Gauteng Municipalities)
Full per-domain and 4-domain mean municipality table saved in `m6_municipality_divergences.csv`.

| Municipality | Cluster | `n_prof` | Mean JSD C0 | Mean JSD C1 | $\Delta$JSD (C1−C0) | JSD 95% CI (10k) | JSD `q` (muni) | Mean EMD C0 | Mean EMD C1 | $\Delta$EMD (C1−C0) | EMD `q` (muni) | D1 Mode (C0 -> C1) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| City of Johannesburg | Metro | 260 | 0.2155 | 0.1592 | **-0.0563** | [-0.0712, -0.0410] | 0.0004 | 0.6455 | 0.5124 | **-0.1330** | 0.0009 | Satisfied -> Dissatisfied |
| City of Tshwane | Metro | 179 | 0.2056 | 0.1694 | **-0.0363** | [-0.0542, -0.0151] | 0.0016 | 0.6167 | 0.6133 | **-0.0035** | 0.9347 | Satisfied -> Dissatisfied |
| City of Ekurhuleni | Metro | 178 | 0.2174 | 0.1553 | **-0.0621** | [-0.0778, -0.0461] | 0.0004 | 0.6438 | 0.4635 | **-0.1803** | 0.0009 | Satisfied -> Dissatisfied |
| Emfuleni | District | 57 | 0.2453 | 0.1792 | **-0.0661** | [-0.1069, -0.0256] | 0.0017 | 0.7217 | 0.6136 | **-0.1080** | 0.1249 | Satisfied -> Dissatisfied |
| Mogale City | District | 52 | 0.2315 | 0.1840 | **-0.0474** | [-0.0840, -0.0089] | 0.0170 | 0.6452 | 0.4792 | **-0.1660** | 0.0194 | Satisfied -> Satisfied |
| Rand West | District | 48 | 0.2266 | 0.1700 | **-0.0566** | [-0.0965, -0.0166] | 0.0016 | 0.6348 | 0.6169 | **-0.0179** | 0.9347 | Satisfied -> Dissatisfied |
| Merafong | District | 46 | 0.2188 | 0.1746 | **-0.0442** | [-0.0879, +0.0016] | 0.0230 | 0.6234 | 0.6043 | **-0.0191** | 0.9347 | Satisfied -> Dissatisfied |
| Lesedi | District | 41 | 0.2225 | 0.1697 | **-0.0527** | [-0.0968, -0.0149] | 0.0017 | 0.6513 | 0.4784 | **-0.1729** | 0.0103 | Satisfied -> Dissatisfied |
| Midvaal | District | 39 | 0.2327 | 0.1613 | **-0.0714** | [-0.1147, -0.0299] | 0.0009 | 0.7787 | 0.5197 | **-0.2590** | 0.0066 | Dissatisfied -> Dissatisfied |

> **Bug Fix Note vs Legacy `results/processed/subgroups.json`:** Legacy `pipeline/26_subgroups.py` read the archived `glm-5.3-flash` trace (`formal.jsonl`) AND divided per-domain counts by `len(sub)` (all 4 domains combined, ~4x too large), inflating every municipality's mean JSD to `~0.49`–`0.52`. Using the primary DeepSeek trace (`formal_deepseek.jsonl`) and exact per-domain valid denominators `len(sub_d)`, C1 4-domain mean JSDs range from `0.1553` to `0.1840` (consistent with the provincial C1 mean JSD of `0.1594`).

> **M6 Schema Gap (`q1_race` / `a1_pop_group`):** Population group / race is **NOT** present in the 12 synthetic profile covariates (`profiles_seed1000..1002.json`) or in C0/C1 prompts. Race-stratified JSD/Wasserstein cannot be computed offline without regenerating synthetic responses via new API calls.

## 8. M7 — Qualitative Hallucination / Western-Reference & SA Grounding Audit
### 8.1 Full-Corpus Deterministic Lexicon Audit (`n = 7,163` valid `parsed_reason` texts)
Saved in `m7_qualitative_lexicon_audit.csv`.

| Audit Metric | C0 (`n = 3,593`) | C0 Wilson 95% CI | C1 (`n = 3,570`) | C1 Wilson 95% CI | Fisher's Exact `p` |
|---|---:|---|---:|---|---:|
| Western / non-SA institutional or currency reference | 0 (0.00%) | [0.00%, 0.11%] | 0 (0.00%) | [0.00%, 0.11%] | 1 |
| Malformed Gauteng demonym (`Gautarian`/`Gautang`/`Gautoner`) | 3 (0.08%) | [0.03%, 0.25%] | 0 (0.00%) | [0.00%, 0.11%] | 0.2499 |
| SA / Gauteng grounded (broad, incl. prompt echo) | 1081 (30.09%) | [28.61%, 31.61%] | 1822 (51.04%) | [49.40%, 52.67%] | 1.939e-73 |
| SA / Gauteng grounded (local/institutional specific, excl. prompt echo) | 544 (15.14%) | [14.01%, 16.35%] | 1731 (48.49%) | [46.85%, 50.13%] | 4.654e-209 |

**Sub-category breakdown (`C0` vs `C1` across all 7,163 rationales):**
- `gauteng_or_sa`: C0 = `737` (`20.51%`) vs C1 = `165` (`4.62%`)
- `municipality`: C0 = `0` (`0.00%`) vs C1 = `379` (`10.62%`)
- `loadshedding_power`: C0 = `0` (`0.00%`) vs C1 = `736` (`20.62%`)
- `rand_currency`: C0 = `0` (`0.00%`) vs C1 = `74` (`2.07%`)
- `rand_water`: C0 = `0` (`0.00%`) vs C1 = `20` (`0.56%`)
- `sa_housing_infra`: C0 = `0` (`0.00%`) vs C1 = `716` (`20.06%`)
- `sa_governance_terms`: C0 = `544` (`15.14%`) vs C1 = `44` (`1.23%`)
- `sa_education`: C0 = `76` (`2.12%`) vs C1 = `2` (`0.06%`)

### 8.2 Individually Audited Stratified Random Sample (`seed = 42`, `n = 200`: 100 C0 + 100 C1)
Full audited CSV saved in `m7_qualitative_coding_sample_n200.csv` (25 rationales per domain per condition).

| Audited Code | C0 (`n = 100`) | C0 Wilson 95% CI | C1 (`n = 100`) | C1 Wilson 95% CI | Fisher's Exact `p` |
|---|---:|---|---:|---|---:|
| `western_or_inapplicable_flag = 1` | 0/100 (0.0%) | [0.00%, 3.70%] | 0/100 (0.0%) | [0.00%, 3.70%] | 1.0000 |
| `sa_grounded_flag = 1` | 29/100 (29.0%) | [21.01%, 38.54%] | 52/100 (52.0%) | [42.32%, 61.54%] | 0.001458 |

**Qualitative Audit Takeaways:**
- **Zero Western/non-SA institutional hallucinations (0.00% in both C0 and C1, full corpus and n=200 sample):** Because both C0 and C1 prompts explicitly anchor the persona as `"a synthetic survey respondent in Gauteng, South Africa"` and cap rationales at 25 words, the model emits zero USD/$/HOA/county/federal/NHS/IRS/US-UK references.
- **Local contextual grounding rises sharply under C1:** Specific local/institutional Gauteng grounding (named municipalities, load-shedding/power cuts, Rand currency `R...`, Rand Water, formal/informal dwelling & standpipe/pit-latrine infrastructure) jumps from **15.14%** (`544/3,593`) in C0 — almost all generic `"service delivery"` in D2 — to **48.49%** (`1731/3,570`) in C1 (`p = 4.65e-209`). In the audited `n = 200` sample, `sa_grounded_flag` rises from **29.0%** (C0) to **52.0%** (C1, Fisher's `p = 0.0015`).
- **Ungrounded prior assumptions in C0 D3:** In the audited sample, **25/25** C0 water-service rationales assert either piped home water or frequent local water interruptions/outages even though C0 prompts contain zero water-source or municipality fields. C0 also contains 3 full-corpus malformed demonym spellings (`Gautarian`, `Gautang`, `Gautoner`; 0 in C1) and 1 truncated sentence fragment (`1001/A0133`) in the n=200 sample.

### 8.3 Existing Verifier Benchmark (`results/processed/verifier_metrics.json`, Set A)
- **Set A (`n = 200` constructed claims, `196` usable, `4` parse failures; balanced 100 supported / 100 contradicted):** DeepSeek verifier achieves **Precision = 0.8772**, **Recall = 1.0000**, **F1 = 0.9346**, **Accuracy = 0.9286**, **FPR = 0.1458** (vs TF-IDF lexical baseline F1 = `0.1296`, accuracy = `0.5300`).
- **Set B Status:** Pending human blind annotation (annotation/verifier_setB_blind.csv contains 200 unlabelled C0 rationales).

## 9. Explicit M1–M7 Schema Gaps & Output File Index
- **Missing target variables (M1–M4):** `sat_waste` (`q2_4_waste` is in GCRO DDI marginals, not simulated), `sat_muni`, `policy_prior` (absent from DST481 4-domain experiment).
- **Missing condition `C2` (M1–M5):** Only C0, C1, `direct`, and ablations `A1–A3` exist in recorded traces.
- **No stratum-specific empirical microdata (M2, M4, M5, M6):** Only unweighted provincial DDI marginals (`N = 13,795`) are on disk; sub-cohort dispersion and divergence comparisons are exploratory against provincial $P$.
- **Missing `q1_race` / `a1_pop_group` (M6):** Not included in the 12 synthetic profile covariates or prompts.
- **Sample size (M5):** Formal panel is `n = 900` pooled profile instances (`300 x 3` seeds: 1000–1002), not `n = 1,000`.
- **Human labels for Set B (M7):** `annotation/verifier_setB_blind.csv` (200 C0 rationales) awaits human annotation.

### Generated Artefacts in `results/extended/`
1. `m1_distributions.csv` — Primary DeepSeek + Empirical GCRO exact category counts & percentages (M1)
2. `m1_distributions_glm_archived.csv` — Clearly separated archived `glm-5.3-flash` comparison (M1)
3. `m2_dispersion_overall.csv` — Overall SD (`ddof=0/1`), $\sigma_r$, $H$, ER, Gini–Simpson, modal share (M2)
4. `m2_dispersion_subcohorts.csv` — Sub-cohort dispersion across all income, housing, area-cluster, and municipality strata (M2)
5. `m3_bias_and_modes.csv` — Directional mean bias, modal categories, mode shifts, JSD & EMD (M3)
6. `m4_subcohort_divergences.csv` — Per-domain & 4-domain mean JSD/EMD across income, housing, area cluster (M4)
7. `m5_paired_bootstrap_fdr.csv` — Paired bootstrap 95% CIs (1k & 10k) + sign-flip permutation p-values + BH-FDR q-values across all families (M5)
8. `m5_per_seed_paired_bootstrap.csv` — Per-seed (`n = 300`, seeds 1000–1002) paired bootstrap & permutation cross-check (M5)
9. `m6_municipality_divergences.csv` — All 9 Gauteng municipalities per-domain & 4-domain mean JSD/EMD + CIs + BH-FDR (M6)
10. `m7_qualitative_lexicon_audit.csv` — Full-corpus (`n = 7,163`) deterministic lexicon audit with Wilson 95% CIs (M7)
11. `m7_qualitative_coding_sample_n200.csv` — Individually audited stratified sample (`seed = 42`, `n = 200`) (M7)
12. `m7_qualitative_summary.json` — Structured M7 summary including Fisher's exact tests and Set A verifier benchmark (M7)
13. `m1_m7_all_metrics.json` — Master JSON bundle with provenance hashes, verification checks, and schema gaps
14. `M1_M7_METRICS_REPORT.md` — This report
