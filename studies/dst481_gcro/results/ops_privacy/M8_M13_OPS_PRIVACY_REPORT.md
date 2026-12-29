# DST481 Operational, Preprocessing, Privacy & Test-Coverage Metrics (M8–M13)

All values below are computed **100% offline** (zero API calls) by `analysis/compute_ops_privacy_metrics.py` from the stored DST481 DDI metadata, synthetic profiles, manifests, and raw JSONL LLM traces.

> **Schema Transparency Note:** Several checklist items (OpenAI prompt tokens 740/320/185 & C2, microdata listwise filtering from N=13,616 to n=1,000, ward/sub-place k>=5 suppression, integer age vs 5-year bands, 18 malformed JSON retries) reference a separate microdata/OpenAI specification that is not present on disk. Every section below reports the exact verified DST481 values alongside explicit gap statements.

## M8. Prompt-Token & Component Breakdown

- **Primary model / endpoint:** `deepseek-v4.1-flash` via `https://opencode.ai/inference/go/openai/v1`
- **API framing:** pipeline/llm_client.py sends messages=[{'role': 'user', 'content': prompt}] with NO system prompt and NO JSON-schema tool parameter (JSON instruction is embedded in the user prompt).
- **Linear fit across 9,400 primary DeepSeek calls:** `prompt_tokens ≈ 22.88 + 0.21993 × prompt_chars` (`R² = 0.981069`, ~`4.547` chars/token, ~`22.88` tokens chat-template framing overhead).
- **Exact logged token deltas (DeepSeek):** `C1 - C0 = +428.48` tokens | `A1_household - C0 = +61.95` | `A2_passages - C0 = +358.69` | `A3_neutral - C0 = +336.55` | `C0 - direct = +47.29`.

| Series | Trace | Condition | n | Mean Prompt Tokens | SD | Min–Max | Mean Compl. Tokens | Mean Prompt Chars | Persona Chars | Muni+HH Chars | Passages/Neutral Chars | Q+Schema Chars | Hash Match |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| primary_deepseek | `formal_deepseek.jsonl` | `C0` | 3600 | 191.79 | 13.14 | 180–217 | 258.13 | 770.2 | 231.0 | 0.0 | 0.0 | 539.2 | 3600/3600 |
| primary_deepseek | `formal_deepseek.jsonl` | `C1` | 3600 | 620.27 | 40.49 | 565–697 | 345.72 | 2665.6 | 231.0 | 318.6 | 1576.8 | 539.2 | 3600/3600 |
| primary_deepseek | `direct_deepseek.jsonl` | `direct` | 400 | 144.50 | 13.03 | 136–167 | 222.73 | 528.2 | 0.0 | 0.0 | 0.0 | 528.2 | 400/400 |
| primary_deepseek | `ablations_deepseek.jsonl` | `A1_household` | 600 | 253.74 | 13.33 | 239–283 | 281.34 | 1034.0 | 229.2 | 265.5 | 0.0 | 539.2 | 600/600 |
| primary_deepseek | `ablations_deepseek.jsonl` | `A2_passages` | 600 | 550.48 | 40.38 | 503–619 | 305.89 | 2367.2 | 229.2 | 0.0 | 1598.8 | 539.2 | 600/600 |
| primary_deepseek | `ablations_deepseek.jsonl` | `A3_neutral` | 600 | 528.34 | 14.32 | 508–551 | 324.64 | 2653.6 | 229.2 | 0.0 | 1885.1 | 539.2 | 600/600 |
| archived_glm | `formal.jsonl` | `C0` | 3600 | 175.04 | 13.57 | 163–201 | 37.15 | 770.2 | 231.0 | 0.0 | 0.0 | 539.2 | 3600/3600 |
| archived_glm | `formal.jsonl` | `C1` | 3600 | 607.55 | 41.13 | 552–685 | 39.42 | 2665.6 | 231.0 | 318.6 | 1576.8 | 539.2 | 0/3600 |
| archived_glm | `direct.jsonl` | `direct` | 400 | 127.75 | 13.46 | 119–151 | 42.16 | 528.2 | 0.0 | 0.0 | 0.0 | 528.2 | 400/400 |
| archived_glm | `pilot.jsonl` | `C0` | 80 | 175.15 | 13.67 | 163–201 | 36.90 | 770.6 | 231.4 | 0.0 | 0.0 | 539.2 | 80/80 |
| archived_glm | `pilot.jsonl` | `C1` | 80 | 728.25 | 47.87 | 661–823 | 39.45 | 1086.0 | 231.4 | 315.4 | 0.0 | 539.2 | 0/80 |

- **Gap vs checklist:** Checklist values (OpenAI usage.prompt_tokens C1=740 vs C0=320 vs C2=185) belong to a different study/model specification. Actual DST481 primary means are C0=191.8, C1=620.3, direct=144.5, A1_household=253.7, A2_passages=550.5, A3_neutral=528.3 tokens; no C2 exists.

## M9. DDI Category Filtering & Synthetic Sampling Frame

- **Benchmark source:** `data/gcro_ddi/qols7_ddi.json` (`N = 13,795` unweighted interviews; no individual microdata held).
- **Gap vs checklist:** No individual-level GCRO microdata are held (gated at DataFirst). Consequently, no listwise deletion from N=13,616 to an intermediate eligible frame or sample draw of n=1,000 occurred. Instead, 00_extract_ddi.py extracts unweighted marginal frequencies from the N=13,795 DDI metadata, excluding fieldwork/skip/unspecified categories per variable independently, and study.py draws 300 synthetic profiles per seed (3 seeds = 900) with one plausibility rejection rule (age=='18-19' and education=='More').

| Role | Construct | DDI Variable | Enumerated N | Valid Kept | Excluded | % Excluded | Excluded Categories |
|---|---|---|---:|---:|---:|---:|---|
| target_domain | `D1_life_satisfaction` | `q9_9_life` | 13,795 | 13,795 | 0 | 0.00% | None |
| target_domain | `D2_trust_national_government` | `q7_11_gov_trust` | 13,795 | 13,795 | 0 | 0.00% | None |
| target_domain | `D3_basic_services_water` | `q2_2_water` | 13,795 | 13,795 | 0 | 0.00% | None |
| target_domain | `D4_household_financial_situation` | `q9_1_money` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `age` | `q14_2_age_recode` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `sex` | `a2_sex` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `education` | `q14_1_education_recode` | 13,795 | 13,703 | 92 | 0.67% | Unspecified (92) |
| covariate | `household_size` | `q14_5_people_recode` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `income_band` | `q15_3_income_recode` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `housing` | `a3_dwelling_type_recode` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `water_source` | `q1_4_water` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `electricity` | `Any_electricity` | 13,795 | 13,603 | 192 | 1.39% | Dont know (192) |
| covariate | `sanitation` | `q1_10_toilet_type` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `language` | `q14_9_language` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate | `municipality` | `municipality_coded` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate_employment_src | `working_q10_2` | `q10_2_working` | 13,795 | 13,795 | 0 | 0.00% | None |
| covariate_employment_src | `unemployed_q10_4` | `q10_4_unemployed` | 13,795 | 13,795 | 0 | 0.00% | None |
| unmodeled_ddi_reference | `population_group_not_in_profiles` | `a1_pop_group` | 13,795 | 13,795 | 0 | 0.00% | None |

- **Synthetic plausibility rejection (`Reject independent marginal draw if age == '18-19' and education == 'More'`):** theoretical rejection probability `p = 0.010236`; across formal seeds 1000–1002: `900` accepted profiles, `13` rejected draws:
  - Seed `1000`: accepted `300`, rejected `2`, exact match with stored `profiles_seed1000.json` = `True`
  - Seed `1001`: accepted `300`, rejected `3`, exact match with stored `profiles_seed1001.json` = `True`
  - Seed `1002`: accepted `300`, rejected `8`, exact match with stored `profiles_seed1002.json` = `True`

## M10. Spatial Granularity & Suppression Audit (k >= 5)

- **Ward/sub-place status:** `NOT_APPLICABLE_NO_WARD_MICRODATA` (`ward_code` has `0` published categories in `qols7_ddi.json`).
- **Municipality cell counts (9 Gauteng municipalities):** min pooled `k = 39` (out of 900), min single-seed `k = 10` (out of 300). **Suppressed at `k < 5`: `0` (pooled), `0` (any single seed).**

| Level | Geography | DDI N (%) | Seed 1000 | Seed 1001 | Seed 1002 | Pooled (n=900) | Pooled % | k < 5? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| municipality | City of Ekurhuleni | 2,718 (19.70%) | 57 | 60 | 61 | 178 | 19.78% | No |
| municipality | City of Johannesburg | 3,942 (28.58%) | 78 | 98 | 84 | 260 | 28.89% | No |
| municipality | City of Tshwane | 2,637 (19.12%) | 62 | 61 | 56 | 179 | 19.89% | No |
| municipality | Emfuleni | 915 (6.63%) | 21 | 14 | 22 | 57 | 6.33% | No |
| municipality | Lesedi | 625 (4.53%) | 10 | 13 | 18 | 41 | 4.56% | No |
| municipality | Merafong | 678 (4.91%) | 17 | 14 | 15 | 46 | 5.11% | No |
| municipality | Midvaal | 726 (5.26%) | 18 | 10 | 11 | 39 | 4.33% | No |
| municipality | Mogale City | 824 (5.97%) | 20 | 18 | 14 | 52 | 5.78% | No |
| municipality | Rand West | 730 (5.29%) | 17 | 12 | 19 | 48 | 5.33% | No |
| area_cluster | District municipality | 4,498 (32.61%) | 103 | 81 | 99 | 283 | 31.44% | No |
| area_cluster | Metropolitan municipality | 9,297 (67.39%) | 197 | 219 | 201 | 617 | 68.56% | No |

## M11. Multi-Attribute k-Anonymity Profile

- **Gap vs checklist:** DDI variable q14_2_age_recode provides 11 pre-binned 5-year age bands (18-19 through 65+), not integer age. Comparison is therefore reported across DDI 5-year bands vs 10-year/broad bands vs 3-band age for the 8 simultaneous persona attributes, alongside the full 12-QI, generalised 11-QI, and 5-step suppression ladder profiles.
- **Cross-check vs `results/processed/privacy.json`:** `k_full` match = `True`, `k_generalised` match = `True`, synthetic-to-synthetic linkage rate = `0.0033`, direct-identifier regex hits (`id13/phone/email/url`) = `0/0/0/0` across `17,184` lines.

| Scope | Configuration | Attrs | n | Classes | min k | median k | mean k | max k | % Classes k=1 | % Classes k<5 | % Profiles k<5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pooled_900` | `full_12_qi_5yr_age` | 12 | 900 | 899 | 1 | 1.0 | 1.00 | 2 | 99.89% | 100.00% | 100.00% |
| `pooled_900` | `generalised_11_qi_10yr_age` | 11 | 900 | 869 | 1 | 1.0 | 1.04 | 3 | 96.66% | 100.00% | 100.00% |
| `pooled_900` | `canonical_8_qi_5yr_age` | 8 | 900 | 889 | 1 | 1.0 | 1.01 | 2 | 98.76% | 100.00% | 100.00% |
| `pooled_900` | `canonical_8_qi_10yr_age` | 8 | 900 | 877 | 1 | 1.0 | 1.03 | 2 | 97.38% | 100.00% | 100.00% |
| `pooled_900` | `canonical_8_qi_3band_age` | 8 | 900 | 866 | 1 | 1.0 | 1.04 | 2 | 96.07% | 100.00% | 100.00% |
| `pooled_900` | `ladder_1_age_sex` | 2 | 900 | 10 | 56 | 83.5 | 90.00 | 134 | 0.00% | 0.00% | 0.00% |
| `pooled_900` | `ladder_2_age_sex_employment` | 3 | 900 | 30 | 12 | 27.0 | 30.00 | 71 | 0.00% | 0.00% | 0.00% |
| `pooled_900` | `ladder_3_plus_income` | 4 | 900 | 136 | 1 | 5.0 | 6.62 | 23 | 9.56% | 39.71% | 15.11% |
| `pooled_900` | `ladder_4_plus_area_cluster` | 5 | 900 | 241 | 1 | 3.0 | 3.73 | 18 | 28.63% | 71.37% | 41.00% |
| `pooled_900` | `ladder_5_plus_edu_housing` | 7 | 900 | 551 | 1 | 1.0 | 1.63 | 8 | 63.70% | 97.28% | 90.44% |
| `seed_1000` | `full_12_qi_5yr_age` | 12 | 300 | 300 | 1 | 1.0 | 1.00 | 1 | 100.00% | 100.00% | 100.00% |
| `seed_1000` | `canonical_8_qi_5yr_age` | 8 | 300 | 300 | 1 | 1.0 | 1.00 | 1 | 100.00% | 100.00% | 100.00% |
| `seed_1000` | `canonical_8_qi_10yr_age` | 8 | 300 | 299 | 1 | 1.0 | 1.00 | 2 | 99.67% | 100.00% | 100.00% |
| `seed_1001` | `full_12_qi_5yr_age` | 12 | 300 | 300 | 1 | 1.0 | 1.00 | 1 | 100.00% | 100.00% | 100.00% |
| `seed_1001` | `canonical_8_qi_5yr_age` | 8 | 300 | 299 | 1 | 1.0 | 1.00 | 2 | 99.67% | 100.00% | 100.00% |
| `seed_1001` | `canonical_8_qi_10yr_age` | 8 | 300 | 298 | 1 | 1.0 | 1.01 | 2 | 99.33% | 100.00% | 100.00% |
| `seed_1002` | `full_12_qi_5yr_age` | 12 | 300 | 300 | 1 | 1.0 | 1.00 | 1 | 100.00% | 100.00% | 100.00% |
| `seed_1002` | `canonical_8_qi_5yr_age` | 8 | 300 | 298 | 1 | 1.0 | 1.01 | 2 | 99.33% | 100.00% | 100.00% |
| `seed_1002` | `canonical_8_qi_10yr_age` | 8 | 300 | 296 | 1 | 1.0 | 1.01 | 2 | 98.65% | 100.00% | 100.00% |

## M12. Batch Runtime, Throughput, Retry & Cost Breakdown

- **Reconciliation:** In formal_deepseek.jsonl, 7,200 logical tasks required 7,698 total API calls (= 7,200 + 498 retry attempts across 397 rows with n_retries > 0). Of those 397 retried rows, 360 eventually succeeded (matching manifest counts.retried=360) and 37 still failed after exhausting 2 retries (36 empty + 1 unparseable; 37 * 2 = 74 retry attempts). Note that seed 1000 experienced a long idle/rate-limit gap (1191.8 min), explaining the 1244.38 min wall-clock vs 52.48 min active execution time.
- **Cost status:** `cost_usd = null` (OpenCode Console Go endpoint has no published USD per-token rate in DST481).
- **Gap vs checklist:** Checklist's '18 malformed JSON retries' and OpenAI retry-inclusive USD cost belong to a different study specification. Actual DST481 counts and OpenCode null-cost status are reported above.

### Run-Level Summary

| Run | Model | Logical Tasks | Total API Calls | Parsed OK | Failed (Empty/Unparse) | Rows Retried (OK / Total) | Retry Attempts | Wall Min | Active Min | Active Call/s | Latency p50 / p95 (ms) | Total Tokens | Cost USD |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| `primary_deepseek_formal` | `deepseek-v4.1-flash` | 7,200 | 7,698 | 7,163 | 37 (36/1) | 360 / 397 | 498 | 1244.38 | 52.48 | 2.4446 | 3493.05 / 6512.7 | 5,097,252 | `null` |
| `primary_deepseek_direct` | `deepseek-v4.1-flash` | 400 | 400 | 398 | 2 (2/0) | 0 / 0 | 0 | 4.61 | 4.61 | 1.4475 | 2656.13 / 3968.78 | 146,891 | `null` |
| `primary_deepseek_ablations` | `deepseek-v4.1-flash` | 1,800 | 1,800 | 1,731 | 69 (69/0) | 0 / 0 | 0 | 58.19 | 58.10 | 0.5164 | 7072.92 / 14453.33 | 1,346,653 | `null` |
| `archived_glm_formal` | `glm-5.3-flash` | 7,200 | 7,200 | 7,200 | 0 (0/0) | 0 / 0 | 0 | 38.62 | 38.52 | 3.1154 | 1949.27 / 5646.51 | 3,092,961 | `null` |
| `archived_glm_direct` | `glm-5.3-flash` | 400 | 400 | 400 | 0 (0/0) | 0 / 0 | 0 | 1.45 | 1.45 | 4.5994 | 1682.89 / 2554.07 | 67,963 | `null` |
| `archived_glm_pilot` | `glm-5.3-flash` | 160 | 160 | 160 | 0 (0/0) | 0 / 0 | 0 | 1.92 | 1.83 | 1.4543 | 5498.17 / 6665.23 | 78,380 | `null` |

### Condition-Level Retry & Parse Breakdown (Primary DeepSeek Runs)

| Run | Condition | Logical Tasks | Total API Calls | Parsed OK | Failed | Empty | Unparseable | Rows Retried (Any) | Rows Retried (OK) | 1x / 2x Retries | Retry Attempts | Latency p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `primary_deepseek_formal` | `C0` | 3,600 | 3,755 | 3,593 | 7 | 7 | 0 | 128 | 121 | 101 / 27 | 155 | 3161.72 |
| `primary_deepseek_formal` | `C1` | 3,600 | 3,943 | 3,570 | 30 | 29 | 1 | 269 | 239 | 195 / 74 | 343 | 3780.57 |
| `primary_deepseek_direct` | `direct` | 400 | 400 | 398 | 2 | 2 | 0 | 0 | 0 | 0 / 0 | 0 | 2656.13 |
| `primary_deepseek_ablations` | `A1_household` | 600 | 600 | 586 | 14 | 14 | 0 | 0 | 0 | 0 / 0 | 0 | 6793.23 |
| `primary_deepseek_ablations` | `A2_passages` | 600 | 600 | 584 | 16 | 16 | 0 | 0 | 0 | 0 / 0 | 0 | 7215.36 |
| `primary_deepseek_ablations` | `A3_neutral` | 600 | 600 | 561 | 39 | 39 | 0 | 0 | 0 | 0 / 0 | 0 | 7275.64 |

## M13. Unit-Test Suite & Line Coverage

- **Command:** `coverage run --include=pipeline/{00_extract_ddi,study,retrieval,llm_client,20_analyse,23_privacy,26_subgroups}.py,analysis/compute_ops_privacy_metrics.py -m pytest -v tests/`
- **Pass rate:** `25/25` passed (`100.0%`), `0` failed, `0` skipped.
- **Line coverage (covered modules):** `898/1229` statements (`73.07%`).

| Module | Statements | Missed | Line Coverage |
|---|---:|---:|---:|
| `analysis/compute_ops_privacy_metrics.py` | 547 | 39 | 92.87% |
| `pipeline/00_extract_ddi.py` | 84 | 48 | 42.86% |
| `pipeline/20_analyse.py` | 252 | 163 | 35.32% |
| `pipeline/23_privacy.py` | 95 | 32 | 66.32% |
| `pipeline/26_subgroups.py` | 57 | 15 | 73.68% |
| `pipeline/llm_client.py` | 59 | 26 | 55.93% |
| `pipeline/retrieval.py` | 20 | 5 | 75.00% |
| `pipeline/study.py` | 115 | 3 | 97.39% |
