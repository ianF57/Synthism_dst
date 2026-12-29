# SynthSim Recorded Metrics & Reproducibility Audit

**Audit scope:** All recorded SynthSim engine metrics, evaluation outputs, raw
traces, fixtures, and offline verification checks in this repository (distinct
from the DST481 GCRO dissertation study in `studies/dst481_gcro/`).

> **Epistemic discipline — Not validated.**
> Every metric below is descriptive of synthetic agent traces or labelled
> fixtures. Real-model results describe what one model did on one bounded
> configuration; stub and fixture results verify measurement-harness plumbing.
> None of these figures establishes predictive accuracy or bias clearance.

---

## 1. Master Inventory of Recorded SynthSim Metrics

| Study / Phase | Data Type | Recorded Artefact(s) | Underlying Input / Trace Data | Offline Verification |
|---|---|---|---|---|
| **POC Reproducibility & Token Accounting** | Real LLM (`ollama` cloud, `deepseek-v4.1-flash`, digest `97308b916fc3`, 3 × 250 turns) | `results/poc/summary.json`, `docs/poc_results.md` | `results/poc/runs/run_{579d...,bf96...,e902...}/{run,trace,report,cost}.json`, `data/fixtures/seed_poc.json` | **Exact bit-for-bit match** via `python scripts/compare_runs.py --json` |
| **Phase 0: Context Provenance** | Instrumented traces (`source_ids`, `source_spans`, `prompt_hash`, `context_tokens`) | `docs/evaluation_results.md` §2 | All 10 OpenCode traces + 10 stub traces in `results/evaluation/traces*/` | **Verified** (`manifest_complete = 1.0` across all 10 OpenCode traces, 80 turns) |
| **Phase 1: Context Attribution (Real LLM)** | Real LLM (OpenCode Go, `glm-5.3-flash`, 4×2 × 5 conds × 2 reps = 80 calls) | `results/evaluation/phase1_opencode.json`, `docs/evaluation_results.md` §3.2 | `results/evaluation/traces_opencode/eval_*.trace.json` (10 traces) | **Verified** (all 10 traces present, 80/80 turns with complete provenance) |
| **Phase 1: Context Attribution (Stub)** | Deterministic stub (12×3 × 5 conds × 2 reps) | `results/evaluation/phase1_pilot_stub.json`, `docs/evaluation_results.md` §3.1 | `results/evaluation/traces/eval_*.trace.json` (10 traces) | **Exact match** via `python scripts/context_ablation.py --provider stub --repeats 2` |
| **Phase 2: Board Dynamics (Real LLM)** | Real LLM (OpenCode Go, `glm-5.3-flash`, 21×4 = 84 turns, 7 named boards) | `results/evaluation/phase2_boards_opencode_full.json`, `docs/evaluation_results.md` §5.1 | `results/evaluation/traces_opencode/phase2_boards_full.trace.json` | **Exact match** via `python scripts/evaluate_boards.py --trace results/evaluation/traces_opencode/phase2_boards_full.trace.json` |
| **Phase 2: Board Dynamics (Stub)** | Deterministic board stub (28×4 = 112 turns) | `results/evaluation/phase2_boards.json`, `docs/evaluation_results.md` §5.2 | Generated deterministically from `seed=20261112` | **Exact match** via `python scripts/board_pilot.py --provider stub` |
| **Phase 3: Human-Fidelity Adapter** | **Labelled fixture** (`is_fixture: true`, 4 items) | `results/evaluation/phase3_benchmark_fixture.json`, `docs/evaluation_results.md` §6 | `data/fixtures/evaluation/benchmark_fixture.json` | **Exact match** via `python scripts/evaluate_benchmark.py --items data/fixtures/evaluation/benchmark_fixture.json` |
| **Phase 4: Forecast Comparison** | **Labelled fixture** (`is_fixture: true`, 12 pairs) | `results/evaluation/phase4_forecast_fixture.json`, `docs/evaluation_results.md` §7 | `data/fixtures/evaluation/forecast_fixture.json` | **Exact match** via `python scripts/evaluate_forecast.py --pairs data/fixtures/evaluation/forecast_fixture.json` |
| **Phase 5: Report Usefulness** | **Labelled fixture** (`is_fixture: true`, 60 ratings) | `results/evaluation/phase5_usability_fixture.json`, `docs/evaluation_results.md` §8 | `data/fixtures/evaluation/usability_fixture.json` | **Exact match** via `python scripts/evaluate_usability.py --ratings data/fixtures/evaluation/usability_fixture.json` |
| **Diagnostic Bias Audit** | Real LLM (`deepseek-v4.1-flash`, 24×4 arms + 35 historical runs) | `results/bias_audit/segment_stats.json`, `results/bias_audit/panels.json`, `docs/bias_audit.md` | Recorded run-level segment statistics and panel definitions | **Archived & auditable offline** (original scripts queried dev DB) |
| **Scale / Capacity Envelope** | Local instant stub LLM (up to 100k×1 & 2k×60) | `results/scale/stage1.json`, `results/scale/micro_*.json`, `docs/stress_test.md` | `results/scale/stage1/point_*.json`, `scripts/scale_harness.py` | **Recorded JSONs verified** (1,000×1, 10,000×1, 100,000×1 succeeded; 1,000,000×1 killed at 3,200 MB RSS guardrail) |

---

## 2. Exact Recorded Metric Summaries

### 2.1 POC Same-Seed Reproducibility & Token Accounting (`results/poc/summary.json`)
- **Configuration:** `ENGINE=reference`, `LLM_PROVIDER=ollama` (`https://ollama.com`), `deepseek-v4.1-flash` (`97308b916fc3`), `OLLAMA_THINK=false`, 50 personas × 5 rounds = 250 turns/run, `seed=20261013`, 3 unattended runs (`750` total LLM calls, `619,643` total tokens, `cost_usd = null`).
- **Per-run accounting:**
  - `run_579d3f6acd7a4e2d9f79`: 250 calls, 190,516 prompt / 17,132 completion / 207,648 total tokens (830.59 tok/turn), 297.50 s
  - `run_bf969b991e124e73a92d`: 250 calls, 187,985 prompt / 16,748 completion / 204,733 total tokens (818.93 tok/turn), 465.01 s
  - `run_e9022dc4d37b4ec083ac`: 250 calls, 190,266 prompt / 16,996 completion / 207,262 total tokens (829.05 tok/turn), 281.41 s
- **Pairwise similarity across all 3 pairs (250 aligned slots/pair):**
  - Agent identity: **1.0000** (engine is strictly HMAC-deterministic)
  - Structural identity (agent + action): **0.9840** (threshold 1.000 — marginal FAIL due to ~4/250 action flips)
  - Exact content identity: **0.0000**
  - Mean token Jaccard: **0.1772** (min **0.1726**; threshold ≥ 0.85 — FAIL; hosted endpoint ignores client sampling seed)
  - Mean normalized edit similarity: **0.3195**
- **Report traceability:** 3/3 reports schema-valid (0 JSON-schema errors, 153 citations, 0 dangling citations, `synthetic_not_validated: true`).

### 2.2 Phase 1: Context Attribution — Real OpenCode Go Run (`results/evaluation/phase1_opencode.json`)
- **Configuration:** `glm-5.3-flash` via OpenCode Console Go, 4 personas × 2 rounds × 5 conditions × 2 replicates = **80 calls** (`44,915` prompt, `4,542` completion, `49,457` total tokens, `cost_usd = null`), `seed=4242`, Reddit board.
- **Pooled within-condition repeat-noise SD:** `0.1479` (`df = 5`).
- **Condition mean stances:** `full = -0.4375`, `no_source = +0.7500`, `wrong_source = +0.1250`, `relevant_plus_distractor = +0.1875`, `distractor_only = +0.7500`.
- **Key contrasts:**
  - `relevant_vs_none`: difference **-1.1875** (95% bootstrap CI `[-1.25, -1.125]`), **8.03 noise units** (relevant terms moved panel negative).
  - `wrong_vs_full`: difference **+0.5625** (95% CI `[+0.375, +0.75]`), **3.80 noise units**.
  - `distractor_added_to_full`: difference **+0.6250** (95% CI `[+0.375, +0.875]`), **4.23 noise units**; invariance ratio **0.5263** (fails the pre-registered distractor-invariance bar — important negative diagnostic finding).
  - `counterfactual_sign`: `2/2` (`1.0`, Wilson 95% CI `[0.342, 1.0]`).

### 2.3 Phase 2: Board Dynamics — Real OpenCode Go Run (`results/evaluation/phase2_boards_opencode_full.json`)
- **Configuration:** `glm-5.3-flash` via OpenCode Console Go, 21 personas × 4 rounds = **84 turns** across all 7 named boards (`linkedin`, `x`, `instagram`, `tiktok`, `youtube`, `reddit`, `facebook`), `seed=20261112`.
- **Verified metrics (recomputed bit-for-bit from `phase2_boards_full.trace.json`):**
  - Reactions: **43/84 (51.19%)**, max thread depth **2**, mean depth **0.631**, max thread size **8**
  - Engagement Gini (overall): **0.7256** (per-board range: `0.5714` Instagram to `0.8571` LinkedIn)
  - Stance entropy: **1.7700 bits** (`3.4105` effective categories), Koudenburg polarization **40.81 / 100**, SD **1.0698**
  - Herding slope: **+0.7018** (`r² = 0.0812`, `n = 63` — weak explanatory power)
  - Board separation: between-board stance TV **0.5218** vs within-board split-half TV **0.2949** → separation ratio **1.7696**

### 2.4 Phases 3–5: Labelled Fixture Validations (`is_fixture: true`)
- **Phase 3 (`benchmark_fixture.json`, 4 hand-written items):** mean TV **0.1350**, mean JS **0.0178**, mean variance ratio **0.8628**, items beating demographics baseline **0/4**.
- **Phase 4 (`forecast_fixture.json`, 12 hand-written pairs):** panel Brier **0.165** vs baseline **0.573**, Brier skill **0.7122**, accuracy delta **+0.7500**, status `insufficient` (`n < 30` display floor).
- **Phase 5 (`usability_fixture.json`, 60 hand-written ratings, 3 raters):** 2/12 deduplicated decisions changed (`0.1667`, Wilson 95% CI `[0.0470, 0.4480]`).

### 2.5 Scale Envelope (`results/scale/stage1.json` & `docs/stress_test.md`)
- **In-process stub ladder (`stage1.json`):** `1,000 × 1` (16.1 s, 62.1 turns/s, 113.7 MB peak RSS), `10,000 × 1` (127.9 s, 78.2 turns/s, 197.7 MB peak RSS), `100,000 × 1` (1,091.8 s, 91.6 turns/s, 1,041.3 MB peak RSS) all succeeded; `1,000,000 × 1` stopped cleanly at the 3,200 MB RSS guardrail after 512,867 turns.
- **API cap envelope (`docs/stress_test.md`):** `2,000 × 60` (120,000 turns) completed in 1,838 s (30.6 min, concurrent with other jobs) at 918 MB peak RSS.

### 2.6 Excluded Incomplete Artifact
- An earlier retrospective 6-case calibration draft (`docs/backtest/calibration.md` in the development workspace) contained 24 unfilled template placeholders and lacked `signals.json` on disk. It has been **deliberately excluded** from this clean repository so that every published figure is complete and verifiable.

---

## 3. Offline Reproduction Commands

All verifications below execute completely offline with **zero API calls**:

```bash
# 1. Recompute POC same-seed similarity from the 3 archived traces
python scripts/compare_runs.py --runs-dir results/poc/runs --json

# 2. Re-evaluate the recorded 84-turn OpenCode Go board trace
python scripts/evaluate_boards.py \
    --trace results/evaluation/traces_opencode/phase2_boards_full.trace.json --table

# 3. Evaluate any individual recorded trace with provenance & dynamics table
python -m synthsim evaluate \
    --trace results/evaluation/traces_opencode/eval_full_0_5244a25a.trace.json

# 4. Re-run all 5 offline evaluation harness verifications (Phases 1-2 stubs + Phases 3-5 fixtures)
make reproduce
```

---

## 4. Offline Unit-Test & Branch Coverage Verification

Verified completely offline (zero network calls, SQLite in temp directories, external provider endpoints directed to RFC 863 discard port 9):

- **Command:** `coverage run --source=src/synthsim --branch -m pytest tests/ && coverage report --precision=1`
- **Result:** **437 passed, 0 failed, 0 skipped** across 37 test modules in ~23 s.
- **Coverage:** **85.7% combined statement + branch coverage** (`7,703` statements, `2,344` branches across all 52 modules in `src/synthsim/`), including `engine/boards.py` (100.0%), `models.py` (98.4%), `schemas.py` (96.1%), `decision.py` (94.4%), `validation.py` (94.1%), `evaluation/dynamics.py` (92.9%), `evaluation/reliability.py` (92.9%), `report.py` (92.8%), `knowledge.py` (92.4%), `engine/reference.py` (92.2%), `persona.py` (91.5%), `__main__.py` (90.3%), and `backtest.py` (90.1%).
