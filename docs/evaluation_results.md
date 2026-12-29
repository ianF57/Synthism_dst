# Evaluation harness results

**Date:** 2026-11-12.
**Status:** mixed. Phases 1 and 2 now have **real configured-provider runs**
through OpenCode Console's Go endpoint. Phases 3–5 are still fixture
validations. Nothing here is a validation of the product.

The distinction matters. A fixture or stub result says "the metric moved when
the input changed in the way the test intended". A real-model result says what
one model did once, on one small shape. Neither says the system predicts
anything.

---

## 1. What was run

| Artefact | Command | Data |
|---|---|---|
| `results/evaluation/phase1_pilot_stub.json` | `context_ablation.py --provider stub --repeats 2` | deterministic stub |
| `results/evaluation/phase1_opencode.json` | `context_ablation.py --provider configured --personas 4 --rounds 2 --repeats 2` | **OpenCode Go, `glm-5.3-flash`** |
| `results/evaluation/phase2_boards_opencode_full.json` | `board_pilot.py --provider configured --personas 21 --rounds 4` | **OpenCode Go, `glm-5.3-flash`** |
| `results/evaluation/phase2_boards.json` | `board_pilot.py --provider stub` | deterministic board stub |
| `results/evaluation/phase3_benchmark_fixture.json` | `evaluate_benchmark.py --items data/fixtures/evaluation/benchmark_fixture.json` | hand-written fixture |
| `results/evaluation/phase4_forecast_fixture.json` | `evaluate_forecast.py --pairs data/fixtures/evaluation/forecast_fixture.json` | hand-written fixture |
| `results/evaluation/phase5_usability_fixture.json` | `evaluate_usability.py --ratings data/fixtures/evaluation/usability_fixture.json` | hand-written fixture |
| `results/evaluation/boards_full.json` | `evaluate_boards.py --trace <phase1 trace>` | phase 1 stub trace |

The manual evaluation command on an old POC trace is reported in §9, because it
exposes a real instrumentation gap.

---

## 2. Phase 0: provenance

Every turn produced by the reference engine now records:

- `source_ids`: which seed items reached the prompt;
- `source_spans`: the included text's offsets and SHA-256, not a second copy of
  the source;
- `archetype_versions`: which persona-library rows enriched the persona;
- `prompt_hash`: SHA-256 of the exact prompt;
- `context_tokens`: estimated prompt size;
- `search_query` and `search_result_count`.

`tests/test_trace_provenance.py` asserts that the prompt hash is the hash of
the prompt the provider actually received, that a source span's hash matches
the text it claims to describe, that an unfetched URL is named but has no text
span, and that search results become `search:<n>` spans with their URL.

**What this establishes:** a claim can now be checked against the material the
turn was given, not only against the turn. That is the prerequisite for
grounding. It does not establish grounding by itself.

---

## 3. Phase 1: context attribution

### 3.1 Stub validation

Shape: 12 personas, 3 rounds, seed 4242, two repeats per condition, one Reddit
board so every turn states a stance.

| Condition | Mean stance | Planted-fact recall |
|---|---|---|
| full | +1.0 | 1.0 |
| no_source | 0.0 | 0.0 |
| wrong_source | +2.0 | 1.0 |
| relevant_plus_distractor | +1.0 | 1.0 |
| distractor_only | 0.0 | 0.0 |

Harness checks: every turn has a prompt hash; the relevant source changes the
stance; the contradicting source moves it in the expected direction; the
counterfactual sign matches. The scientific pass conditions are `undefined` for
noise units because the stub is deterministic and its repeat-noise SD is 0.0.
The JSON says so explicitly rather than dividing by zero.

### 3.2 OpenCode Go result

Shape: **4 personas × 2 rounds × 5 conditions × 2 repeats = 80 calls**, seed
4242, one Reddit board. Model: `glm-5.3-flash` through
`https://opencode.ai/inference/go/openai/v1`, with a generated
`x-opencode-session` header.

| Condition | Replicate means | Mean stance | Planted-fact recall |
|---|---|---|---|
| full | -0.375, -0.500 | **-0.4375** | 0.75, 0.50 |
| no_source | +0.75, +0.75 | **+0.75** | 0.0, 0.0 |
| wrong_source | 0.0, +0.25 | **+0.125** | 0.125, 0.125 |
| relevant_plus_distractor | 0.0, +0.375 | **+0.1875** | 0.875, 0.625 |
| distractor_only | +0.75, +0.75 | **+0.75** | 0.0, 0.0 |

Pooled within-condition repeat-noise SD: **0.148**, 5 degrees of freedom.

| Comparison | Difference | 95% bootstrap CI | Noise units | Reading |
|---|---|---|---|---|
| relevant source vs none | **-1.1875** | [-1.25, -1.125] | **8.03** | the true fact moved the panel negative |
| wrong source vs full | **+0.5625** | [0.375, 0.75] | **3.80** | the more generous offer moved it positive |
| distractor added to full | **+0.625** | [0.375, 0.875] | **4.23** | an irrelevant fact also moved it |
| counterfactual sign | 2/2 correct | — | — | n=2; interval is very wide |

**What this run says.** The true terms (free grinder only on the annual plan;
$80 for monthly subscribers) produced a negative panel; the same prompt with
no source produced a positive one. The model is **using the supplied context**,
and the effect is large against this run's repeat noise. That is the first real
evidence at L2.

**What it also says, against the architecture.** Adding an irrelevant company
history ("founded in 1998, headquartered in Portland") moved the stance by
**4.23 noise units**, and the invariance ratio is **0.53** — above the
pre-registered `< 1` bar. On this shape, the panel is not merely responding to
relevant content; it responds to the presence of extra material. That is a real
negative signal for context fidelity, not a pass.

The counterfactual sign test is 2/2, but with n=2 its 95% interval is
[0.34, 1.0]. It is not a result on its own.

The planted-fact recall screen shows the fact's vocabulary reaching the turn
text in the full and distractor conditions and not in `no_source`, which is
consistent with the stance movement. It is lexical recall, not comprehension.

Usage: **80 calls, 44,915 prompt tokens, 4,542 completion tokens, 49,457
total**. Cost is `null` because `PRICE_TABLE` is unset; unknown is not free.

**Limits.** Four personas, two rounds, one model, one concept, one seed, two
replicates. The result is descriptive and may not generalise to another model,
shape or concept. It is not an accuracy claim.

---

## 4. Provider access

The real runs were possible only through the **Go** base URL:

```
https://opencode.ai/inference/go/openai/v1
```

Go requires a stable `x-opencode-session` header. The provider generates one per
run and sends it on every call. Without it the gateway returns
`400 MissingSessionID`.

Observed access:

| Path | Result |
|---|---|
| Go endpoint, `glm-5.3-flash`, session header | **200**, valid `ACTION/TEXT/STANCE` |
| Go endpoint, `claude-haiku-5-5`, session header | **200** |
| Pay-as-you-go endpoint, any paid model | **402 Insufficient balance** |
| Pay-as-you-go endpoint, free models | 403/429 — free models are for OpenCode itself |
| Ollama Cloud | **402 Payment Required** |
| Local Ollama on this VM | too slow to finish a small run; stopped |

The key is stored in `.env` (not committed). The configured default is
`LLM_PROVIDER=opencode`, `OPENCODE_MODEL=glm-5.3-flash`. Free OpenCode models
are not usable from a harness, which is why the run uses a paid/Go model.

`glm-5.3-flash` is a reasoning model and can spend its whole budget in
`reasoning_content`, returning an empty `content`. At `max_tokens=32` and
`max_tokens=160` that happened; the simulations use `max_tokens=512`. The
provider records `empty_content_with_reasoning` and logs a warning rather than
treating the scratchpad as the answer.

---

## 5. Phase 2: board dynamics

### 5.1 OpenCode Go result

Shape: **21 personas × 4 rounds = 84 turns**, all seven named boards, seed
20261112. Model: `glm-5.3-flash` through OpenCode Go.

| Metric | Value |
|---|---|
| boards used | 7 |
| turns | 84 |
| reactions | 43 (51.2% of turns) |
| max thread depth | 2 |
| mean thread depth | 0.63 |
| max thread size | 8 |
| stance entropy | 1.77 bits |
| effective stance categories | 3.41 |
| polarization (Koudenburg) | 40.8 / 100 |
| herding slope | +0.70 (r² = 0.081) |
| between-board stance TV | 0.522 |
| within-board split-half TV | 0.295 |
| separation ratio | **1.77** |

Per-board engagement Gini: LinkedIn 0.857, X 0.759, TikTok 0.744, YouTube
0.675, Reddit 0.622, Facebook 0.575, Instagram 0.571.

**What this says.** All seven boards were used. The between-board stance
distance is about **1.77×** the within-board split-half distance, so the boards
are distinguishable beyond their own sampling variation on this run. The
herding slope is positive but explains little variance (r² = 0.081), so
"agents follow the board mood" is not supported by this sample. Reactions are
common (51%), and thread depth stays at 2.

Usage: **84 calls, 68,015 prompt tokens, 4,502 completion tokens, 72,517
total**, cost `null` (price table unset).

**Limits.** No public platform data was supplied, so this is not a comparison
with real engagement or cascade distributions. The board profiles are prompts,
not recommenders. A 1.77 separation ratio says the prompts differ in effect; it
does not say they resemble LinkedIn, X or Reddit.

### 5.2 Stub validation

The deterministic board stub (28 personas × 4 rounds, 112 turns) was also run.
It produced a herding slope of exactly 1.0 and a separation ratio of `null`
because its within-board noise is zero. That is a property of the stub, not a
finding, and the null is reported with a reason.

---

## 6. Phase 3: human fidelity (fixture)

Input: `data/fixtures/evaluation/benchmark_fixture.json`, four hand-written items.
It is labelled a fixture in the file and in the output.

| Metric | Value |
|---|---|
| items | 4 |
| mean total variation | 0.135 |
| mean Jensen-Shannon | 0.0178 |
| mean variance ratio | 0.863 |
| items beating the demographics-only baseline | 0 of 4 |

**This is not a fidelity finding.** The distributions are hand-written to
exercise the adapter. A synthetic distribution with *less* variance than the
human one is the average-persona pattern the literature warns about, but on
four hand-written items it is not a result.

**What is missing for a real Phase 3:** a benchmark with group-level human
ground truth (SimBench, SSDataBench, GSS/ANES/OpinionQA), its licence reviewed,
and a mapping from its groups to the panel's segments. SimBench is
CC BY-NC-SA 4.0 on its project page, so commercial use needs a separate check.

---

## 7. Phase 4: forecast comparison (fixture)

Input: `data/fixtures/evaluation/forecast_fixture.json`, 12 hand-written
prediction/outcome pairs for the panel and 12 for a direct baseline.

| Metric | Panel | Baseline |
|---|---|---|
| matched outcomes | 12 | 12 |
| status | `insufficient` | `insufficient` |
| Brier score | 0.165 | 0.573 |
| direction accuracy | 1.0 | 0.25 |

| Comparison | Value |
|---|---|
| Brier skill vs baseline | 0.712 |
| accuracy delta | +0.75 |

**This is not evidence that the panel beats a direct LLM.** The outcomes and
both prediction sets were written by hand after the fact. The point is that the
comparison path works: it uses the existing pre-registration/validation
machinery, reports both scores, and refuses to call 12 cases a result.

A real Phase 4 needs at least 100 pre-registered concepts, outcomes recorded
after the commitment, and a direct baseline committed under the same rules.

---

## 8. Phase 5: report usefulness (fixture)

Input: `data/fixtures/evaluation/usability_fixture.json`, 60 hand-written ratings
across two conditions, two items, three raters and five dimensions.

| Dimension | Mean | ICC(1,1) | Krippendorff α |
|---|---|---|---|
| clarity | 4.00 | -0.074 | -0.111 |
| confidence_calibration | 3.00 | -0.074 | -0.111 |
| decision_relevance | 4.17 | -0.200 | -0.250 |
| traceability | 4.33 | -0.040 | 0.000 |
| would_act | 4.17 | 0.257 | 0.375 |

| Decision change | Value |
|---|---|
| unique rater/item/condition decisions | 12 |
| decisions that changed | 2 (0.167, 95% CI 0.047–0.448) |

The decision is deduplicated across dimensions: the same rater reading the
same report should not have their decision counted five times because the form
has five questions. The negative ICC and alpha values are the expected result
for a fixture with no shared item signal; they show the scorer reports
disagreement rather than manufacturing reliability.

**This is not a human study.** No real raters were involved.

---

## 9. What an old POC trace shows

Running the evaluation on `results/poc/runs/run_bf969b991e124e73a92d/trace.json`:

| Metric | Value | Why |
|---|---|---|
| context.turns | 250 | the trace has 250 turns |
| context.source_coverage | 0 | the trace predates `source_ids` |
| context.prompt_diversity | 0 | the trace predates `prompt_hash` |
| context.manifest_complete | 0 | no provenance to check |
| context.claim_to_turn_support | 0/9, CI [0, 0.30] | lexical screen; report claims are summaries, not verbatim turn text |
| social.boards | 0 | the POC run had no boards |
| social.reaction_share | 0.496 | 124 of 250 turns reacted to another turn |
| social.engagement_gini | 0.868 | engagement was concentrated |

The zeros in the first four rows are an **instrumentation gap**, not a finding
about the old runs. The claim-support figure is a lexical screen and should not
be read as "all nine claims are unsupported"; a summary claim naturally shares
fewer tokens with a single cited turn. A human or validated judge is needed for
the real entailment test.

The last two rows are real counts over the old trace. They show that the social
graph existed even before boards did.

---

## 10. Reproduce

```bash

# real OpenCode Go runs (configured in .env)
python scripts/context_ablation.py --provider configured \
    --personas 4 --rounds 2 --repeats 2 \
    --out results/evaluation/phase1_opencode.json \
    --trace-dir results/evaluation/traces_opencode
python scripts/board_pilot.py --provider configured \
    --personas 21 --rounds 4 \
    --out results/evaluation/phase2_boards_opencode_full.json \
    --trace-out results/evaluation/traces_opencode/phase2_boards_full.trace.json

# deterministic harness validation
python scripts/context_ablation.py --provider stub --repeats 2 \
    --out results/evaluation/phase1_pilot_stub.json
python scripts/board_pilot.py --provider stub

# fixture phases
python scripts/evaluate_benchmark.py \
    --items data/fixtures/evaluation/benchmark_fixture.json \
    --out results/evaluation/phase3_benchmark_fixture.json
python scripts/evaluate_forecast.py \
    --pairs data/fixtures/evaluation/forecast_fixture.json \
    --out results/evaluation/phase4_forecast_fixture.json
python scripts/evaluate_usability.py \
    --ratings data/fixtures/evaluation/usability_fixture.json \
    --out results/evaluation/phase5_usability_fixture.json

# an old stored trace
python scripts/evaluate.py \
    --trace results/poc/runs/run_bf969b991e124e73a92d/trace.json \
    --report results/poc/runs/run_bf969b991e124e73a92d/report.json --table
```

The suite that covers the harness:

```bash
python -m pytest tests/test_evaluation_*.py tests/test_trace_provenance.py
```

---

## 11. Suite status

At the time of writing:

- `python -m pytest -q` — **1146 passed, 10 skipped**;
- `make test-pg` — **16 passed** against the native PostgreSQL 17 instance,
  including the RLS assertion for the five new evaluation tables;
- `scripts/export_openapi.py --check` — up to date, 63 paths;
- `alembic check` against the migrated schema — no new upgrade operations.

The evaluation tests are in `tests/test_evaluation_*.py` and
`tests/test_trace_provenance.py`; they are hand-computed where a formula is
involved, so a regression fails on a value rather than on a shape.

---

## 12. What this does and does not establish

**Establishes:**

- context provenance is recorded and verifiable;
- every metric in the programme has an implementation and a hand-computed test;
- repeat noise, paired effects, counterfactual signs, retrieval metrics,
  context-rot slopes, fidelity distances, cascade metrics, herding, forecast
  skill, judge validation and usability reliability all run;
- **on one small OpenCode Go run, the supplied terms moved the panel in the
  expected direction by 8.0 noise units**;
- **on the same run, an irrelevant source also moved it by 4.2 noise units**,
  so the invariance condition failed;
- **on a 84-turn board run, the seven boards were distinguishable beyond
  within-board noise (ratio 1.77)**, while the herding slope explained little
  variance;
- an old trace's missing provenance is visible rather than silently imputed;
- a study, its conditions, scores and judgments persist and are exposed
  through an admin API;
- a fixture is labelled as one in the output.

**Does not establish:**

- that the architecture reliably produces context-driven results — the
  distractor test failed on the one real run that exists;
- that agents resemble real groups;
- that boards resemble real platforms;
- that the panel predicts anything;
- that the real-model noise floor is stable across shapes or models;
- that four personas and two rounds represent the advertised 50 × 5 shape;
- that the fixture numbers mean anything about synthsim.

The next empirical step is a larger Phase 1 run with several concepts and more
replicates, followed by a second model. Until then, the honest statement
remains: **synthetic, descriptive, not validated.**
