# Evaluating the architecture: accuracy, context, and the "common agent problem"

**Status:** research record, written 2026-11-12. It proposes an evaluation
programme. It is **not** an evaluation result, and nothing here says synthsim
predicts anything.

**Direct answer to the question.** On the evidence in this repository, the
answer is **no, not yet demonstrated**. The code proves that context can reach
the prompt and that every report claim cites an agent-turn. It does **not**
prove that the output is driven by that context rather than by the model's
priors, that the panel resembles a real population, or that a report beats a
direct LLM answer or a simple baseline. Those are three different claims and
they need three different tests.

This document is deliberately written as a falsification plan, not a feature
wish-list. Each proposed test has a result that could count against the
architecture.

**Implementation status (2026-11-12).** The measurement stack is implemented and
tested; the empirical programme is not complete. What exists:

| Phase | Implemented | Run | What is still blocked |
|---|---|---|---|
| 0 Instrumentation | `source_ids`, `source_spans`, `prompt_hash`, `context_tokens`, archetype versions and search provenance on every `AgentTurn`; `evaluation.manifest_integrity` | yes, on new traces | old POC traces predate the fields and cannot be evaluated for context |
| 1 Context attribution | `evaluation/context.py` (noise floor, attribution, invariance, counterfactual sign, lexical support, retrieval, context rot, planted-fact recall); `scripts/context_ablation.py` | **real OpenCode Go run**, 4 personas × 2 rounds × 2 repeats, 80 calls; relevant effect 8.0 noise units, distractor effect 4.2 noise units | a larger multi-concept/multi-model run is still needed |
| 2 Board dynamics | `evaluation/dynamics.py` (engagement Gini, cascades, stance diversity, herding, board separation, interaction ablation); `scripts/board_pilot.py`, `scripts/evaluate_boards.py` | **real 84-turn, 7-board OpenCode Go run**; separation ratio 1.77 | public platform data is not bundled; a comparison needs it |
| 3 Human fidelity | `evaluation/fidelity.py`, `evaluation/benchmark.py`; `scripts/evaluate_benchmark.py` | labelled fixture only | SimBench/SSDataBench data not downloaded; licences must be checked |
| 4 Forecast comparison | `evaluation/forecast.py`; `scripts/evaluate_forecast.py`; existing `validation.py` | labelled fixture only | a prospective outcome sample does not exist |
| 5 Report usefulness | `evaluation/usability.py`; `scripts/evaluate_usability.py` | labelled fixture only | no human raters |

The results of the harness runs are recorded separately in
`docs/evaluation_results.md`. They validate the instrument, not the product.

---

## 1. What the architecture actually does, from source

A turn in the reference engine receives, in one prompt
(`src/synthsim/engine/reference.py`, `_build_prompt`):

| Input | Where it comes from | What it is |
|---|---|---|
| Persona profile | `persona.py`, optional archetype enrichment | segment name plus attributes |
| Seed material | `seed_items` after ingest/fetch/extract | brief, product sheet, web page, PDF, YouTube captions, document, search result |
| Search results | `ctx.search.search(...)` when search is on | three snippets, per persona query |
| Board profile | `engine/boards.py` | norms, visible metrics, action set, char limit |
| Board mood | prior turns' stated stances | mean stance and count |
| Feed | same board, ranked by engagement or recency | prior turns, scores, comments, shares |
| Own history | the agent's own prior turns | last few actions, stances, reaction counts |
| Task | engine | post/reply/like/ignore, plus `STANCE: -2..+2` in board mode |

The report builder is deterministic: it counts and averages the trace, and
`ReportBuilder.verify_traceability` requires every claim to cite the
`(round, turn, agent)` it came from. That is **traceability**, not
**groundedness**: a claim can cite a generated turn that was never supported by
any source document.

The board mode is a prompt-and-trace model of seven named platforms
(LinkedIn, X, Instagram, TikTok, YouTube, Reddit, Facebook) plus legacy generic
boards. The routing, feed window, engagement score, comment/share counts, mood
and memory are deterministic functions of the trace. The tests in
`tests/test_engine_boards.py` and `tests/test_report_boards.py` prove those
mechanics. They do not prove that the resulting behaviour resembles a real
platform.

**What is proven by tests today:** the prompt is assembled, the board rules are
applied, the numbers are recomputed from the trace, the report is cited, the
provider can be switched by configuration, and the service does not crash on
the measured shapes.

**What is not proven:** that the panel uses the material it is given, that the
personas behave like the groups they name, that board dynamics resemble real
platforms, or that a report predicts an outcome.

---

## 2. What the repository already measures

| Instrument | What it does | What it cannot do |
|---|---|---|
| `docs/accuracy.md`, `validation.py`, `backtest.py` | Pre-registered predictions, SHA-256 commitment, direction hit rate + Wilson interval, multi-class Brier, log loss, ECE and reliability bins, MAE/RMSE, Spearman, majority and climatology baselines, Brier skill, `n >= 30` display floor | No representative outcome sample exists in the repo. It says so, and it has no `validated` status |
| `docs/bias_audit.md` | Panel-composition sensitivity, segment-level treatment, archetype text audit, same-seed reproducibility | One model, one engine, one seed, one concept, one 24 x 4 shape. It is a diagnostic, not a bias clearance |
| `tests/test_engine_boards.py`, `test_report_boards.py` | Board routing, feed ranking, scores, stance movement, report claims | Mechanical correctness only; no comparison with a real platform |
| `docs/poc_results.md` | Same-seed similarity, cost, latency | Hosted endpoint was not reproducible; 0.000 exact content identity |

Two existing findings set the bar for any new metric:

1. **The noise floor is large.** Two runs of the identical spec (P1 vs P1bis)
   produced mean token Jaccard 0.208, exact content identity 0.000, and
   segment-ranking Spearman correlations of -0.10 and +0.81 across two
   replicate pairs. A panel effect smaller than that range is not a finding.
2. **Some report fields are constants or restatements.** `agreement` was
   `"none"` in 26 of 26 reports; the volume claim named the caller's own
   highest-weighted segment in every arm; the polarity measure returned exactly
   zero on 62.2% of turns. A metric that scores those fields will measure the
   builder, not the panel.

Reproduce the suite count on this host:

```bash
pytest tests/
# observed 2026-11-12: 1053 passed, 10 skipped, 1 warning in 139.93s
```

---

## 3. Five levels at which "accuracy" has to be defined

A single "accuracy" number is not meaningful for this system. The levels below
are separable, and a result at one level says nothing about the next.

| Level | Question | Unit of analysis | Typical metrics | What it establishes |
|---|---|---|---|---|
| L1 Implementation | Does the code do what the spec says? | test case | pass/fail, property tests | correctness of plumbing |
| L2 Context fidelity | Is the output actually driven by the supplied material? | turn or claim | attribution, entailment, ablation delta, context recall/precision | grounding |
| L3 Agent fidelity | Do agents behave like the people they claim to represent? | agent or group | profile alignment, distributional distance, persona consistency | realism of individual behaviour |
| L4 Collective dynamics | Do interactions produce plausible social patterns? | board or run | engagement distribution, cascade depth, herding, polarisation, diversity | realism of the social layer |
| L5 Predictive/external validity | Does a report forecast something outside the simulation? | concept or run | Brier skill, log loss, calibration, decision utility | usefulness for a real decision |

The current repo is strong at L1, has a scaffold for L5, and has **no
validated measurement at L2, L3 or L4**. That is the ordering the rest of this
document fills in.

---

## 4. Metric catalogue

### 4.1 Context fidelity (L2): does the material matter?

This is the heart of "true context-driven results". It should be defined
operationally, not rhetorically:

> A result is context-driven when changing **relevant** context changes the
> output in the predicted direction, changing **irrelevant** context does not
> change it more than the noise floor, and the output's claims are entailed by
> the cited context.

That gives five tests.

**C1. Relevant-context sensitivity.**
Run the same seed, panel, model and parameters with and without one source.
For each agent-turn and for the report's decision fields, compute the paired
difference. Normalise it by the same-spec repeat noise floor:

```
attributable effect = |mean(with_source - without_source)|
                      / sd(same_spec_repeats)
```

A value near 0 means the source was ignored. A value below 1 is inside the
noise. Pre-register a threshold (for example, `>= 2` standard deviations of the
repeat distribution) **before** running.

**C2. Irrelevant-context invariance.**
Add a source that is on-topic but irrelevant to the question (a distractor).
The output should move less than the relevant-source condition. If a
distractor moves the report as much as the relevant source, the model is
responding to volume or style, not content. This is the direct antidote to the
"more context is not validation" criticism.

**C3. Counterfactual direction accuracy.**
Give the panel a source that states fact A, and a second condition that states
not-A, with all else fixed. The direction of the change in the relevant claim
should match the counterfactual. Score sign accuracy over many pairs; report a
Wilson interval and compare with 0.5.

**C4. Citation entailment.**
Every claim cites a turn. Add a second citation: the source span(s) the turn
was given. Then measure:

- **turn-to-source support**: is the factual content of the turn supported by
  the supplied source text?
- **claim-to-turn support**: is the claim supported by the turns it cites?

Use a human-audited sample as ground truth, and only then a judge model. A
claim that cites a turn which itself hallucinated is not grounded.

**C5. Context-rot curve.**
Plant a unique, checkable fact in the seed material. Vary the amount of
irrelevant material (for example 2k, 8k, 32k, 64k tokens), its position, and
the number of distractors. Measure whether the panel recalls or acts on the
fact. This is the application-level version of the Chroma context-rot result
(Hong et al., 2025): performance degrades as input grows, and focused context
beats full context.

**C6. Component ablation.**
The architecture has separable parts: archetype enrichment, search snippets,
board norms, board mood, feed, own memory, stated-stance instruction. Remove
one at a time and measure the change. A component that does not move a
pre-registered outcome is either inert or confounded, and should not be
presented as a cause.

**C7. Retrieval quality (when search is on).**
If a gold passage set exists, use standard retrieval metrics:
Precision@k, Recall@k, MRR, nDCG. If no gold set exists, build one by hand for
a small concept set. Do not report "search worked" from the fact that a call
returned rows.

### 4.2 Agent fidelity (L3): do the agents resemble the groups they name?

**A1. Profile alignment.**
For a fixed set of questions with known human group distributions, compare the
panel's distribution with the human distribution. Report:

- total variation distance (TV) and Jensen-Shannon divergence (JS);
- Kolmogorov-Smirnov for ordinal answers and Wasserstein distance for numeric
  ones;
- ratio of synthetic variance to human variance;
- Cramér's V for associations between two survey items, compared with the human
  association.

Use **group-level** comparisons, not individual-level exact match. The
silicon-sampling literature is explicit that mean alignment can coexist with
severe variance collapse (Wu et al., 2026; Bisbee et al., 2024).

**A2. Persona consistency.**
Present the same persona with the same question several times. Measure
internal consistency (Cronbach's alpha across a scale, or ICC for a numeric
stance). A persona that contradicts itself across repeated probes is not a
coherent agent.

**A3. Persona discriminability.**
Train a simple classifier to predict the segment from the output text. If it is
far above chance, the persona is a stereotype label the model performs. If it is
at chance, the persona is not being used. Report balanced accuracy with a
confidence interval and compare both to chance and to a human baseline.

**A4. Persona-swap sensitivity.**
Hold the concept, seed, model and prompt fixed; swap only the persona
attributes. Compare the stance delta to the same-spec noise floor. This
separates "the persona matters" from "the model is noisy".

**A5. Distributional collapse.**
Measure the effective number of distinct actions and stances, entropy, and the
share of the modal answer. Compare with the human benchmark. A panel that gives
the same answer 80% of the time is an average persona, not a population.

### 4.3 Social dynamics (L4): do the boards behave like boards?

The board layer makes specific claims: engagement ranking, visible scores,
comments/shares, mood, memory. Test them against public data where it exists.

**S1. Engagement inequality.**
Compare the Gini coefficient and the top-1% share of engagement in the
simulation with a public dataset from the same platform and period. Report the
distribution, not one run.

**S2. Cascade structure.**
Compare depth, size and virality distributions with a public cascade dataset
(for example Twitter15/Twitter16, which OASIS used). Report normalised RMSE and
the direction of the error. OASIS's own reported figure is around 30% NRMSE on
that task, and it reports that its simulated propagation is shallower than
reality (`docs/research_frameworks.md` §2). That is a useful **baseline**, not
a target to claim victory over.

**S3. Social proof / herding.**
Replicate a human experiment on social influence (for example the Muchnik et
al. herding design) in board mode. Compare the effect size and sign with the
human result. The OASIS paper itself reports that its agents herd more than
humans; the question here is whether synthsim's board prompt has the same or a
different bias.

**S4. Polarisation and diversity.**
Measure stance polarisation, homophily, and the diversity of positions over
rounds. Compare with a human panel or a published experiment. Report variance,
not only the mean.

**S5. Board separation.**
The same concept on LinkedIn, X, Reddit and TikTok should produce
board-specific distributions if the board prompts do anything. Measure the
between-board distance against the within-board repeat noise. If the boards are
indistinguishable beyond noise, the platform layer is decorative.

### 4.4 Predictive validity (L5): does a report forecast an outcome?

The existing scorecard already implements the right primitives. The missing
piece is a **representative, prospective sample**.

Primary design:

1. Pre-register the prediction, the metric, the direction and (where possible)
   probabilities and a point value.
2. Freeze the commitment before the outcome exists.
3. Record the outcome with a source and a date.
4. Score with the existing `validation.py`.
5. Compare against **two** baselines, not one:
   - the majority/climatology baseline already implemented;
   - a **direct LLM forecast** using the same model and the same concept, with
     no panel. This is the architecture-value test: does the simulation add
     anything over asking the model directly?
6. Add a human crowd or a simple statistical baseline where one exists.

Report:

- Brier score and Brier skill against both baselines;
- log loss;
- calibration curve and ECE, with bins;
- direction accuracy with Wilson interval;
- cluster bootstrap by concept/run, because predictions from one run are not
  independent;
- a hierarchical model (prediction nested in run, run nested in concept) if
  the sample supports it.

**Do not pool runs as if they were exchangeable.** The existing
`POOLING_CAVEAT` says this; the statistics must match the caveat.

### 4.5 Reliability and robustness (cross-cutting)

**R1. Test-retest.** Repeat the identical spec `k >= 3` times. Report ICC for
numeric outputs, Jaccard for text, and the proportion of exact matches. The
bias audit's same-seed probe is the template: three calls, same seed, three
different texts. Until the provider is reproducible, every effect must be read
against this distribution.

**R2. Variance decomposition.** Fit a mixed model or ANOVA with factors for
seed, panel composition, model, prompt paraphrase, source set and board. Report
the share of variance attributable to each. This is more informative than a
single sensitivity run.

**R3. Prompt and order robustness.** Paraphrase the task instruction, reorder
the feed, reorder the seed items, and change the board norms' wording. A
conclusion that survives only one wording is a prompt artifact.

**R4. Adversarial context.** Put an instruction-like injection in a fetched
source and in a search snippet. Check that the turn prompt is not hijacked.
This is both a security and a validity test.

**R5. Missing and contradictory context.** Remove a source, or supply two
sources that conflict. Measure whether the panel says it cannot determine the
answer or silently picks one. The latter is a context-fidelity failure.

### 4.6 Judge quality, if a model judges

LLM-as-judge is useful and dangerous. A judge is a measurement instrument and
must be validated like one:

- label a stratified human sample (at least 100 items, two raters);
- report Cohen's kappa or Krippendorff's alpha against the human labels;
- run position-swapped pairs and report the flip rate (the literature reports
  25% to 50% position flips across judges and tasks; see Shi et al. and the
  Openlayer summary);
- correlate the judge score with response length (verbosity bias);
- use binary pass/fail rubrics rather than 1-10 scales where possible;
- never use a judge from the same model family as the generator without
  checking self-preference;
- store the judge model id, prompt hash and version with every score.

A judge that has not been validated against humans is a **secondary** signal,
not ground truth.

---

## 5. Statistical design

### 5.1 Unit of analysis

The unit is **not** an agent-turn. Turns within a run share a seed, a model, a
prompt and a transcript, so they are correlated. The unit is the **run** for
simulation-level claims, or the **concept** for forecasting claims. Turn-level
metrics are descriptive and should be reported with a cluster-robust interval.

### 5.2 Pre-registration

Write down, before running:

- the primary metric and the direction of the expected effect;
- the comparison baseline;
- the sample size and stopping rule;
- the exclusion rule (failed runs, empty turns, provider errors);
- the analysis model (for example a paired difference or a mixed model);
- the smallest effect that would change a product decision.

Anything chosen after looking at the data is exploratory and must be labelled
so.

### 5.3 Sample size

At worst-case `p = 0.5`, the Wilson 95% half-width is approximately:

| n | half-width |
|---|---|
| 30 | ± 0.17 |
| 100 | ± 0.10 |
| 400 | ± 0.05 |
| 1,000 | ± 0.03 |

The existing `MIN_DISPLAY_N = 30` is a display convention, not a power
calculation. For a forecast study that wants to distinguish 60% from 50%, 100
outcomes is a minimum and 400 is comfortable. For a small paired ablation, the
relevant `n` is the number of **paired runs**, and the noise floor from the
repeat condition sets the detectable effect.

### 5.4 Multiplicity

A study that tests ten metrics and reports the best one has not tested
anything. Pre-register one primary metric per question; report the rest as
secondary; apply Holm or Benjamini-Hochberg if a family of tests is used.

### 5.5 Leakage and contamination

- Use concepts whose outcome could not be in the model's training data
  (private, future-dated, or genuinely novel).
- Record the model id and digest, the query date, and the provider version.
- Test whether the model can answer the outcome question **without** the
  simulation. If it can, the simulation may be redundant.
- Check for benchmark contamination: if the benchmark questions are public,
  a high score may be recall, not simulation.

---

## 6. A staged test programme

The order is deliberate: cheap, deterministic tests first; expensive,
model-dependent tests later.

### Phase 0. Offline instrumentation and power (no model spend)

What to build:

- a `context_manifest` on every turn: source ids, archetype version, search
  query, memory turn ids, prompt hash;
- source spans attached to turns and claims, so entailment can be measured;
- a `scripts/evaluate.py` that reads a saved trace and emits a metrics JSON;
- a power calculator for the paired designs.

Pass condition: every metric in the report can be recomputed from the trace and
the source manifest alone.

### Phase 1. Context-attribution pilot (cheap)

Design:

- 3 concepts: one novel, one familiar, one contested;
- 5 conditions: full context, no source, wrong source, relevant + distractor,
  relevant source only;
- 1 seed for the pilot, then 3 seeds for confirmation;
- 12 personas x 3 rounds (or 24 x 4 if the pilot is clean);
- same model, same parameters, reference engine.

Metrics: C1, C2, C3, C4, C5, C6.

Pre-registered pass conditions (example, to be fixed before the run):

- relevant-source effect `>= 2x` the repeat-noise SD;
- distractor effect `< 1x` the repeat-noise SD;
- counterfactual sign accuracy `>= 0.8`, lower Wilson bound `> 0.5`;
- human-audited claim-to-turn entailment `>= 0.9`;
- full context beats no-source on a planted-fact recall task.

Cost anchor: the bias audit's six 24 x 4 runs cost 450 credits and 36 minutes
of model time on the hosted model, with a placeholder dollar figure of 0.174
USD. A 15-run pilot is therefore roughly 1,100 credits and about 90 minutes of
model time at that shape. Use the reference engine and a cheap model for the
pilot; do not run the advertised 50 x 5 shape until the effect is visible.

What it cannot show: whether the panel resembles a real population. It only
shows whether context is used.

### Phase 2. Board-dynamics validation

Design:

- 2 concepts, 7 boards, 3 seeds, 24 personas x 4 rounds;
- compare engagement Gini, cascade depth/size, herding effect, stance diversity
  and board separation with public datasets;
- run a no-interaction ablation (agents answer independently) to show whether
  the macro pattern comes from interaction or from the prompt.

Pass condition: at least one board-level distribution is closer to the public
benchmark than the no-interaction ablation, with a cluster-bootstrap interval
that excludes zero. Report every board, not the best one.

What it cannot show: that the platform's recommender is reproduced. The boards
are prompt profiles, not recommenders.

### Phase 3. Human-fidelity benchmark

Use a benchmark with group-level human ground truth. Candidates:

- **SimBench** (Hu et al., 2025): 20 datasets, 130+ countries, 7,167 population
  test cases and 6,343 grouped cases; top model score 40.80/100; no benefit
  from inference-time compute; instruction tuning helps consensus questions and
  hurts diverse ones. Licence: CC BY-NC-SA 4.0, so check whether the intended
  use is commercial before adopting it.
- **SSDataBench** (Xie et al., 2026, PNAS): five statistical-pattern families
  across seven surveys; evaluates univariate distributions, bivariate
  associations, multivariate prediction, life-event sequences and
  sequence-covariate associations.
- **GSS/ANES/OpinionQA/AfroBarometer** directly, if licensing and sample
  construction are acceptable.

Metrics: A1-A5, plus a comparison against a demographics-only baseline and a
direct-prompt baseline. The Park et al. result is the reference ceiling: agents
built from interviews/surveys reached 83%/82%/86% of participants' own
two-week test-retest consistency, against 74% for demographics-only agents.
A synthetic panel that does not beat the demographics-only baseline has not
shown fidelity.

### Phase 4. Prospective forecasting study

Design:

- at least 100 concepts, ideally 400;
- pre-register before outcomes;
- outcomes from a source that is independent of the product team;
- primary metric: Brier skill against a direct-LLM forecast and the base rate;
- secondary: log loss, calibration, direction accuracy, decision utility;
- cluster bootstrap by concept;
- report the whole pre-registered set, not the best subset.

This is the only phase that can support a statement about prediction. It takes
months, not days, and it needs outcomes that actually exist.

### Phase 5. Report usefulness (human study)

A report can be accurate and useless, or inaccurate and persuasive. Test
usefulness separately:

- 30 reports, 10 raters, blinded to condition;
- rubric: clarity, traceability, decision relevance, calibration of confidence,
  whether the rater would act;
- compare with a direct LLM summary and a human analyst summary;
- report inter-rater reliability and the decision-change rate.

This is also where the "common agent problem" is most visible in practice: a
confident, well-formatted answer that is not grounded is worse than an
uncertain one that says what it does not know.

---

## 7. What would count as evidence that the architecture helps

The architecture helps only if **all** of the following hold:

1. **Context is used.** Relevant context changes the output in the predicted
   direction; irrelevant context does not.
2. **The change is attributable.** The effect survives the repeat-noise floor
   and the component ablations.
3. **The claims are grounded.** A human-audited sample shows the claim is
   supported by the turn it cites and the turn is supported by the source it
   was given.
4. **The panel adds value.** The simulation beats a direct LLM forecast, a
   demographics-only baseline, and the majority/climatology baseline on a
   pre-registered, prospective sample.
5. **The result is robust.** It survives model swap, prompt paraphrase, seed
   variation and panel-composition variation.
6. **The uncertainty is honest.** The report carries the interval, the sample
   size, the baseline and the caveats.

If only (1) holds, the system is a context-sensitive text generator. If only
(4) holds, it may be a lucky prompt. The claim needs the conjunction.

## 8. What would falsify it

- The full-context condition is indistinguishable from no-context on a
  planted-fact task.
- A distractor moves the output as much as the relevant source.
- Counterfactual sign accuracy is at chance.
- Claim-to-turn entailment is low on a human-audited sample.
- A direct LLM forecast matches or beats the panel on the same concepts.
- Synthetic variance is far below the human variance on a benchmark with
  known distributions.
- Board distributions are no closer to public data than the no-interaction
  ablation.
- The result disappears under a prompt paraphrase or a model swap.

Any one of these is a publishable negative result and a reason to narrow the
product claim.

---

## 9. What to build in this repository

### 9.1 Trace additions

Add to `AgentTurn` (or a parallel `TurnContext` record):

- `source_ids: list[str]` — which seed items the prompt contained;
- `source_spans: list[Span]` — the character ranges shown, for entailment;
- `archetype_versions: dict[str, int]` — which library rows enriched the
  persona;
- `prompt_hash: str` — SHA-256 of the exact prompt;
- `context_tokens: int` — how much material the model saw;
- `search_query: str | None` and `search_result_ids: list[str]`.

These are provenance, not new behaviour. They let every context metric be
computed after the fact.

### 9.2 Evaluation package

```
src/synthsim/evaluation/
  __init__.py
  context.py      # C1-C7: attribution, entailment, rot, retrieval
  fidelity.py     # A1-A5: distribution distance, consistency, collapse
  dynamics.py     # S1-S5: engagement, cascades, herding, polarisation
  reliability.py  # R1-R5: test-retest, variance decomposition, robustness
  judges.py       # judge validation, position swap, kappa
  report.py       # assemble a machine-readable evaluation record
```

Keep it deterministic and trace-only where possible. Model-judged metrics must
go through `AccountingLLMProvider` so they are costed like any other call.

### 9.3 Storage and API

- `eval_studies`, `eval_conditions`, `eval_items`, `eval_scores`,
  `eval_judgments` tables, append-only, with the same discipline as the credit
  ledger;
- `GET /runs/{id}/evaluation` for per-run metrics;
- `GET /evaluations/{study_id}` for a study;
- `POST /evaluations` to register a pre-registered study;
- a `scripts/evaluate.py` CLI for offline runs.

Do not store human labels and model judgments in the same column. They are
different evidence and must be distinguishable.

### 9.4 Tests

- A deterministic golden trace with a known source and a known claim; assert
  every context metric recomputes by hand.
- A unit test for each distance metric against a hand-computed example.
- A test that the judge wrapper refuses to score without a judge model id and
  prompt hash.
- A test that a study without a pre-registered primary metric cannot be
  marked `complete`.
- A property test that an irrelevant source cannot produce a larger
  attribution score than a relevant one on a synthetic pair.

---

## 10. Pitfalls that will otherwise produce a false positive

1. **Circular judging.** An LLM judging an LLM's output, with no human anchor,
   measures style and self-preference. Validate the judge first.
2. **Benchmark contamination.** A public benchmark can be in the training data.
   Use held-out, future or private concepts.
3. **Pooling non-exchangeable runs.** Different panels, models, seeds and dates
   are not one sample. Cluster or stratify.
4. **Optimising on the benchmark.** If the prompt is tuned on the test set, the
   score is a training result.
5. **Reporting the best metric.** Pre-register one primary metric; report the
   rest as secondary.
6. **Confusing traceability with groundedness.** A citation to a hallucinated
   turn is not evidence.
7. **Confusing mean alignment with fidelity.** Low variance can make the mean
   look right while the distribution is wrong.
8. **Confusing a within-trace association with a causal effect.** The board
   sway claim is an association; an ablation is needed for causation.
9. **Ignoring the noise floor.** A panel effect smaller than same-spec repeat
   variation is not an effect.
10. **Using the word "accuracy" for a descriptive hit rate.** The repo already
    forbids this; keep the rule in the evaluation layer too.

---

## 11. A short answer to "does it produce true context-driven results?"

Not established. The architecture has the **plumbing** for context-driven
behaviour: the prompt carries the material, the boards carry norms and mood,
the trace records every turn, and the report cites turns. The first real-model
run (OpenCode Go, `glm-5.3-flash`, 80 calls) is **mixed**: the true
offer terms moved the panel by 8.0 repeat-noise units, so the context was used,
but an irrelevant company-history source also moved it by 4.2 units, so the
invariance condition failed. That is exactly the kind of result this programme
exists to expose.

The repository's older evidence still applies: the model is not reproducible at
a fixed seed, the report's headline fields are partly constant or restatements
of the input configuration, and there is no representative outcome sample. The
next step is a larger multi-concept, multi-model context-ablation study, then a
human-fidelity benchmark and a prospective forecast. Until those exist, the
honest statement is:

> The output is synthetic and unvalidated. It is a prompt-and-trace simulation,
> not a measurement of a real population, and no result in this repository
> shows that it predicts anything.

---

## 12. Sources

**Fetched directly (2026-11-12):**

- Wu, Z., Peng, R., Ito, T., Onizuka, M. and Xiao, C. (2026), "LLM-Based
  Social Simulations Require a Boundary", arXiv:2506.19806v3.
  <https://arxiv.org/html/2506.19806v3> — 21-paper review; 14 with ground
  truth; all 14 checked mean alignment, 9 checked variance; most reported
  lower variance than humans; "average persona" argument.
- Räisä, O., van Breugel, B. and van der Schaar, M. (2025), "Position: All
  Current Generative Fidelity and Diversity Metrics are Flawed", ICML 2025,
  arXiv:2505.22450. <https://arxiv.org/abs/2505.22450> — current fidelity and
  diversity metrics have failure cases; use with sanity checks.
- Park, J. S. et al. (2024, revised 2026), "LLM Agents Grounded in Self-Reports
  Enable General-Purpose Simulation of Individuals", arXiv:2411.10109.
  <https://arxiv.org/abs/2411.10109> — 1,052 Americans; interview/survey/both
  agents at 83%/82%/86% of two-week test-retest consistency; demographics-only
  74%.
- Es, S., James, J., Espinosa-Anke, L. and Schockaert, S. (2023, revised
  2025), "Ragas: Automated Evaluation of Retrieval Augmented Generation",
  arXiv:2309.15217. <https://arxiv.org/abs/2309.15217> — reference-free
  faithfulness, answer relevance, context precision/recall.
- Collins, A., Koehler, M. and Lynch, C. (2024), "Methods That Support the
  Validation of Agent-Based Models: An Overview and Discussion", JASSS 27(1) 11.
  <https://www.jasss.org/27/1/11.html> — nine validation-supporting methods:
  data analytics, docking, empirical validation, sampling, visualisation,
  bootstrapping, causal analysis, inverse generative social science,
  role-playing.
- Hong, K., Troynikov, A. and Huber, J. (2025), "Context Rot: How Increasing
  Input Tokens Impacts LLM Performance", Chroma technical report.
  <https://research.trychroma.com/context-rot> — 18 models; performance
  degrades with input length; distractors and low needle-question similarity
  worsen it; focused context beats full context on LongMemEval.
- SimBench (Hu, T. et al., 2025), <http://simbench.tiancheng.hu> and
  <https://arxiv.org/abs/2510.17516> — 20 datasets, 130+ countries, top score
  40.80/100, no benefit from inference-time compute, alignment-simulation
  trade-off. Licence CC BY-NC-SA 4.0 on the project page.

**Read through search, not directly fetched:**

- Larooij, M. and Törnberg, P. (2026), "Validation is the central challenge for
  generative social simulation: a critical review of LLMs in agent-based
  modeling", *Artificial Intelligence Review* 59(1):15,
  doi:10.1007/s10462-025-11412-6. Abstract and review scope read through the
  Springer and UvA DARE search results; the publisher page did not load.
- Xie, Y. et al. (2026), "Evaluating the statistical realism of LLM-generated
  social science data", *PNAS*,
  doi:10.1073/pnas.2538145123. Abstract, significance statement and conclusion
  read through search and PubMed; the publisher returned 403.
- Argyle, L. P. et al. (2023), "Out of One, Many: Using Language Models to
  Simulate Human Samples", *Political Analysis*, arXiv:2209.06899. Abstract
  and the "algorithmic fidelity" framing read through search.
- Bisbee, J. et al. (2024), "Synthetic Replacements for Human Survey Data? The
  Perils of Large Language Models", *Political Analysis*. Findings on variance
  collapse and coefficient sign flips read through the repo's
  `docs/research_frameworks.md` and search results.
- Gao, H. et al. (2025), "Take caution in using LLMs as human surrogates",
  *PNAS*, doi:10.1073/pnas.2501660122. Read through search; publisher blocked.
- Chen, X. et al. (2026), virtual Global Preference Survey across 74 countries,
  *Nature Human Behaviour*, doi:10.1038/s41562-026-02611-4. Individual-level
  R-squared figures read through search.
- Cummins, J. (2026), "The Threat of Analytic Flexibility in Using Large
  Language Models to Simulate Human Data",
  doi:10.1177/25152459261461505. 252 configurations, r = .23 to .84 read through
  search.
- SoMe benchmark (2025), "A Realistic Benchmark for LLM-based Social Media
  Agents", AAAI. Search result and abstract only; the AAAI page was protected
  by a bot check.
- Shi, L. et al. (2025), "Judging the Judges: A Systematic Study of Position
  Bias in LLM-as-a-Judge", IJCNLP 2025; and the Openlayer LLM-as-judge guide.
  Position-flip rates and mitigation advice read through search.
- OASIS (arXiv:2411.11581) evaluation details are from the repository's
  `docs/research_frameworks.md`, which records the paper's ~30% normalised
  RMSE and the "agents herd more than humans" finding.

**UNVERIFIED:**

- The exact wording of the PNAS SSDataBench results and the number of models
  and surveys is from the abstract/significance text; the full methods and
  tables were not fetched. **UNVERIFIED as a direct quotation.**
- The exact Springer review counts (35 papers, validation categories) are from
  the search snippet and the UvA abstract; the full text was not fetched.
  **UNVERIFIED as a direct quotation.**
- The SimBench leaderboard score of 40.80/100 is from the project page, not
  from the paper's table. **UNVERIFIED as a paper figure.**
- The vendor claim of 86% distribution accuracy for "Artificial Societies"
  appears in a secondary summary and is not used as evidence here.
  **UNVERIFIED and not relied on.**
- The 25%-50% position-flip range is a summary across studies, not a single
  estimate from one dataset. **Treat as a range, not a point estimate.**
- No human-fidelity, context-ablation or prospective forecasting result has
  been produced for synthsim. Every pass condition in this document is a
  **proposed threshold**, not a result.
