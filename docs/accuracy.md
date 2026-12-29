# Scoring predictions: the validation scorecard

**Status:** implemented 2026-10-22. It is a descriptive scoring method, not a
validation of the product. No representative outcome data is bundled, and no
score in this repository is evidence that synthsim predicts real behaviour.

The package's standing claim is unchanged: output is synthetic, generated agent
text, and not a measurement of any real population. This document explains how
to keep score honestly without turning a small, self-selected set of outcomes
into a marketing number.

---

## 1. What was missing

The backtest harness already enforced the two things that make a comparison
credible:

1. predictions are committed with a SHA-256 digest before any outcome is entered;
2. an outcome cannot be recorded without a commitment, cannot predate it, cannot
   be revised, and must observe the committed metric.

What it did not do was score the result properly. It returned a hit count and
called the ratio `accuracy`, with no interval, no baseline, no calibration and no
sample floor. A 2-of-3 fixture and a 200-case study looked like the same kind of
number. They are not.

## 2. What counts as an outcome

An outcome is an observed value for the metric a prediction committed to. It is
recorded through `POST /runs/{run_id}/outcomes`, after the commitment, with a
source that names where the observation came from. The harness refuses:

- an outcome with no commitment;
- an outcome whose metric is not the committed metric;
- an outcome dated before the commitment, or more than five minutes in the
  future;
- a second outcome for the same prediction;
- any outcome at all if the stored prediction set no longer reproduces its
  commitment.

That ordering is what makes the later score a comparison rather than a
reconstruction. It does not make the outcome sample representative, and it does
not make the outcome correct. Both are separate problems, discussed in section 8.

## 3. What can be committed

A prediction carries:

| Field | Meaning |
|---|---|
| `prediction_id` | Unique within the commitment |
| `statement` | The claim in words |
| `metric` | The metric the outcome must observe |
| `expected_direction` | `up`, `down` or `flat` |
| `expected_value` | Optional point prediction, in the metric's unit |
| `probabilities` | Optional `up`/`down`/`flat` probabilities summing to 1 |

A direction alone supports a hit rate. A probability supports the Brier score,
log loss and calibration. A point value supports MAE, RMSE and a rank
correlation. The three are scored separately, and a prediction is never given
credit for a form it did not commit.

Probabilities are part of the commitment. They are included in the digest when
present. When absent, they are omitted from the digest, so a commitment written
before this feature existed still re-derives exactly and does not read as
tampered. `tests/test_validation.py` pins both directions.

## 4. The metrics

### 4.1 Direction hit rate and its interval

For `n` matched outcomes with a stated direction, let `k` be the number whose
observed direction equals the committed one:

```
hit rate = k / n
```

The report prints a Wilson score interval, not a normal approximation
(Wilson, 1927):

```
(p + z^2/(2n) +/- z * sqrt(p(1-p)/n + z^2/(4n^2))) / (1 + z^2/n)
```

with `z = 1.96` for a 95% interval. At `n = 0` the interval is undefined and the
report returns nulls rather than `(0, 0)`. The interval is a statement about
sampling error under an independence assumption. It says nothing about whether
the outcomes are representative.

### 4.2 Multi-class Brier score

For each prediction with committed probabilities `p` and observed direction `y`:

```
Brier = mean_i sum_k (p_ik - y_ik)^2
```

`y` is one-hot. The range is 0 to 2; lower is better; a uniform forecast scores
2/3. The report also prints a percentile bootstrap interval (2,000 resamples,
fixed seed `20261019`), so the interval is reproducible from the same inputs.

The Brier score is a strictly proper scoring rule (Brier, 1950; Gneiting and
Raftery, 2007): the best expected score is obtained by reporting the true
probability, not by reporting a confident one. That is why it is preferred to a
hit rate for a probabilistic forecast.

### 4.3 Log loss

```
log loss = -mean_i ln(p_i,observed)
```

with the observed probability clipped to `1e-12`. Lower is better. It penalises
confident errors more sharply than the Brier score.

### 4.4 Calibration and ECE

Predictions are binned by their confidence, the largest of the three
probabilities. A prediction is correct when its most likely direction is the
observed one. For bin `b` with `n_b` members, mean confidence `conf_b` and
accuracy `acc_b`:

```
ECE = sum_b (n_b / n) * |acc_b - conf_b|
```

The report always returns the five bins that produced the ECE, including empty
bins. ECE depends on the bin count and is not a proper scoring rule; it is a
diagnostic (Naeini et al., 2015; Guo et al., 2017). It is never reported alone.

### 4.5 Point predictions

For pairs where both `expected_value` and `observed_value` exist:

```
MAE  = mean |predicted - observed|
RMSE = sqrt(mean (predicted - observed)^2)
```

Spearman's rho is computed on average ranks, with ties averaged. It is returned
only when there are at least three pairs and both sides vary. A constant side
has no defined rank correlation, so the report returns null rather than `0.0`.

Point errors are **not pooled across different metrics**. An MAE over a share
and an MAE over a count do not share a unit, so the per-metric table is the
readable one.

### 4.6 Baselines and skill

A hit rate is unreadable without a reference. The report computes:

- **Majority direction:** the most frequent observed direction in the sample.
  Predicting it always gives `majority_baseline_accuracy`.
- **Accuracy skill:** `(accuracy - majority) / (1 - majority)`. This is zero when
  the product does exactly as well as always guessing the majority, and negative
  when it does worse. It is null when the majority is the whole sample, because
  the denominator is zero.
- **Climatology Brier baseline:** a constant forecast equal to the observed base
  rates of the three directions, scored on the same predictions.
- **Brier skill:** `1 - Brier / Brier_baseline`. Zero means no improvement over
  climatology; negative means worse.

The majority and climatology baselines are computed in-sample, which makes them
optimistic. That is deliberate: a score that cannot beat an optimistic baseline
has shown nothing.

## 5. The sample floor and the status field

`MIN_DISPLAY_N` is 30 matched outcomes. The report has three statuses:

| Status | Meaning |
|---|---|
| `no_outcomes` | Nothing matched; no score exists |
| `insufficient` | Fewer than 30 matched outcomes; figures are printed for auditability, with a caveat |
| `descriptive` | At least 30 matched outcomes; still descriptive, never validated |

There is deliberately no `validated` status. Thirty is a reporting convention,
not a statistical guarantee: it keeps a 2-of-3 fixture from looking like a
result. The interval, not the status, is the honest statement of uncertainty.

## 6. A worked example

The shipped fixture (`fixtures/backtest_fixture.json`) has three predictions and
three hand-written outcomes. It is labelled as a fixture and is not a result.

| Prediction | Expected | Observed | Hit |
|---|---|---|---|
| FIX-1 | up | up | yes |
| FIX-2 | flat | down | no |
| FIX-3 | down | down | yes |

- Hit rate: `2/3 = 0.667`.
- Wilson 95% interval at n=3: approximately `[0.208, 0.939]`. The interval is
  almost the whole unit range, which is the correct reading of three cases.
- Majority direction: `up`, at `2/3`.
- Accuracy skill: `(0.667 - 0.667) / (1 - 0.667) = 0`.

So the fixture's apparent "67% accuracy" is exactly the majority baseline. It
has shown no skill. This is the reason the scorecard exists.

A probabilistic toy example from the tests commits two probabilities:
`(0.6, 0.3, 0.1)` and `(0.2, 0.7, 0.1)`, with observed directions `up` and
`down`. Both are correct. The Brier score is `0.20`, the ECE is `0.35` (both
were underconfident at 0.6 and 0.7), and the Brier skill against climatology is
`0.60`. The report prints the bins with the ECE, so a reader can see where the
gap comes from.

## 7. Per-run and pooled scores

**Per run:** `GET /runs/{run_id}/backtest` returns the commitment, the outcome
comparison, the legacy `accuracy` field and the full `validation` object.

**Pooled:** `GET /backtest/scorecard` returns every commitment owned by the
caller, scored together. Fixtures are excluded by default and counted in
`fixtures_excluded`; pass `include_fixtures=true` to include them, which also
attaches the fixture caveat. A commitment that fails to re-derive its digest is
excluded and counted in `tampered`.

Pooling has its own caveat. Different runs may use different panels, models,
seeds and dates, and an outcome recorded for one run is not exchangeable with an
outcome for another. The pooled figures describe the collection, not a validated
setup.

## 8. What the score does not establish

1. **Representativeness.** Outcomes are whatever the operator recorded. They are
   not a random sample of the population the product claims to speak about.
2. **Independence.** The Wilson and bootstrap intervals assume independent
   observations. Multiple predictions from one run, or several runs sharing a
   model and seed, are not independent.
3. **Outcome quality.** A percentage published by an interested party is not an
   audited measurement. The source field records where it came from; it does not
   certify it.
4. **Model drift.** A closed model can change under the same prompt. The run
   records the model id and digest, but a provider update can still change
   behaviour between the prediction and the outcome.
5. **Multiple comparisons.** Looking at many metrics and choosing the best one
   inflates the apparent result. The report shows all committed metrics, not a
   selected one, but a reader can still cherry-pick.
6. **Analytic flexibility.** The validation literature records human-silicon
   correlations from r = .23 to .84 across configurations (Cummins, 2026, read
   through search). Pre-registration is the mitigation, not a cure.
7. **Causality.** A positive score does not show that the panel caused the
   outcome, or that the simulation would have forecast it.
8. **Calibration is not accuracy.** A well-calibrated forecast can be
   uninformative; an accurate-looking hit rate can be the base rate. Both are
   reported, and the baseline is the point of comparison.

No number from this module should be described as the product's accuracy. The
correct description is "a descriptive score over n committed outcomes, with the
sample and caveats attached".

## 9. Procedure

1. Run the simulation.
2. Before looking for outcomes, commit predictions with
   `POST /runs/{run_id}/backtest`. Include `probabilities` when you can state
   them, and `expected_value` when the metric has a unit.
3. After the outcome exists, record it with `POST /runs/{run_id}/outcomes`,
   naming the metric and the source.
4. Read `GET /runs/{run_id}/backtest` for the per-run view.
5. Read `GET /backtest/scorecard` for the pooled view. Keep fixtures out of it.
6. Report the sample size, the interval, the baseline comparison and the
   caveats, in that order.

## 10. Sources

- Brier, G. W. (1950), "Verification of Forecasts Expressed in Terms of
  Probability", *Monthly Weather Review* 78(1):1-3,
  doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.
- Wilson, E. B. (1927), "Probable Inference, the Law of Succession, and
  Statistical Inference", *Journal of the American Statistical Association*
  22:209-212, doi:10.1080/01621459.1927.10502953.
- Gneiting, T. and Raftery, A. E. (2007), "Strictly Proper Scoring Rules,
  Prediction, and Estimation", *JASA* 102(477):359-378,
  doi:10.1198/016214506000001437. Author-hosted PDF:
  https://www.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
- Naeini, M. P., Cooper, G. F. and Hauskrecht, M. (2015), "Obtaining Well
  Calibrated Probabilities Using Bayesian Binning", AAAI 2015,
  doi:10.1609/aaai.v29i1.9602. The ECE definition used here is from this line of
  work.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017), "On Calibration of
  Modern Neural Networks", arXiv:1706.04599.
- Murphy, A. H. (1988), "Skill Scores Based on the Mean Square Error and Their
  Relationships to the Correlation Coefficient", *Monthly Weather Review*
  116:2417-2424.
- Park, J. S. et al. (2024), "Generative Agent Simulations of 1,000 People",
  arXiv:2411.10109.
- Argyle, L. P. et al. (2023), "Out of One, Many: Using Language Models to
  Simulate Human Samples", *Political Analysis*, arXiv:2209.06899.
- Bisbee, J. et al. (2024), "Synthetic Replacements for Human Survey Data? The
  Perils of Large Language Models", *Political Analysis*.
- Gao, H. et al. (2025), "Take caution in using LLMs as human surrogates",
  *PNAS*, doi:10.1073/pnas.2501660122 (read through search; publisher returned
  403).
- Chen, X. et al. (2026), virtual Global Preference Survey across 74 countries,
  *Nature Human Behaviour*, doi:10.1038/s41562-026-02611-4 (read through search).
- Cummins, J. (2026), "The Threat of Analytic Flexibility in Using Large Language
  Models to Simulate Human Data", doi:10.1177/25152459261461505 (read through
  search).

## 11. UNVERIFIED

- The exact wording of the Gneiting and Raftery definitions was not re-read from
  the publisher's PDF because the author-hosted PDF returned a certificate error.
  The formulas used here are the standard quadratic and logarithmic scores and
  the bibliographic record is cited. **UNVERIFIED as a direct quotation.**
- The PNAS and Nature Human Behaviour details were read through search results,
  not from the publisher pages. **UNVERIFIED as direct quotations.**
- The 30-outcome display floor is a product convention, not a result from any
  cited study. **It is a reporting rule, not a statistical threshold.**
