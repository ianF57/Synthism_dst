# The panel decision

**Status:** implemented 2026-10-22. This is a deterministic verdict over
generated stances. It is not a prediction about real people, and it is not a
claim that the synthetic panel is accurate.

---

## 1. Why the report said "no consensus"

The generated overview was asked to summarise the report's **claims** and to
avoid inventing agreement. That is the right instinct for a summary and the
wrong shape for a decision. Two failures followed:

1. **It counted the wrong thing.** The counted fallback measured the share of
   turns from the largest **segment**, not the agents' positions. A panel split
   evenly across three segments read as "no consensus" even when almost every
   agent ended on the same side.
2. **It answered a question nobody asked.** A launch team does not need a
   paragraph on which every agent agrees. It needs to know what to do. A panel
   where 49 of 50 agents end negative has decided something, even though it has
   not written a unanimous statement.

The verdict is now computed before any model writes, from the agents' final
stances. The overview explains it. It cannot replace it with "no clear
consensus".

## 2. The rule

`:data:`synthsim.decision.RULE` is the source of truth; this is the same rule in
prose.

1. **One vote per agent.** An agent that speaks five times is still one
   participant. Its vote is the **last stance it stated**. An agent that never
   stated a position is counted in the panel size but does not vote.
2. **A decision floor.** With fewer than **10 stated positions**, the verdict is
   **test further**, regardless of the split. A three-person panel that happens
   to be unanimous has not decided anything a launch team should act on.
3. **The directional rule**, once the floor is met:

   | Condition | Verdict |
   |---|---|
   | Negative share at least 70%, or mean stance at or below -0.5 | **Do not proceed as written** |
   | Positive share at least 70%, or mean stance at or above +0.5 | **Proceed** |
   | Positive plurality below 70%, mean below +0.5 | **Proceed with changes** |
   | Negative plurality below 70%, exact tie, or no stated stances | **Test further** |

   The negative plurality branch is "test further", not "do not proceed":
   a narrow negative lead is a reason to test the deciding group, not a mandate
   to kill the product. The positive plurality branch is "proceed with changes":
   the product has more support than opposition, and the main objection is the
   thing to change.

4. **Agreement is reported beside the verdict, never instead of it.**
   `strong` at 75% or more on one side, `lean` at 60%, `divided` below 60%,
   `none` with no stated positions. A divided panel still gets a verdict, and
   its dissent share and representative turns are shown.

5. **Confidence** combines sample size, the margin between the sides and
   cohesion:

   ```
   sample   = min(1, n / 30)
   margin   = |positive - negative| / n
   cohesion = 1 - 2 * min(positive, negative) / n
   score    = 0.30 * sample + 0.35 * margin + 0.35 * cohesion
   ```

   `high` at 0.70 or above, `medium` at 0.45, `low` below. The score is a
   property of the trace, not a probability that the verdict is right.

6. **Trend** compares each agent's first and last stated stance. A mean change
   of at least +0.25 is improving, -0.25 or worse is worsening, otherwise
   stable. One round of stances gives `unknown`, not "stable".

## 3. What the reader sees

The report opens with the verdict card, not with prose:

- verdict, headline and the next action;
- confidence and agreement badges, with `n` stated of the panel;
- the final split as a bar, the mean stance and the trend;
- the reasons, drawn from the report's objection, highlight and contrast
  claims, each with citations;
- **where the panel sits**: agents clustered by segment and final side, with a
  representative quote;
- **hive movement**: how many agents moved toward or against the product, stayed
  put, or never stated a position;
- **what happened on the boards**: per platform, the final stance split, the
  most-reacted post and the segment that dominated it;
- the method and caveats behind a disclosure.

The generated overview is collapsed below the verdict. The findings remain
below it, fully cited. The page is laid out so the answer comes first and the
reading comes second.

## 4. Worked examples

- **49 negative, 1 positive, 50 stated.** Verdict **do not proceed as written**,
  confidence **high**, agreement **strong**, dissent 0.02. This is the run that
  previously read "no consensus".
- **30 positive, 20 negative.** Verdict **proceed with changes**, agreement
  **divided**, because the positive side is a 60% plurality below the 70%
  supermajority and the mean is below +0.5. The main objection is the change to make.
- **28 negative, 22 positive.** Verdict **test further**, because the negative
  lead is below 70% and the mean is above -0.5. The headline names the split and
  the group to test.
- **3 positive, 0 negative.** Verdict **test further**: below the 10-agent
  decision floor. The old rule would have said "proceed" on three agents.

## 5. What this does not establish

- It does not measure real people. The agents are generated from broad
  categories, and their stances are model output.
- It does not predict what a real audience will do. A verdict is a decision
  about the synthetic panel.
- Confidence is not accuracy. It says how clear this trace is, not whether the
  trace is right.
- A large panel can still be wrong in the same direction. The product's standing
  claim remains: synthetic, not validated, not a substitute for real research.
- The lexicon fallback for runs without stated stances is weaker than a stated
  vote and is labelled in `method` and in the caveats.

## 6. Where the code lives

- `src/synthsim/decision.py`: the rule, clusters, movement and per-board split.
- `src/synthsim/report.py`: attaches the decision when the report is built.
- `src/synthsim/overview.py`: explains the decision; it cannot overturn it.
- `scripts/backfill_decisions.py`: adds the decision to reports built before it
  existed. The report and its Markdown are derived; the trace is canonical.
- `tests/test_decision.py`, `tests/test_overview.py`,
  `tests/test_read_endpoints.py`: the rule, the explanation and the read paths.

## 7. Research basis

This section records what the rule is grounded in and what it is not.

- **Consensus has no agreed measurement rule.** A scoping review of 287
  consensus-oriented Delphi studies found that 81% defined consensus as
  percentage agreement but operationalised it differently, with a mean cut-off
  of 73.1% (SD 8.3), median 75%, range 40 to 100. Only 36% pre-specified the
  criterion. A separate sample of 100 Delphi studies found 98 claimed to assess
  consensus, 72 defined it, and 64 defined it a priori. The reviews recommend a
  pre-declared rule plus a published degree of agreement. That is what this
  module does.
- **Seventy percent is a convention, not a truth.** 70% was the most common
  cut-off (n=87), followed by 75% (n=49) and 80% (n=67). The rule exposes 70% as
  a fixed parameter and labels it an engineering choice.
- **The mean, not the median, is the central estimate.** On a bounded,
  polarised scale the median can return an extreme carried by a bare majority;
  the arithmetic mean better represents the compromise. The median is reported
  but not used for the verdict. The source is a preprint, so this is a
  reasoned default rather than a settled result.
- **Equal weights.** With few judgments per agent, estimated reliability
  weights are too noisy to beat a simple average. Every agent has one vote.
- **The verdict is deterministic, not LLM-judged.** Repeated LLM judge calls
  flip pairwise preferences at a material rate under small prompt changes. The
  verdict does not depend on a judge call; the generated overview explains it
  and cannot change it.
- **Trajectory matters.** OASIS reports that LLM agents can drift toward
  extremes over rounds, so the final stance is not treated as the whole story:
  first and last stance, trend and movement clusters are reported beside it.
- **Polarization is a separate diagnostic.** The Koudenburg, Kiers and Kashima
  index is `P = 1.07*f2b + 1.35*f3 + 1.98*f4`, 0 to 100, over pairwise
  distances across the five stance categories. It is displayed beside the
  verdict, not used to produce it.
- **What is not implemented.** Van der Eijk's signed agreement `A` is the
  literature's primary measure of agreement on ordered rating scales. This
  build reports the simple side share and the polarization index instead. `A`'s
  layer construction is not implemented, and the side share is labelled as a
  share rather than presented as `A`. A sample-size floor and the confidence
  formula are engineering heuristics; the verified literature does not supply
  a validated floor for synthetic agents.

Sources: Schifano and Niederberger, "How Delphi studies in the health sciences
find consensus: a scoping review", *Systematic Reviews* 14:14 (2025),
doi:10.1186/s13643-024-02738-3; Diamond et al., *Journal of Clinical
Epidemiology* 67(4):401-409 (2014), doi:10.1016/j.jclinepi.2013.12.002; van der
Eijk, "Measuring Agreement in Ordered Rating Scales", *Quality & Quantity*
35:325-341 (2001), doi:10.1023/A:1010374114305; Koudenburg, Kiers and Kashima,
"A New Opinion Polarization Index Developed by Integrating Expert Judgments",
*Frontiers in Psychology* 12:738258 (2021), doi:10.3389/fpsyg.2021.738258;
Huang, Broomell and Golman on equal weighting, doi:10.1037/dec0000187; the
LLM-as-a-Judge survey, arXiv:2411.15594; OASIS, arXiv:2411.11581. The full
research record and the verification votes will be kept with this change.
