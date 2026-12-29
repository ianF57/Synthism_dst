# Framework research: OASIS, MiroFish and the validation literature

**Status:** research record, written 2026-10-22. It is a design record, not an
evaluation of this product. Nothing here says synthsim predicts anything.

**Method.** Primary sources were opened directly where the server allowed it.
Where a source returned an access error, the finding is marked as read through
search and is not quoted as if it were fetched. The last section lists which is
which. No code was copied from an AGPL project.

---

## 1. Why this review was done

The product already runs a social simulation on named boards and produces a
cited report. Two questions were open:

1. What do the leading open multi-agent simulation frameworks do that this
   engine does not?
2. Can any of them supply an accuracy metric, or does that have to be built and
   defended here?

The short answer to (2) is that none of them supplies one that can be adopted as
a validation of this product. OASIS reports a comparison to real propagation
data with a large error, MiroFish's README reports no quantitative accuracy
metric at all, and the validation literature is explicit that a synthetic panel
is not a representative sample. The accuracy work therefore had to be designed
here, and it is documented in `docs/accuracy.md`.

---

## 2. OASIS (CAMEL-AI)

**What it is:** a scalable open-source social media simulator with LLM agents,
modelled on X and Reddit. Licence: Apache-2.0, so it can be adopted. This repo
already wraps it behind `EngineAdapter` (`ENGINE=oasis`).

**Architecture and features.**

- Platforms are selected through `DefaultPlatformType`; the environment is
  stepped like a PettingZoo environment (`make`, `reset`, `step`, `close`).
- Recommenders: the GitHub README names "interest-based and hot-score-based
  recommendation algorithms", with a later OpenAI-embedding option for a
  Twhin-Bert recommender.
- Action space: the README claims 23 actions. The Reddit example exposes
  `LIKE_POST`, `DISLIKE_POST`, `CREATE_POST`, `CREATE_COMMENT`, `LIKE_COMMENT`,
  `DISLIKE_COMMENT`, `SEARCH_POSTS`, `SEARCH_USER`, `TREND`, `REFRESH`,
  `DO_NOTHING`, `FOLLOW` and `MUTE`; later updates add report, group chat, quote
  and an interview action.
- Scale: the paper claims up to one million agents.
- The GitHub README documents no memory subsystem.

**Evaluation, from the paper (arXiv:2411.11581):**

- Information spreading was compared against 198 real propagation instances from
  Twitter15/Twitter16. The paper reports "error margin of normalized RMSE around
  30%" and states that "the depth of OASIS simulation propagation is smaller than
  the real-world propagation".
- The herd-effect experiment was compared with Muchnik et al. The paper's finding
  is that "Agents are more inclined to herd effect, while humans possess a
  stronger critical mind".
- Group polarisation was evaluated on a hypothetical dilemma, not against a
  real-world dataset. The misinformation experiment compared simulated true-news
  posts with simulated false-news posts, not with a real outcome.
- The paper acknowledges that "data limitations hinder its ability to accurately
  represent nuanced user profiles" and that "the simplified design of our RecSys
  struggles to model intermediary users".

**What this means for synthsim.** OASIS is a strong substrate, and its action
space and recommender show what a fuller simulation can express. Its own
evaluation is also a warning: a ~30% normalized RMSE against real propagation
and agents that herd more than humans are not evidence that a synthetic panel
predicts a real audience. The named-board implementation in this repo already
uses a transparent version of the visibility mechanism OASIS demonstrates. The
parts not adopted are the interest-embedding recommender, the follow/mute/search
graph and the million-agent scale, because each adds an unmeasured cause or a
large operational cost without improving the report's claims.

## 3. MiroFish

**What it is:** an open-source "swarm intelligence" prediction engine. Licence:
**AGPL-3.0**. Under this repo's licence rule, AGPL projects are read-only
references; no code is adopted.

**Pipeline, from the README:**

1. **Graph building:** "Seed extraction & Individual/collective memory injection
   & GraphRAG construction".
2. **Environment setup:** "Entity relationship extraction & Persona generation &
   Agent configuration injection".
3. **Simulation:** "Dual-platform parallel simulation & Auto-parse prediction
   requirements & Dynamic temporal memory updates".
4. **Report generation:** "ReportAgent with rich toolset for deep interaction with
   post-simulation environment".
5. **Deep interaction:** "Chat with any agent in the simulated world & Interact
   with ReportAgent".

The simulation layer is OASIS. The stack also requires a Zep Cloud API key, and
the README does not explain Zep's architectural role in detail.

**Validation.** The README contains no quantitative accuracy metric, no benchmark
and no ground-truth comparison. Its claims are qualitative ("high-fidelity",
"precisely deduce future trajectories"). That is not a criticism of the
engineering; it is the reason its accuracy posture cannot be copied.

**What synthsim adopted.** The one feature that clearly fills a gap in this
engine is individual memory across turns. MiroFish names individual and
collective memory, and dynamic temporal updates. This repo now implements a
bounded, deterministic version of individual memory in board mode: each turn
recalls the agent's own recent turns and the reactions those turns received.
It is trace-grounded and adds no external store.

**What synthsim did not adopt.**

- **GraphRAG and Zep.** They require an external graph/vector service and a
  second retrieval pipeline whose contribution would be unmeasured. The product
  already extracts source text and cites where it came from.
- **ReportAgent with tools.** The report here is deliberately deterministic and
  cited. An LLM agent writing the report would make the claims harder to audit,
  which is the opposite of this product's discipline.
- **Chat with any agent.** Valuable, but it creates an unbilled LLM endpoint and
  a new synthetic-output surface. It needs a pricing and claims decision before
  it can ship, so it is recorded as a gap rather than implemented quietly.
- **Dual-platform simulation as a separate mode.** The board mode already routes
  turns across platforms in one run.

## 4. AgentSociety

**What it is:** a large-scale social simulator that combines LLM-driven agents, a
simulated societal environment and a simulation engine (arXiv:2502.08691).

**Reported features and scale:** social lives for "over 10k agents" and "5
million interactions"; support for "surveys, interviews, and interventions"; five
demonstration areas (political polarisation, inflammatory-message spread,
universal basic income, hurricane shocks, urban sustainability).

**Validation:** the paper claims "the alignment between AgentSociety's outcomes
and real-world experimental results" and presents five case studies. The abstract
does not give a metric or a benchmark table.

**What this means for synthsim.** AgentSociety shows that surveys, interviews and
interventions are natural extensions of a simulated population. The interview
capability is the most relevant gap for this product. It is deferred for the
billing and claims reasons above, not because it is technically hard.

## 5. Generative Agents

**What it is:** the Stanford "Smallville" architecture (arXiv:2304.03442). The
abstract describes agents that "store a complete record of the agent's
experiences using natural language", "synthesize those memories over time into
higher-level reflections", and retrieve memories "dynamically to plan behavior".

**Evaluation:** 25 agents in a sandbox, judged on whether they produce
"believable individual and emergent social behaviors", with an ablation showing
each component contributes to believability. It is a believability evaluation,
not a prediction-accuracy benchmark.

**What synthsim adopted.** The memory principle, in the smallest form that fits
this engine: a bounded recall of the agent's own turns, with the reactions those
turns received, in board mode only. Reflection and planning are not implemented:
the engine's turn structure is one action per turn, and a reflection pass would
add an LLM call whose effect on the report is not measured.

## 6. The validation literature

This is the part that constrains any accuracy claim.

### 6.1 What good looks like

- **Park et al. (2024), "Generative Agent Simulations of 1,000 People"**
  (arXiv:2411.10109). Agents built from interviews or surveys of 1,052 Americans
  predicted held-out General Social Survey answers at 83% (interview), 82%
  (survey) and 86% (both) of each participant's own two-week test-retest
  consistency, against 74% for demographics-only agents. The benchmark is a
  ceiling, not absolute accuracy, and the study is a research prototype with a
  specific sample.
- **Argyle et al. (2023), "Out of One, Many"** (arXiv:2209.06899). "Silicon
  samples": conditioning an LLM on thousands of real respondents' demographic
  backstories and comparing the simulated response distributions with the human
  ones. The paper argues for "algorithmic fidelity" and reports that the model
  captures more than superficial similarity.

### 6.2 What goes wrong

- **Bisbee et al. (2024), "Synthetic Replacements for Human Survey Data? The
  Perils of Large Language Models", Political Analysis.** Synthetic feeling
  thermometers had far less variance than ANES responses, inflating power
  calculations; 48% of regression coefficients differed significantly from ANES,
  and 32% of those flipped sign. Minor prompt wording changes altered
  distributions, and a model update between April and July 2023 did not
  reproduce earlier results.
- **Gao et al. (2025), PNAS, "Take caution in using LLMs as human surrogates"**
  (read through search; the publisher blocked a direct fetch). Across eight LLMs
  and the 11-20 money request game, response distributions diverged from humans;
  larger and newer models were not more human-like; prompt language and role
  framing shifted distributions; demographic conditioning largely failed. The
  paper recommends documenting the exact model version, query dates, leakage
  tests and prompt robustness.
- **Chen et al. (2026), Nature Human Behaviour, virtual Global Preference
  Survey across 74 countries** (read through search). Individual-level alignment
  was weak: R-squared about 1.3% at the individual level and 4.2% at the country
  level, with newer models no better.
- **Cummins (2026), "The Threat of Analytic Flexibility in Using Large Language
  Models to Simulate Human Data"** (read through search). Across 252
  configurations, human-silicon correlations ranged from r = .23 to .84; the
  best configuration did not generalise across domains, and pre-registration is
  recommended.

### 6.3 Consequence for this product

A single panel run is not evidence of accuracy. The honest product posture is:

1. Pre-register the prediction before the outcome.
2. Record the outcome and its source after the commitment.
3. Report descriptive scores with intervals, baselines, sample size and caveats.
4. Never call a result "validated", and never present a within-trace association
   as a prediction about the world.

That is what `docs/accuracy.md` and `src/synthsim/validation.py` implement.

---

## 7. Comparison

| Capability | OASIS | MiroFish | AgentSociety | Generative Agents | synthsim now |
|---|---|---|---|---|---|
| Licence | Apache-2.0 | AGPL-3.0 | research code | Apache-2.0 | Apache-2.0 |
| Named platform boards | X, Reddit | X + Reddit | societal environment | sandbox town | LinkedIn, X, Instagram, TikTok, YouTube, Reddit, Facebook |
| Recommender | interest + hot score | inherits OASIS | environment-driven | none | transparent engagement rank |
| Individual memory | not documented | yes, via Zep | yes | memory stream | bounded own-turn memory |
| Graph/vector retrieval | no | GraphRAG | environment | no | no |
| Agent chat/interview | interview action | yes | interviews | no | not yet |
| Claim-level citations | no | no | no | no | yes |
| Pre-registered outcomes | no | no | no | no | yes |
| Accuracy metric | NRMSE ~30% on one task | none in README | qualitative alignment | believability | descriptive scorecard, no validation claim |

## 8. What was implemented in this pass

1. **Bounded individual memory** in board mode: the agent's own last five turns,
   their stated stances, and the reactions received, built from the trace. The
   single-timeline prompt is unchanged, still byte for byte.
2. **Probabilistic predictions** in the pre-registered commitment, with
   backward-compatible hashing so stored commitments still verify.
3. **A validation scorecard**: direction accuracy with Wilson intervals,
   multi-class Brier, log loss, ECE and reliability bins, MAE/RMSE, Spearman,
   majority and climatology baselines, skill scores, bootstrap interval for
   Brier, sample floors and per-metric breakdowns.
4. **The per-run and cross-run API**: `GET /runs/{id}/backtest` carries the
   validation view; `GET /backtest/scorecard` pools the caller's non-fixture
   commitments.
5. **Three documents**: this one, `docs/product_overview.md` and
   `docs/accuracy.md`.

## 9. What was deliberately not implemented

| Item | Why not |
|---|---|
| GraphRAG / Zep | External service, unmeasured retrieval effect, licence and cost |
| ReportAgent / agent chat | Unbilled LLM surface and a new synthetic-output claim |
| Interview endpoint | Same, plus a product decision about who pays for it |
| Follow/mute/search graph | Changes the action vocabulary and adds a graph the report would have to explain |
| Interest-embedding recommender | A second, unmeasured cause inside the same claim |
| Million-agent scale | Operational cost without a product need; this repo measures up to 2,000 personas |
| Claiming calibration against real users | No representative outcome data exists here |

---

## 10. Sources and how each was read

**Fetched directly on 2026-10-22:**

- https://github.com/camel-ai/oasis (README)
- https://arxiv.org/abs/2411.11581 (abstract and HTML evaluation section)
- https://github.com/666ghj/MiroFish (README)
- https://arxiv.org/abs/2502.08691 (abstract)
- https://arxiv.org/abs/2304.03442 (abstract)
- https://arxiv.org/abs/2411.10109 (abstract)
- https://arxiv.org/abs/2209.06899 (abstract)
- https://www.cambridge.org/core/journals/political-analysis/article/synthetic-replacements-for-human-survey-data-the-perils-of-large-language-models/B92267DC26195C7F36E63EA04A47D2FE
- https://arxiv.org/abs/1706.04599 (abstract)
- https://www.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
  (the host returned a certificate error; the paper's content was read through
  the search result that quotes the same author-hosted PDF and the Harvard
  mirror, so treat the exact wording as read through search)
- https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml
  (search result; Brier 1950 bibliographic record)
- https://doi.org/10.1609/aaai.v29i1.9602 (Naeini et al. 2015; ECE definition
  read through the search result that quotes the paper)
- https://doi.org/10.1080/01621459.1927.10502953 (Wilson 1927; bibliographic
  record read through search)

**Read through search, not directly fetched:**

- Gao et al. (2025), PNAS, DOI 10.1073/pnas.2501660122. The publisher returned
  HTTP 403.
- Chen et al. (2026), Nature Human Behaviour, DOI 10.1038/s41562-026-02611-4.
- Cummins (2026), DOI 10.1177/25152459261461505.
- Reddit's archived ranking code and help pages, already recorded in
  `docs/research_boards.md`.

**UNVERIFIED:**

- MiroFish's exact use of Zep is not documented in its README beyond the
  requirement for an API key. **UNVERIFIED beyond the README.**
- The OASIS limitations appendix was truncated in the fetched HTML. The quoted
  limitations are the ones visible in the main text. **The full appendix was not
  read.**
- No benchmark, metric or ground-truth comparison for MiroFish was found in the
  README. Absence in the README is not proof that none exists elsewhere.
