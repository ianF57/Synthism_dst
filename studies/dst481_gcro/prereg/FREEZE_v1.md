# Design freeze v1

**Study:** Context-Grounded Generative Agent-Based Modelling: Testing Socio-Economic Representativeness in Gauteng
**Student:** Ian Faasen (600148)
**Freeze date:** 2026-11-16
**Status:** design record for the executed study. **This is not a prospective pre-registration.** It was assembled after the formal run because the original microdata design could not be executed. No validation partition was unblinded. The deviation is recorded in `prereg/DEVIATIONS.md`.

## Fixed design

| Item | Frozen value |
|---|---|
| Benchmark | QoL 7 DDI unweighted marginals, 13,795 interviews |
| Domains | Q9.9 life satisfaction; Q7.11 trust in national government; Q2.2 water-service satisfaction; Q9.1 money available |
| Conditions | C0 demographic-only; C1 local-context |
| Profiles | 300 per seed, independent marginal sampling, identical across conditions |
| Seeds | 1000–1002 (three seeds); ten-seed extension planned |
| Model | `deepseek-v4.1-flash`, OpenCode Console Go endpoint |
| Temperature / top-p / max tokens | 0.7 / 0.95 / 512 |
| Primary metric | JS(P, Q), base 2, smoothing 10<sup>−6</sup> |
| Primary comparison | Δ = JS(C0) − JS(C1), paired by domain and seed |
| Noise floor δ | SD of JS(P, Q_draw) over 1,000 draws of n = 300 from P |
| Bootstrap | 10,000 paired agent bootstraps per seed; seed-level bootstrap of the median |
| Decision rule | SUPPORTED if median Δ > 0, seed interval excludes 0, and Δ > δ; WORSE if median Δ < −δ and interval excludes 0; SIMILAR if \|Δ\| ≤ δ; otherwise INCONCLUSIVE |
| Overall P1 | SUPPORTED only if ≥ 3 of 4 domains are SUPPORTED and none is WORSE |
| Multiplicity | Domain-level decisions are reported; Holm adjustment is not applied because the design is descriptive and the domains are not exchangeable |
| Exclusions | Parse failures are retained in the denominator; sensitivity analysis recodes them as the modal category |
| Set A | 200 claims, 100 supported / 100 contradicted, balanced across domains |
| Set B | 200 real C0 reasons, blind export, human labels pending |

## Checksums

The SHA-256 values are recorded in `prereg/freeze_v1.json`. They cover the DDI file, the curated passages, the prompt builder and the run harness.

## What would count against the design proposition

- A domain is WORSE if local context increases JS by more than the oracle floor with a seed interval that excludes zero.
- P1 fails if fewer than three domains are SUPPORTED or if any domain is WORSE.
- P2 fails if fewer than three domains move closer to ER = 1.0.
- P3 and P4 are not evaluable without the microdata; they are not counted as support.
- P5 fails if the verifier does not beat the best trivial baseline on F1 with a lower false-positive rate than flag-all.

## Stopping rule

The formal run was fixed at 7,200 calls (300 × 3 × 4 × 2). The ten-seed extension was planned but not completed within the API budget. No calls were added or removed after inspecting the results. The direct-LLM baseline (100 calls per domain) and the 50-agent × 3-seed ablations (household-only, passages-only, neutral text) were run separately and are descriptive/exploratory.


## Repository snapshot

The design record is committed at `afe24724d30d464e1728ce328cd589195adbd3c1` (tag `freeze-v1`) in the local repository `~/dst481`.
