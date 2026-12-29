# Deviations from the original design

**Date:** 2026-11-16

The study was designed originally around the GCRO QoL 7 microdata, Concordia, GraphRAG and Llama 3.1 8B Instruct. The as-built study differs in the following documented ways. Each deviation is stated in the dissertation, and no result is presented as if the original design had been executed.

| # | Original design | As built | Reason | Where reported |
|---|---|---|---|---|
| 1 | 70/30 individual-level split of 13,795 records | Public DDI marginal frequencies only | DataFirst microdata require a registered account; no credentials were supplied | Ch 1.8, Ch 3.4, Ch 6.5 |
| 2 | Weighted validation distribution | Unweighted DDI marginal | The DDI export does not publish weighted category counts | Ch 3.4, Ch 5.8 |
| 3 | Concordia simulation layer | Bounded JSON task harness | The host cannot run the proposed 8B model at volume; the bounded task isolates the treatment | Ch 3.3, Ch 6.5 |
| 4 | GraphRAG knowledge graph | Curated provenance-filtered retrieval | The graph adds cost and failure modes without changing the C0/C1 comparison | Ch 3.3, Ch 6.5 |
| 5 | Llama 3.1 8B Instruct, local | `deepseek-v4.1-flash`, OpenCode Console Go | No GPU and 6.8 GiB RAM; the endpoint was the configured provider | Ch 3.3, Ch 5.8, Ch 6.5 |
| 6 | 10 seeds | 3 seeds (1000–1002) | The ten-seed extension was attempted but not completed within the API throughput window; the design is reported as a plan | Ch 3.4, Ch 6.5 |
| 7 | 12,000 responses per condition | 3,600 responses per condition (300 × 3 × 4) | Executed three-seed design | Ch 3.4 |
| 8 | Full subgroup equity test | Not evaluable; exploratory within-simulation table | No municipality- or income-specific five-category benchmark | Ch 4.7, Ch 6.5 |
| 9 | Survey regression association test | Not evaluable; exploratory employment cross-tab | No joint covariate–response distribution | Ch 4.6, Ch 6.5 |
| 10 | Set B human labels | Blind export, labels pending | No raters were available | Ch 4.8, Ch 6.5 |
| 11 | Pre-registration before unblinding | Design record written after the run | No validation partition existed to unblind; the limitation is stated | `prereg/FREEZE_v1.md` |
| 12 | Prompt paraphrase and temperature sensitivity | Not run | Tier 2 scope boundary | Ch 6.5, Ch 6.7 |
| 13 | glm-5.3-flash initial run | The initial three-seed run used glm-5.3-flash and was discarded when the model was changed | The review requested deepseek-v4.1-flash; the glm trace is archived and is not used for any reported result | Ch 3.3, Ch 6.5 |
| 14 | No component ablations | Added exploratory household-only, passages-only and neutral-text ablations (50 agents × 3 seeds) | Review request; the ablations are exploratory and are not a full decomposition | Ch 4.9, Appendix H |

## Effect on the claims

Deviations 1 and 2 limit the study to marginal distributional alignment. It cannot claim weighted representativeness, individual-level validation, subgroup equity or association fidelity. Deviations 3–5 make the result a result for the as-built bounded harness and the recorded model, not for Concordia or Llama. Deviation 6 limits the precision of the seed-level interval. Deviation 10 leaves the verifier's real-output performance unknown. The dissertation reports these limits in the Abstract, Chapter 3, Chapter 5 and Chapter 6.
