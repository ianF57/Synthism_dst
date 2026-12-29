# POC results

**Date:** 2026-10-13
**Verdict:** the backend runs end-to-end unattended, reports are schema-valid and
fully traceable, and token accounting works per agent-turn. **Same-seed output
similarity fails its threshold**, for a diagnosed and reproducible reason. No
discrimination testing was performed.

> This system is **not accurate and not predictive**. Nothing below should be
> read as evidence that it works. Criterion 3 fails; criterion 5 is untested.

---

## 1. POC configuration (as run)

| Setting | Value |
|---|---|
| Engine | `reference` (see §7 — **not** OASIS) |
| Engine commit | `c84c0309f510` (this repository at the Phase 1 commit) |
| Provider | `ollama` |
| Endpoint | `https://ollama.com` (Ollama Cloud) |
| Model | `deepseek-v4.1-flash` |
| Model digest | `97308b916fc3` |
| `OLLAMA_THINK` | `false` (§6.1) |
| Personas | 50 |
| Rounds | 5 |
| Agent-turns per run | 250 |
| Seed | `20261013`, identical across all three runs |
| Seed item | one text brief — `data/fixtures/seed_poc.json` |
| Search | `off` |
| Price table | **unset** (so all costs are `null`; see §4) |
| Database | SQLite (`poc/poc.db`) — **PostgreSQL was not used, see §7** |
| Config hash | `7a9bcdba1ff6083e` — identical for all three runs |

Reproduce with `make poc`, or:

```bash
python scripts/run_poc.py --runs 3 --personas 50 --rounds 5 --seed 20261013
```

## 2. Run records

| Run | Status | Wall time | LLM calls | Prompt tok | Completion tok | Total tok | Cost |
|---|---|---|---|---|---|---|---|
| `run_579d3f6acd7a4e2d9f79` | succeeded | 297.5 s | 250 | 190,516 | 17,132 | 207,648 | `null` |
| `run_bf969b991e124e73a92d` | succeeded | 465.0 s | 250 | 187,985 | 16,748 | 204,733 | `null` |
| `run_e9022dc4d37b4ec083ac` | succeeded | 281.4 s | 250 | 190,266 | 16,996 | 207,262 | `null` |
| **Total** | **3/3 succeeded** | **1,043.9 s** | **750** | **568,767** | **50,876** | **619,643** | — |

All three runs completed unattended, with no operator intervention. One transient
failure occurred mid-run-2 (`read operation timed out` after 180 s) and was
recovered automatically by the provider's retry policy; the run still finished
with exactly 250 accounted calls. Wall time varies run to run because the
endpoint's latency varies (mean per-call latency 1.12–1.18 s).

Artefacts per run are saved under `results/poc/runs/<run_id>/`: `run.json`, `trace.json`,
`report.json`, `report.md`, `cost.json`. The aggregate is `results/poc/summary.json`.

## 3. Token accounting (criterion 4 — PASS)

Per agent-turn, from `GET /runs/{id}/cost`:

| Run | Agent-turns | LLM calls | Tokens / agent-turn | Mean latency / call |
|---|---|---|---|---|
| `run_579d3f6a…` | 250 | 250 | **830.59** | 1,184.0 ms |
| `run_bf969b99…` | 250 | 250 | **818.93** | 1,131.8 ms |
| `run_e9022dc4…` | 250 | 250 | **829.05** | 1,119.6 ms |

Every row in `token_ledger` is keyed to `(run_id, round_index, turn_index,
agent_id)`, so any figure above can be traced to the specific agent-turn that
incurred it. `estimated` is `false` on every row: the endpoint reports usage, so
nothing was guessed.

Prompt tokens dominate (≈92% of the total) — the per-turn prompt carries the
persona profile, the seed material, and up to 12 prior feed turns.

## 4. Cost (criterion 4, cost half)

**Cost is `null` on every run, and this is correct behaviour.** `PRICE_TABLE` is
unset, so the service reports `cost_basis: "price table unset — cost not
computed"` rather than `0.0`. Token counts are exact; the money figure is
genuinely unknown, and the API says so instead of guessing.

## 5. Same-seed similarity (criterion 3 — **FAIL**)

### Method

Three runs with an identical seed produce 250 structurally-aligned slots each
(slot = `(round, turn)`). For every pair of runs, over the 250 shared slots:

| Metric | Definition |
|---|---|
| **agent identity** | fraction of slots where the same `agent_id` speaks |
| **action identity** | fraction where the `action` label matches |
| **structural identity** | both of the above |
| **exact content identity** | fraction with byte-identical generated text |
| **mean token Jaccard** | mean Jaccard over stopword-stripped token sets |
| **mean edit similarity** | mean `1 − levenshtein/max_len` over normalised text |

All six are lexical and deterministic: they can be recomputed from the saved
traces alone with `python scripts/compare_runs.py`, with no model, no network and
no embeddings.

### Thresholds (pre-registered before measuring)

- structural identity **must equal 1.000** — the engine contains no RNG.
- mean token Jaccard **≥ 0.85** — the model should reproduce its own output
  under a fixed sampling seed.

The ≥ 0.85 figure was chosen as the level at which two runs would be
interchangeable for research purposes. It is a judgement call, recorded here
before the measurement so it cannot be renegotiated after the fact.

### Result

| Pair | Slots | Agent identity | Action identity | Structural | Token Jaccard | Edit sim |
|---|---|---|---|---|---|---|
| 1–2 | 250 | **1.0000** | 0.9840 | 0.9840 | 0.1726 | 0.318 |
| 1–3 | 250 | **1.0000** | 0.9920 | 0.9920 | 0.1769 | 0.320 |
| 2–3 | 250 | **1.0000** | 0.9760 | 0.9760 | 0.1822 | 0.321 |
| **Mean** | 250 | **1.0000** | 0.9840 | 0.9840 | **0.1772** | 0.3195 |

| Criterion | Threshold | Measured | Result |
|---|---|---|---|
| Structural identity | 1.000 | 0.9840 | **FAIL** (marginal) |
| Token Jaccard | ≥ 0.85 | 0.1772 | **FAIL** (large margin) |
| Exact content identity | — | 0.0000 | reported, not thresholded |

### Diagnosis

The failure decomposes cleanly, and the cause is **not** in this codebase:

1. **The engine is fully deterministic.** `agent identity = 1.0000` on every
   pair: with the same seed, exactly the same persona speaks at exactly the same
   slot in every run. Persona derivation, speaking order and reply targeting are
   all HMAC-derived from the seed and contain no RNG. This part works exactly as
   designed.
2. **The action label is near-deterministic** (0.976–0.992). The action is parsed
   from the model's reply, so it inherits a little of the model's variance —
   roughly 4 turns in 250 flip between `post` and `reply`.
3. **The generated text is effectively unrelated across runs** (Jaccard 0.177,
   exact-match 0.0000). Each run writes genuinely different sentences.

The text divergence is a property of the **hosted endpoint**, not of our
sampling parameters. Isolated probe — identical prompt, identical `seed=12345`,
`think=false`, three sequential calls:

| Call | Content |
|---|---|
| 1 | "A $12 coffee subscription sounds like a fair deal if it delivers fresh, good-quality beans without locking me into a long commitment." |
| 2 | "A $12 coffee subscription is a reasonable monthly splurge if it delivers fresh, high-quality beans that beat what I'd grab at the grocery store." |
| 3 | "A $12 coffee subscription is a reasonable splurge if it replaces two café drinks a month, but it's wasteful if the beans pile up unused." |

Three different answers from one fixed prompt and one fixed seed. Repeating with
`temperature=0` also produced two different answers. **The endpoint does not
honour the sampling seed.** This is consistent with server-side batching,
mixture-of-experts routing, or heterogeneous inference hardware — none of which
a client-side seed can control. The per-turn seed passed through
`options.seed` is therefore recorded in the trace but is not, on this endpoint,
load-bearing.

### What this does and does not mean

- **Does not** indicate a bug in the engine, the ledger, the persona factory or
  the report builder — all of those behaved deterministically.
- **Does** mean the "same seed ⇒ same output" guarantee holds **structurally**
  but not **textually** on Ollama Cloud.
- **Implication for research use:** two runs sharing a seed share a population
  and a conversational topology, but not wording. Any downstream metric that
  depends on surface text will vary between runs; metrics that depend on
  structure/volume/action-mix will not.

### Remediation (not yet applied)

1. Serve the model locally and pin the build — a fixed llama.cpp build with
   `seed` set *is* reproducible, which is what the design assumed.
2. Or accept textual variance and lower the threshold to what the metric can
   actually support, stating it as measured variance rather than determinism.
3. Or run N seeds and report distributions instead of treating one run as a
   point estimate — the more honest approach for a stochastic system.

## 6. Pass / fail against the required criteria

| # | Criterion | Result | Evidence |
|---|---|---|---|
| 1 | Runs end to end unattended | **PASS** | 3/3 runs succeeded, 750 calls, no intervention (§2) |
| 2 | Report validates against its JSON schema | **PASS** | 3/3 reports, 0 schema errors, 153 citations, 0 dangling (§6.2) |
| 3 | Same-seed runs produce similar outputs | **FAIL** | structural 0.984 (need 1.000); Jaccard 0.177 (need ≥0.85) (§5) |
| 4 | Tokens per agent-turn logged and reported | **PASS** | 250/250 turns accounted per run; 818.9–830.6 tok/turn (§3) |
| 5 | Discrimination | **NOT TESTED** | No real outcome data is loaded. See §6.3. |

### 6.1 A defect found and fixed during the POC

The first POC attempt produced **empty content on 2 of 3 turns**. Cause:
`deepseek-v4.1-flash` is a *reasoning* model — it emits its scratchpad into
`message.thinking` and, when the token budget is exhausted mid-thought, returns
an **empty** `message.content` with `done_reason: "length"`. Raw evidence:

```
msg_keys : ["content", "role", "thinking"]
content  : ""
thinking : "We need answer exactly two lines. Need act as synthetic
            product-research panelist. Format ACTION: ..."    (256 tokens)
done_reason: "length"     eval_count: 256
```

Sending `"think": false` produces a clean two-line reply with `done_reason:
"stop"`. This is now the `OLLAMA_THINK` setting (default `false`), and the
provider logs a warning and flags `empty_content_with_thinking` if it ever
recurs. Without this fix the POC would have reported a ~67% parse failure rate
and blamed the model's instruction-following rather than the request shape.

### 6.2 Report validation and traceability

For each of the three reports:

| Run | Claims | Citations | Schema errors | Dangling citations | `synthetic_not_validated` |
|---|---|---|---|---|---|
| `run_579d3f6a…` | 9 | 50 | 0 | 0 | `true` |
| `run_bf969b99…` | 9 | 54 | 0 | 0 | `true` |
| `run_e9022dc4…` | 9 | 49 | 0 | 0 | `true` |

Validated with `jsonschema` against `docs/report.schema.json`, which is generated
from the `Report` Pydantic model so the document and the validator cannot drift.
"0 dangling" means every one of the 153 citations resolved to a real
`(round, turn, agent_id)` in the trace via `ReportBuilder.verify_traceability`.

### 6.3 Discrimination — NOT TESTED

**No real outcome data is loaded.** The `BacktestHarness` was exercised only
against `data/fixtures/backtest_fixture.json`, which is **hand-written fixture data**:
three predictions and three outcomes invented to drive the code path, labelled
`is_fixture: true` in the file and in the API response, with a caveat attached to
the result.

| Field | Value |
|---|---|
| Commitment | `b5c560a8854519cce92e304e80327083eed015b18af6d2e7ba612f03b2cf8b52` |
| Predictions committed | 3 |
| Outcomes recorded | 3 |
| Matched | 3 |
| Correct direction | 2 |
| Accuracy | 0.667 |
| `is_fixture` | `true` |

**That 0.667 is a test of the machinery, not evidence about the world.** The
outcomes were written by hand; nothing was observed. No accuracy figure from this
repository should be reported as evidence that the system predicts anything.

What *is* verified: the commitment re-derives correctly (`commitment_verified:
true`), editing a stored prediction flips `tampered` to `true`, outcomes cannot
be recorded without a prior commitment, and an outcome timestamped before the
commitment is rejected.

## 7. Deviations from the specified POC configuration

Two deviations. Both are stated here rather than glossed.

### 7.1 Engine: `reference`, not OASIS

**The POC trace was produced by the reference engine, not by OASIS.**
`ENGINE=reference` for all three runs, and every trace records
`engine.name = "reference"`. No result here should be read as an OASIS result.

OASIS was adopted in Phase 0 and the adapter is written, but OASIS requires
Python `>=3.10,<3.12` (this host ships 3.13) and its dependency closure is heavy.
Install probes were run, with these outcomes:

| Attempt | Approach | Outcome |
|---|---|---|
| 1–3 | Plain `uv pip install camel-oasis` into Python 3.11 (one attempt into `/tmp`, which is a **3.5 GB tmpfs** here — my error, not OASIS's) | All failed. Resolution is fast (~4 min, 149 packages); the download is not. `camel-oasis` pulls torch + triton + the full **NVIDIA CUDA** stack (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cufft`, `nvidia-cuda-nvrtc`). Attempt 3 timed out at 983 s with only 141 MB fetched (≈9 MB/min) |
| **4** | **CPU-only torch first, then `mcp<2`** | **SUCCESS — installed, imported, and executed** |

### 7.1.1 The working install (attempt 4)

Two fixes, both verified:

1. **CPU-only torch.** The CUDA stack is unnecessary: this service calls the LLM
   over HTTP and never runs inference locally. The CUDA wheels arrive because
   `camel-oasis` hard-pins `sentence-transformers==3.0.0` (for local embeddings
   that drive its recommender feed), which requires `torch`, and PyPI's default
   Linux `torch` wheel bundles CUDA. Installing torch from PyTorch's CPU index
   **first** means `camel-oasis` then resolves against an already-satisfied
   dependency and never fetches it. Install size dropped from *never completed* to
   **1.4 GB**.
2. **`mcp<2`.** With `mcp 2.3.0`, `import oasis` dies with
   `ImportError: cannot import name 'FastMCP' from 'mcp.server'` — `camel-ai==0.2.78`
   uses the MCP v1 API. The MCP SDK's own error names the fix:
   *"pin 'mcp<2' to keep running v1 code"*. With `mcp==1.30.0` the import succeeds.

Reproduce with `bash scripts/probe_oasis_cpu.sh`.

### 7.1.2 What was actually executed

Not just an import — a real OASIS environment was driven end to end on CPython
3.11 with `camel-oasis==0.2.5`:

```
graph ok, agents: 2
reset OK
Agent 0: {'success': True, 'post_id': 1}
Agent 1: {'success': True, 'post_id': 2}
step OK
POSTS WRITTEN: [(0, 'post from ...'), (1, 'post from ...')]
close OK
```

`AgentGraph` → `SocialAgent`/`UserInfo` → `OasisEnv.reset()` → `env.step()` with
`ManualAction(CREATE_POST, ...)` → posts persisted to OASIS's SQLite store →
`env.close()`. CAMEL resolved models against `https://ollama.com/v1` (the cloud
endpoint is OpenAI-compatible), so OASIS can be driven by the same provider the
rest of the service uses.

Three upstream facts were found the hard way and are now encoded in
`src/synthsim/engine/oasis_adapter.py`:

| Discovery | Detail |
|---|---|
| `OasisEnv` is not exported from `oasis` | It lives at `oasis.environment.env.OasisEnv`. The first version of our adapter imported it from the package root and was simply wrong |
| **Upstream bug** in `UserInfo.to_twitter_system_message` | Raises `UnboundLocalError: cannot access local variable 'description'` when `profile` has `other_info` but no `user_profile`. Workaround: always set `profile["other_info"]["user_profile"]` |
| `env.agents` does not exist | Enumerate with `agent_graph.get_agents()`, which returns `[(int_id, ChatAgent), ...]`. The int is the DB `user_id`; `SocialAgent.agent_id` is a generated UUID string |

### 7.1.3 What is still NOT done

Installing and driving OASIS is not the same as integrating it. Two things remain,
and neither is a formality:

1. **Full run mapping is unexercised.** Mapping a 50-persona spec through OASIS to
   our `Trace` has not been run at POC scale. The adapter's `_read_round` reads
   OASIS's `post` table back out; that mapping is verified for two agents and one
   step, not for 250 turns across five rounds.
2. **Token accounting bypasses our ledger — this is a real architectural gap.**
   OASIS issues its own LLM calls through CAMEL. Our `AccountingLLMProvider` wraps
   *our* provider, which OASIS never touches. So on `ENGINE=oasis`, every token
   figure would be **unmeasured**. Per-call accounting for this engine needs a hook
   inside CAMEL, not in our wrapper. This is the single most important consequence
   of the CPU-only work and it is why the POC still ran on the reference engine.

**Net outcome:** OASIS is now installable, importable and executable on this host,
and `GET /health` reports `engines[oasis].available` truthfully in both states.
The three POC runs below still ran on `ENGINE=reference`; no result here is
presented as an OASIS result.

### 7.1.4 Consequence for risk R4

R4 in `docs/engine_selection.md` (dependency weight) is **confirmed and now
mitigated**. The GPU-oriented closure is real, but it is avoidable: the CPU-only
path removes several gigabytes, and the cost of getting OASIS running was two
pins (`torch` from the CPU index, `mcp<2`), not a rewrite.


### 7.2 Database: SQLite, not PostgreSQL

The spec calls for PostgreSQL via docker-compose, with SQLite only for unit
tests. **Docker is not installed on this host and cannot be installed without
root**, so the POC ran on SQLite and PostgreSQL was never exercised.

`docker-compose.yml` and the `postgresql+psycopg://` DSN are delivered and the
code paths are backend-neutral (portable column types only; a `_aware()` helper
normalises naive-vs-aware datetimes, which is the one real difference found), but
**a PostgreSQL run is UNVERIFIED.**

## 8. Additional defects found during the build

Recorded because they are real and were fixed, not because they are interesting.

1. **A shell wrapper clobbered a binary, creating a self-exec loop.** `~/.local/bin/git`
   was a symlink to `~/.local/opt/git`; writing a wrapper script to the symlink
   path followed it and overwrote the 4 MB git binary with a script that
   `exec`'d itself. Result: `git` spun at 100% CPU indefinitely. The same
   mistake was made with `make`, which spun unnoticed for ~80 minutes and helped
   starve the CPU during the first OASIS probe. Fixed by removing the symlink
   before writing the wrapper. Noted in `CLAUDE.md` so it is not repeated.
2. **The FastAPI session dependency never committed.** `get_session` yielded a
   session but never committed, so every endpoint write was discarded when the
   session closed. The API appeared to accept runs and then reported them as
   unknown. Fixed; this is why the API-level tests exist.
3. **`RunService` captured settings at import time**, freezing whatever
   environment existed at module import rather than at call time. Fixed with a
   lazy property.
4. **The engine commit hash was lost between the run record and the trace**,
   because the adapter was constructed from settings while the resolved commit
   lived on the run row. Fixed by passing the resolved commit into
   `build_engine`.

## 9. UNVERIFIED items

1. **OASIS at full POC scale.** OASIS now installs, imports and executes a real
   environment step (§7.1), and the adapter's API surface is verified against the
   installed package. What is **not** verified is a full 50-persona × 5-round run,
   and per-call token accounting for this engine (§7.1.3).
2. **PostgreSQL.** Never run (§7.2). The compose file is a deliverable, not a
   tested artefact.
3. **Docker image.** `Dockerfile` and `docker-compose.yml` were never built.
4. **Discrimination.** Untested by construction (§6.3).
5. **Cross-model behaviour.** Only `deepseek-v4.1-flash` was tested. Whether the
   structural-determinism result holds for other models is unknown.
6. **The local-model path.** The reference engine and Ollama provider were
   originally designed and tested against a local daemon; the local path was
   measured at ~0.2 tok/s on this VM (3.5-core CPU-only, no GPU), which makes a
   750-call local POC impractical here. The cloud endpoint was used instead.
   Local behaviour under a *fixed build* — the remediation in §5 — is untested.
7. **Claim quality.** Report claims are mechanically derived from the trace and
   mechanically cited. Whether they are *useful* to a researcher was not
   evaluated by anyone; no human reviewed the output.
8. **Similarity threshold calibration.** The 0.85 Jaccard threshold was a
   judgement call made before measurement, not an empirically calibrated figure.
   It is stated as such in §5.

### 9.1 Engine install, as observed on this host

| Interpreter | `ENGINE=reference` | `ENGINE=oasis` |
|---|---|---|
| Project venv, Python 3.13 | available | **not importable** — `ModuleNotFoundError: No module named 'oasis'` |
| OASIS venv, Python 3.11 (`~/.cache/oasis-cpu/.venv`) | available | **importable** — `GET /health` reports `available: true` |

Reproduce the 3.11 environment with `bash scripts/probe_oasis_cpu.sh`; the
service venv is unaffected either way. The POC runs in §1–§6 used the 3.13 venv
and therefore `ENGINE=reference`.

## 10. The three things to fix first

1. **Same-seed reproducibility (§5).** Either serve the model locally on a pinned
   build and verify that `seed` is honoured, or stop advertising seed-level
   reproducibility and report distributions over multiple seeds. Right now the
   system claims a determinism guarantee it does not deliver at the text level.
2. **Wire OASIS's token accounting, then run one full OASIS trace (§7.1.3).** The
   engine now installs and executes, but its LLM calls go through CAMEL and bypass
   our `TokenLedger`, so `ENGINE=oasis` would currently report **unmeasured** token
   counts — for a spec whose whole point is per-call accounting. Either add a
   CAMEL-level hook, or make `ENGINE=oasis` refuse until one exists.
3. **PostgreSQL and docker-compose (§7.2).** The deployment path is entirely
   untested. Run the compose stack once, against a real database, and confirm the
   schema, the datetime handling and the worker claim-under-concurrency all
   behave as they do on SQLite.
