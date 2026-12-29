# Phase 0 — Simulation Engine Selection

**Date:** 2026-10-13
**Status:** Gate document. Phase 1 does not begin until this is committed.
**Author:** automated build agent

---

## 1. Scope and method

The synthetic multi-agent simulation service needs an execution engine. This document
evaluates four candidates and selects one.

**Every factual claim below was verified by fetching the artefact itself** (raw LICENSE,
README, `pyproject.toml`, source files, the GitHub REST API, PyPI JSON, arXiv) on
2026-10-13. Claims that could not be fetched are marked **UNVERIFIED** and are listed in
§8. Nothing here is stated from memory.

Two independent verification passes were run, each fetching the primary sources directly.
Repo metadata was read from unauthenticated `api.github.com`; licence text was read from
`raw.githubusercontent.com` rather than trusted from the API's `license.spdx_id` field,
because the SPDX field does not surface extra terms.

## 2. Hard filter

> The engine must be **Apache-2.0, MIT, or BSD**. AGPL/GPL projects are read-only
> references. If nothing passes, stop and report.

Applied strictly, at the level of the licence file rather than the project's self-description:

| Candidate | Declared SPDX | Licence file inspected | Extra terms | Filter result |
|---|---|---|---|---|
| OASIS | Apache-2.0 | Yes — stock Apache 2.0, 201 lines | None. No NOTICE file exists. | **PASS** |
| AgentSociety | Apache-2.0 | Yes — stock Apache 2.0, copyright customised only | **Yes** — README carves out `packages/agentsociety/commercial` as proprietary | **PASS (with caveat)** |
| Stanford Generative Agents | Apache-2.0 | Yes — stock Apache 2.0, copyright customised only | None. No NOTICE file exists. | **PASS** |
| MiroFish | AGPL-3.0 | Yes — stock GNU AGPL v3, 661 lines | None | **FAIL — read-only reference** |

**Nothing failed outright — three candidates pass the licence filter.** MiroFish is
excluded from adoption by §13 network copyleft: serving a modified MiroFish to users over
a network obliges source disclosure. It is retained as a read-only reference for its
product framing (Zep knowledge-graph seeding → persona generation → report).

## 3. Comparison table

All figures read from the GitHub REST API on 2026-10-13 unless noted.

| Criterion | **OASIS** (camel-ai/oasis) | MiroFish (666ghj/MiroFish) | Stanford Generative Agents | AgentSociety (tsinghua-fib-lab) |
|---|---|---|---|---|
| **SPDX** | Apache-2.0 | AGPL-3.0 | Apache-2.0 | Apache-2.0 + proprietary subfolder |
| **Last commit (main)** | 2026-10-12 (`bc805a1`, WeChat-QR chore) | 2026-10-01 (`7657031`, star-history chore) | 2023-08-11 (`Merge PR #24`) | 2026-09-24 (`Merge release/2.9.3`) |
| **Last substantive code merge** | ~2026-09-30 | ~2026-07-23 (**stalled ~3 months**) | 2023 (~3 years dormant) | Rolling, days apart |
| **Release cadence** | 6 releases; latest **v0.2.5, 2025-12-04** (~10 mo stale) | 3 releases; latest **v0.1.2, 2026-03-07** (~7 mo stale) | **0 releases, 0 tags** | ~weekly; `agentsociety2-v2.9.3` 2026-09-24 |
| **Open / closed issues** | 42 / 55 | 63 / 362 | **115 / 29** | 24 / 43 |
| **Open / closed PRs** | 16 / 120 | 79 / 276 | 31 / 30 | 15 / 127 |
| **Maintainer responsiveness** | Mixed: 13 min – 21 days to close PRs; issue #212 open 6 months | Low: merge stall; recent issues 0 comments | **None** — 146 open items, no commit since 2023-08 | Active: 127 closed PRs, releases days apart |
| **Stated scale** | "up to **one million agents**" (README) | "thousands of intelligent agents" | **25 agents** (map-edit to grow) | ">**10k agents**, 5M interactions" (arXiv 2502.08691) |
| **Published evaluation** | arXiv **2411.11581**; in-repo eval scripts (group-polarisation LLM-judge, human-alignment harness). No numeric scoreboard on abstract page. | **None found** — no paper, no benchmark | arXiv **2304.03442** (UIST '23), 25-agent town | arXiv **2502.08691**, **2607.11895**; in-repo `agentsociety-benchmark` (3 named benchmarks) |
| **Tests present** | Yes — `test/` (agents, infra/database, infra/recsys) | Yes — 18 files under `backend/tests/` | **No** — `test.py` is a stray 76-line duplicate, 0 test functions | Yes — `packages/agentsociety2/tests/`, ~50 files |
| **CI** | `python-app.yml`; pytest on py3.10.11; **last run 2026-10-12 success** | **No test workflow** — only docker-image + star-history | **None** (`.github` 404) | `ci.yml` lint+test+build on **py3.11/3.12/3.13**; **last 5 runs all success** |
| **LLM flexibility** | CAMEL `ModelFactory`: OPENAI, **VLLM**, **DEEPSEEK**; `OPENAI_API_BASE_URL` documented for proxies; Ollama reachable via CAMEL's `OLLAMA` enum | Any OpenAI-SDK-format via `LLM_BASE_URL`; Ollama **not documented** | **Hard-wired OpenAI** (`openai==0.27.0` legacy SDK, `gpt-3.5-turbo`/`gpt-4` string literals); no base-URL | **litellm** router with arbitrary `api_base`; `AGENTSOCIETY_LLM_API_BASE` env var |
| **Per-call token accounting** | **None found** (repo-wide grep: 0 hits). README has a one-off manual table. | **None found** (only `max_tokens` request params) | **None found** | **Yes** — per-`LLMClient` prompt/completion + cache-hit stats |
| **Install** | `pip install camel-oasis`; **Python >=3.10,<3.12**; Poetry; hard pins (`camel-ai==0.2.90`, `neo4j`, `igraph`) | Source (`npm` + `uv`) or Docker; Python >=3.11,<3.13; **requires Zep Cloud API key** | `pip install -r requirements.txt`; Python 3.9.12; stale 2021–23 pins; `openai==0.27.0`, `Django==2.2`, `gensim==3.8.0` | `pip install agentsociety2`; Python >=3.11,<3.14; committed `uv.lock` + Dockerfile + Makefile |
| **Dependency health** | Hard-pinned; open PR #234 "pin openai>=1.100.0 so poetry install works", PR #229 "remove poetry, introduce uv" | `uv.lock` committed, but pins OASIS `0.2.5`/`camel-ai 0.2.78` (behind OASIS main); external Zep Cloud dependency | Poor — pins predate py3.11 wheels; no lockfile, no Docker | Good — `uv.lock`, Docker, CI, PyPI |
| **Adaptable beyond social-media timelines?** | **No** — hard-wired: `DefaultPlatformType` = TWITTER/REDDIT; SQL schema tables are `post`/`follow`/`like`/`comment`; `ActionType` enum is social verbs. Extension story = add another feed platform (issue #212, open 6 mo). | **No** — inherits OASIS; dispatches to `run_twitter_simulation.py`/`run_reddit_simulation.py` | **No** — Django "environment server" + `the_ville` 2D tile map, collision blocks, sprites | **Yes** — "urban environments and research workflows"; modular environment, hot-pluggable tools, MCP, covers micro-lab / meso-social-media / macro-urban |

### Evidence links

- OASIS — [repo](https://github.com/camel-ai/oasis) · [LICENSE](https://raw.githubusercontent.com/camel-ai/oasis/main/LICENSE) · [README](https://raw.githubusercontent.com/camel-ai/oasis/main/README.md) · [pyproject.toml](https://raw.githubusercontent.com/camel-ai/oasis/main/pyproject.toml) · [CI workflow](https://raw.githubusercontent.com/camel-ai/oasis/main/.github/workflows/python-app.yml) · [env.py](https://raw.githubusercontent.com/camel-ai/oasis/main/oasis/environment/env.py) · [typing.py (ActionType)](https://raw.githubusercontent.com/camel-ai/oasis/main/oasis/social_platform/typing.py) · [arXiv 2411.11581](https://arxiv.org/abs/2411.11581) · [PyPI](https://pypi.org/pypi/camel-oasis/json)
- MiroFish — [repo](https://github.com/666ghj/MiroFish) · [LICENSE](https://raw.githubusercontent.com/666ghj/MiroFish/main/LICENSE) · [config.py](https://raw.githubusercontent.com/666ghj/MiroFish/main/backend/app/config.py) · [.env.example](https://raw.githubusercontent.com/666ghj/MiroFish/main/.env.example)
- Stanford Generative Agents — [repo](https://github.com/joonspk-research/generative_agents) · [LICENSE](https://raw.githubusercontent.com/joonspk-research/generative_agents/main/LICENSE) · [README](https://raw.githubusercontent.com/joonspk-research/generative_agents/main/README.md) · [requirements.txt](https://raw.githubusercontent.com/joonspk-research/generative_agents/main/requirements.txt) · [gpt_structure.py](https://raw.githubusercontent.com/joonspk-research/generative_agents/main/reverie/backend_server/persona/prompt_template/gpt_structure.py) · [arXiv 2304.03442](https://arxiv.org/abs/2304.03442)
- AgentSociety — [repo](https://github.com/tsinghua-fib-lab/AgentSociety) · [LICENSE](https://raw.githubusercontent.com/tsinghua-fib-lab/AgentSociety/main/LICENSE) · [README](https://raw.githubusercontent.com/tsinghua-fib-lab/AgentSociety/main/README.md) · [commercial/README.md](https://raw.githubusercontent.com/tsinghua-fib-lab/AgentSociety/main/packages/agentsociety/agentsociety/commercial/README.md) · [.env.example](https://raw.githubusercontent.com/tsinghua-fib-lab/AgentSociety/main/.env.example) · [llm_dispatcher.py](https://raw.githubusercontent.com/tsinghua-fib-lab/AgentSociety/main/packages/agentsociety2/agentsociety2/config/llm_dispatcher.py) · [ci.yml](https://raw.githubusercontent.com/tsinghua-fib-lab/AgentSociety/main/.github/workflows/ci.yml) · [arXiv 2502.08691](https://arxiv.org/abs/2502.08691) · [arXiv 2607.11895](https://arxiv.org/abs/2607.11895)

## 4. Licence filter results in detail

### 4.1 OASIS — Apache-2.0, no extra terms → PASS

The `LICENSE` file is the verbatim stock Apache License 2.0 (201 lines) with only the
appendix copyright line customised (`Copyright 2023 @ CAMEL-AI.org`). No non-commercial
clause, no field-of-use restriction, no Commons Clause, no "no competing service" term, no
dual-licensing language. **No `NOTICE` file exists in the repository**, so Apache-2.0 §4(d)
is not triggered; the obligations are the ordinary ones — retain the licence, mark modified
files. The `licenses/` directory contains only CAMEL's own header-boilerplate tooling
(`license_template.txt`, `update_license.py`), not additional terms.

### 4.2 AgentSociety — Apache-2.0 with a proprietary subfolder → PASS with caveat

Root `LICENSE` is stock Apache 2.0. However the README states verbatim:

> "AgentSociety is licensed under the Apache License Version 2.0 **except for the
> `packages/agentsociety/commercial` folder.**"

That folder's own README (Chinese) says the commercial features "采用商业许可证，仅供授权用户使用"
— commercial licence, authorised users only. The carve-out is **scoped to operational
plumbing** (`commercial/{auth, billing, executor/kubernetes}` — Casdoor auth, billing, a
Kubernetes executor) and does **not** cover the simulator core. So the code a consumer needs
is Apache-2.0, but a naive `pip install` of the umbrella package may pull a tree containing a
proprietary directory. This is a real, if bounded, provenance complication for a commercial
POC and is weighed in §6.

### 4.3 Stanford Generative Agents — Apache-2.0, no extra terms → PASS

Stock Apache 2.0, appendix copyright `Copyright 2023 Joon Sung Park`. No NOTICE file.
**Passes the licence filter cleanly** — but fails on every other engineering axis (see §3):
3 years dormant, zero tests, zero CI, hard-wired to a legacy OpenAI SDK with no base-URL
support, and pinned to a 2021–2023 dependency set that predates Python 3.11 wheels.

### 4.4 MiroFish — AGPL-3.0 → FAIL, read-only reference

Verbatim stock GNU AGPL v3 (661 lines), consistently declared as `AGPL-3.0` in the GitHub
API, `backend/pyproject.toml`, and `package.json`. **AGPL-3.0 §13** means that offering a
modified MiroFish as a network service obliges publishing the modified source. This is a
materially stricter licence than OASIS's Apache-2.0 and disqualifies it from adoption.

MiroFish is additionally the least attractive candidate on engineering grounds: it is a
wrapper *around* OASIS (pins `camel-oasis==0.2.5`, `camel-ai==0.2.78`), its main branch has
had no substantive code merge since ~2026-07-23 with 79 PRs open despite 78.8k stars, it has
no test CI, and it requires a **Zep Cloud API key** (`config.py` raises if `ZEP_API_KEY` is
missing; Zep Cloud only, self-hosted Zep is not supported).

## 5. Recommendation

**Adopt OASIS (`camel-ai/oasis`, Apache-2.0) as the engine, behind the `EngineAdapter`
interface.**

### Why

1. **Cleanest licence position.** Apache-2.0 with no extra terms, no NOTICE, no carve-outs,
   no dual licensing. AgentSociety also passes but carries a proprietary subfolder that a
   `pip install` can pull in — unnecessary provenance risk for a service we may ship.
2. **It is the domain-appropriate engine.** The product is pre-launch *product and content*
   research in a synthetic social environment. OASIS models exactly that substrate
   (timelines, posts, follows, likes, comments, recommendation feeds) with a real
   social-platform SQL schema and a pluggable recommender, plus 23 agent actions. The
   alternatives either model a different substrate (a 2D tile town; urban mobility) or wrap
   OASIS anyway.
3. **It has a documented extension seam.** `OasisEnv(agent_graph, platform, database_path,
   semaphore)` takes a `platform`; `DefaultPlatformType` covers TWITTER/REDDIT but a custom
   `Platform` instance is accepted, and the recommender is pluggable (`RecsysType`). This is
   the narrowest honest path to substrate adaptation — we would replace `Platform`, the SQL
   schema, and `ActionType`, not rewrite the engine. We record plainly that this is real work,
   not a config flag.
4. **It is maintained enough to build on, with a green CI.** Last CI run on `main` succeeded
   2026-10-12; commits continue; 120 PRs have been closed. It is low-activity but alive —
   unlike Stanford GA (dormant since 2023) and MiroFish (merge-stalled since July with a
   blocking AGPL licence).
5. **It has a peer-reviewed publication** (arXiv 2411.11581) and in-repo evaluation scripts,
   so claims about it can be traced to something citable.
6. **Its gaps are gaps our backend is required to fill anyway.** OASIS has *no per-call token
   accounting* — verified by repo-wide grep for `.usage|prompt_tokens|completion_tokens|
   total_tokens|token_count` returning zero hits. The spec mandates a `TokenLedger` recording
   prompt tokens, completion tokens, latency, and model per agent-turn. Choosing an engine that
   lacks this is not a defect here: the ledger lives in our `LLMProvider` layer, which sits
   *beneath* the engine and therefore accounts for every call regardless of engine internals.

### Why not the runner-up

**AgentSociety** is the strongest alternative and passes the filter for its core. It is
rejected as the *primary* for three reasons: (a) the proprietary `commercial/` subfolder
complicates licence provenance for a shipped service; (b) its v2 architecture is
Ray-distributed and workspace-bound — materially heavier to embed behind a simple
`EngineAdapter` for a 50-persona POC than OASIS's in-process `OasisEnv`; and (c) it already
ships its own token accounting and benchmark harness, so adopting it would duplicate
machinery the spec asks us to build, rather than composing with it. It remains the
documented fallback if OASIS proves unworkable.

## 6. Risks

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| R1 | **OASIS pins Python `>=3.10,<3.12`** — it will not install on this VM's default Python 3.13. | High | Provision a Python 3.11 interpreter out-of-band (`uv python install 3.11`, verified working — CPython 3.11.17). Record the exact interpreter in the run record. |
| R2 | **OASIS is hard-wired to social-media substrates.** `ActionType`, the SQL schema, and `DefaultPlatformType` are all social-media objects. Adapting to non-social product research is a rewrite of three layers, not configuration. | High | Treat OASIS as the *social-timeline* engine. Keep `EngineAdapter` narrow so a second engine (or the reference adapter) can serve non-timeline substrates. Do not claim general substrate support. |
| R3 | **OASIS has no per-call token accounting.** | Medium | By design, the `TokenLedger` sits in our `LLMProvider`, below the engine, so accounting is engine-independent. |
| R4 | **Dependency weight.** *(Confirmed, then mitigated.)* `camel-oasis` hard-pins `sentence-transformers==3.0.0`, pulling torch + triton + the NVIDIA CUDA stack — unnecessary for a service that calls the LLM over HTTP. A plain install did not complete on this host. | Medium → **Low** | **Mitigated:** install CPU-only torch from PyTorch's CPU index *first*, then `mcp<2`; ~1.4 GB and OASIS runs (see `docs/poc_results.md` §7.1). Also pin an exact `camel-oasis` version and record the resolved engine commit on every run record. |
| R5 | **Release cadence is slow** — latest release v0.2.5 is ~10 months old, with much commit traffic being automated chores. | Medium | Vendor the engine reference by commit hash (`bc805a1`) rather than tracking `main`; the adapter isolates us from churn. |
| R6 | **Small-model instruction-following.** OASIS prompts are large and structured; a 1B-parameter Ollama model may produce malformed actions. | Medium | The POC uses a small local model deliberately; `EngineAdapter` must tolerate and record malformed agent output rather than crash. Report this as a known gap, not a pass. |
| R7 | **AgentSociety provenance** if we fall back to it. | Low | If adopted, pin `agentsociety2` and exclude `packages/agentsociety/commercial`. |

## 7. Consequence for architecture

Because no candidate both (a) passes the licence filter and (b) runs a non-social
substrate, and because R1/R2/R4 make the heavy engine optional at POC time, the backend is
built so that **the engine is swappable and the rest of the service never imports it
directly**:

- `EngineAdapter` is a narrow protocol: `run(spec) -> trace`.
- Two implementations ship: `OasisEngineAdapter` (the adopted engine, the production path)
  and `ReferenceEngineAdapter` (a small, deterministic, dependency-free in-process engine
  used so the POC can execute end-to-end unattended on this VM).
- Every run record stores the engine name **and its commit hash**, so a trace is always
  attributable to a specific engine build (`oasis@bc805a1` or `reference@<repo sha>`).

This is the same "interface plus a null default" pattern the spec mandates for
`SearchAdapter`. `docs/poc_results.md` states explicitly which adapter produced the POC
trace; we do not present a reference-engine trace as an OASIS trace.

## 8. UNVERIFIED items

Recorded honestly; none of these change the recommendation, but none should be read as
established fact.

1. **Median time-to-first-response** — not computed for any candidate. Only open/closed
   counts and a handful of individual PR timestamps were read. "Maintainer responsiveness"
   in §3 is a qualitative reading of those counts, not a measured statistic.
2. **Numeric benchmark metrics** — no candidate produced a reproducible numeric scoreboard
   that was actually fetched. OASIS's arXiv abstract page reports no benchmark table (only
   the 1M-agent ceiling); MiroFish has **no paper or benchmark at all**; AgentSociety's
   papers claim alignment with real-world experiments but the specific numbers were not
   fetched and are **not independently verified**. The POC therefore performs **no
   discrimination testing** (§Phase 2 criterion 5).
3. **Explicit Ollama support** — OASIS does not mention Ollama in its own docs. Reachability
   via CAMEL's `OLLAMA`/`OPENAI_COMPATIBLE_MODEL` enums is an **inference from CAMEL's type
   definitions**, not a quoted OASIS feature. MiroFish's Ollama support is likewise inferred
   from its OpenAI-compatible `LLM_BASE_URL`; it is undocumented and untested there.
   AgentSociety's Ollama support is inferred from its `litellm` dependency and arbitrary
   `api_base`, not quoted.
4. **Stanford GA breakage on Python ≥3.11** — inferred from its 2021–2023 pin set
   (`gensim==3.8.0`, `Pillow==8.4.0` lack modern wheels; `Django==2.2` is EOL). No bug
   report was fetched. Treat "will not build" as unproven.
5. **Install reproducibility of OASIS** — **RESOLVED.** A plain install does not complete
   on a slow link (it pulls torch + triton + the NVIDIA CUDA stack, ≈9 MB/min). Installing
   a **CPU-only torch first**, then `mcp<2`, succeeds in ~1.4 GB and OASIS was observed
   running a real `OasisEnv` step end to end. Transcript and recipe:
   `docs/poc_results.md` §7.1. R4 is therefore **confirmed but mitigated**. What remains
   unverified is a full POC-scale run and OASIS-level token accounting (§7.1.3).
6. **AgentSociety's 10k-agent / 5M-interaction claim** — read from the arXiv abstract; not
   reproduced.
7. **AgentSociety v1 vs v2 package split** — the relationship between the legacy
   `packages/agentsociety` and the current `packages/agentsociety2` (including which one
   `pip install agentsociety2` resolves to) was observed from the tree and PyPI metadata but
   not exercised.
