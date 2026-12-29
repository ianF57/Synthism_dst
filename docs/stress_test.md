# Stress test: the run envelope

**Status: measured, with the method and the substitutions stated.** This document
records how many personas ("nodes") and rounds this build was measured to
execute, where it stopped, and what the number does and does not mean.

It is a capacity measurement of **this VM, this build, the reference engine and
an instant local model stub**, not a promise about a hosted deployment or a real
model provider. The provider is deliberately removed from the measurement: with
Ollama Cloud in the loop, every turn waits on a network call, and the result
would describe the provider's rate limits rather than the service.

---

## 1. The question

The product lets a customer choose `persona_count` and `rounds`. The API
already enforces hard caps (`MAX_PERSONA_COUNT`, default 2000, and
`MAX_ROUND_COUNT`, default 60) and reports them in `GET /health`
(`limits.max_persona_count`, `limits.max_round_count`). The question this test
answers is not "what are the caps" but **"do the caps actually execute, and
where does the service stop if you push it?"**

## 2. Method

- Separate backend process on `127.0.0.1:8099`, so the running development
  service and its data are untouched.
- `ENGINE=reference`, `LLM_PROVIDER=openai_compat`, pointed at
  `scripts/stress_stub_llm.py` on `127.0.0.1:9100`. That stub answers every
  chat completion immediately with a parsable `ACTION`/`TEXT`/`STANCE` turn.
- SQLite (`stress.db`) for the stress database. PostgreSQL is the deployment
  target; the per-turn writes are the same shape, but the numbers here are not
  a PostgreSQL benchmark.
- One in-process worker (`WORKER_ENABLED=true`, poll 0.05 s), which is the
  default single-worker topology.
- Rate limiting disabled (`RATE_LIMIT_ENABLED=false`), so a 429 is not confused
  with a capacity failure. Run creation itself is measured separately.
- `scripts/stress_ladder.py` creates each run through `POST /runs`, polls
  `GET /runs/{id}` until terminal, and records create latency, wall time,
  terminal status, backend RSS, and database size.
- The account was funded explicitly; the default signup grant is 500 credits and
  the first pass stopped on **402 insufficient credits**, not on capacity.
  That is itself a useful result: the reservation, not the engine, is the first
  wall a new account meets.

The scripts are in `scripts/stress_stub_llm.py` and `scripts/stress_ladder.py`.
The environment used is recorded in section 5.

## 3. Results

| Personas | Rounds | Turns | Created | Wall time | Status | Peak RSS | DB |
|---:|---:|---:|---|---:|---|---:|---:|
| 50 | 2 | 100 | 202 | 2.2 s | succeeded | 135 MB | 3.6 MB |
| 200 | 5 | 1,000 | 202 | 15.1 s | succeeded | 147 MB | 5.0 MB |
| 500 | 5 | 2,500 | 202 | 36.6 s | succeeded | 159 MB | 7.1 MB |
| 1,000 | 5 | 5,000 | 202 | 72.8 s | succeeded | 183 MB | 19.1 MB |
| 2,000 | 5 | 10,000 | 202 | 145.4 s | succeeded | 224 MB | 34.9 MB |
| 500 | 10 | 5,000 | 202 | 74.0 s | succeeded | 209 MB | 41.5 MB |
| 1,000 | 10 | 10,000 | 202 | 146.9 s | succeeded | 226 MB | 55.4 MB |
| 2,000 | 10 | 20,000 | 202 | 290.3 s | succeeded | 319 MB | 92.9 MB |
| 2,000 | 60 | 120,000 | 202 | 1,838 s (30.6 min, concurrent with e2e) | succeeded | 918 MB | 290 MB |

The 2,000 x 60 row was measured while the frontend production build and e2e
suite ran concurrently on the same VM, so its wall time is an upper bound on
this hardware. The other rows were measured sequentially.

**Run creation itself is not the bottleneck.** Every create in the table
returned 202 in 13 to 83 ms. The cost is linear in turns: the 2,000 x 10 shape
is 20,000 turns in 290 s, about 14.5 ms per turn on this VM with the instant
stub, split between the engine, the per-turn live buffer write and the run
timeline. The cap shape, 2,000 x 60, is 120,000 turns and measured **1,838 s
(30.6 minutes)** with a peak RSS of **918 MB** and a **290 MB** database. That
run used 3,840,032 tokens and was charged 3,841 credits. It was measured while
the frontend production build and e2e suite ran concurrently, so the wall time
is an upper bound.

## 4. What this means for client limits

- The **hard caps are 2,000 personas and 60 rounds**. The API refuses beyond
  them with a 422, so a client can present them as the absolute maximum.
- The **binding constraint at the cap is wall time, not a crash.** The largest
  accepted shape, 2,000 x 60, completed in 30.6 minutes with no provider
  latency, a peak RSS of 918 MB and a 290 MB database. It did not fail, time
  out or exhaust memory. With a real hosted model, provider latency and rate
  limits dominate, so treat 30.6 minutes as a floor for the local work, not a
  promise about a hosted run.
- The **credit reservation** is a separate limit and applies first to a new
  account: the default 500-credit signup grant covers a small run, not a
  2,000-persona one.
- A client should therefore treat the caps as **accepted shapes**, and show an
  estimate of expected wall time and credit hold before creating the run.
- For an interactive session, 500 personas x 10 rounds measured 74 s; the cap
  shape is a background job, not something to wait on in a browser tab. A
  sensible default recommendation is 50 to 500 personas and 2 to 10 rounds,
  with the full 2,000 x 60 available for batch work.

## 5. Environment

```text
DATABASE_URL=sqlite:///stress.db
ENGINE=reference
LLM_PROVIDER=openai_compat
OPENAI_BASE_URL=http://127.0.0.1:9100/v1
OPENAI_MODEL=stub-1
WORKER_ENABLED=true
WORKER_POLL_SECONDS=0.05
RATE_LIMIT_ENABLED=false
SEARCH_MODE=off
SEED_FETCH_URLS=false
ENVIRONMENT=development
```

## 6. What was not measured

- **A real model provider.** The stub removes provider latency and rate limits
  on purpose. It cannot tell you how a 2,000-persona run behaves against Ollama
  Cloud.
- **PostgreSQL.** SQLite is serialized differently and its write path is not the
  deployment's. The PostgreSQL suite (`make test-pg`) covers correctness, not
  throughput.
- **Multiple workers or multiple API processes.** The worker is single-process;
  the claim and the database are designed for more, but that topology was not
  measured here.
- **OASIS.** `ENGINE=oasis` is refused by the API because its model calls bypass
  token accounting; it is not part of this envelope.
- **Concurrent runs.** The ladder is sequential. A second concurrent run would
  share the single worker and roughly double the wall time, not break the API;
  the claim is atomic. That was not measured.

## 7. Reproducing

```bash
# terminal 1
.venv/bin/python scripts/stress_stub_llm.py

# terminal 2: the stress backend, with the environment in section 5
ALLOW_TEST_ADMIN=true ADMIN_EMAIL=stress@example.com \
ADMIN_INITIAL_PASSWORD=stress-password-123 \
LOCAL_SESSION_SECRET=stress-local-session-secret-0123456789abcdef \
.venv/bin/python -m synthsim --host 127.0.0.1 --port 8099

# seed the admin and fund it (the initial password is single-use)
.venv/bin/python scripts/seed_admin.py
# then POST /auth/test-admin/login, POST /auth/change-password,
# then grant credits with POST /admin/users/{user_id}/credits

# terminal 3
STRESS_PASSWORD=<the rotated password> .venv/bin/python scripts/stress_ladder.py
```

The ladder writes `results.json` next to the database and prints one JSON line
per shape.
