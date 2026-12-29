#!/usr/bin/env python
"""Scale-limit measurement harness.

This measures how far one ``RunService.execute`` can go, and what saturates
first. It is deliberately *free*: every scale point except stage 2 runs against
a stub model provider speaking Ollama's native wire format (the protocol the
e2e suite's ``frontend/e2e/stub-llm.ts`` implements). No provider token is
spent by stage 1.

THE DATABASE GUARD
------------------
Every command that touches the database calls :func:`assert_scratch_dsn`, which
refuses anything except the scratch PostgreSQL database:

    postgresql+psycopg://synthsim:synthsim@127.0.0.1:55432/synthsim_scale

The deployment's DSN is a Supabase pooler URL. A point at a million agents
against it would be a destructive load test on a live database, so the check is
hard rather than advisory.

COMMANDS
--------
    point       run one (personas x rounds) point and write a JSON record
    suite       run a named set of points in child processes and aggregate
    micro       engine-level microbenchmarks (no database where possible)
    persona-mem measure bytes per persona for a given count

Examples
--------
    # one point
    python scripts/scale_harness.py point --personas 1000 --rounds 1 \
        --provider stub-http --out /tmp/p.json

    # the stage-1 tables
    python scripts/scale_harness.py suite --name stage1

    # quadratic evidence for the reference engine's reply-target pick
    python scripts/scale_harness.py micro --name quadratic

A point may legitimately die. The driver records the exit, the last turn the
run had committed and the peak RSS, because a run that dies is a result.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

SCRATCH_HOST = "127.0.0.1"
SCRATCH_PORT = 55432
SCRATCH_DB = "synthsim_scale"
SCRATCH_USER = "synthsim"
SCRATCH_PASSWORD = "synthsim"
SCRATCH_DSN = (
    f"postgresql+psycopg://{SCRATCH_USER}:{SCRATCH_PASSWORD}"
    f"@{SCRATCH_HOST}:{SCRATCH_PORT}/{SCRATCH_DB}"
)

RESULTS_DIR = REPO / "results" / "scale"
STUB_MODEL = "stub-synth-1"
STUB_DIGEST = "stubdigest0123456789abcdef"

#: The stub's text pools, copied from frontend/e2e/stub-llm.ts so the two
#: stubs answer the same way. Kept as a port rather than shared because Node is
#: not installed on this host; the wire format is what matters and it is copied
#: exactly (prompt_eval_count, eval_count, message.content, done_reason).
STUB_POSTS = [
    "At that price I would probably wait for a sale before committing.",
    "This sounds convenient, but I already have a routine that works.",
    "I would try it once, but the subscription model puts me off.",
    "Finally something that fits how I actually drink coffee.",
    "Twelve bottles is a lot to commit to before I know I like it.",
    "The two-week delivery is the part that sells it for me.",
    "I do not see what this gives me over the shop on the corner.",
    "Worth it if the quality is there, but I would want to taste it first.",
]
STUB_REPLIES = [
    "Agreed, the commitment is the sticking point for me too.",
    "I had not thought about the delivery angle. That changes it.",
    "Same. Until I have tried it, the price is hard to justify.",
    "I would split it with someone rather than subscribe alone.",
    "The convenience is real, but so is the cost over a year.",
]


# --------------------------------------------------------------------------- #
# Guard
# --------------------------------------------------------------------------- #


def assert_scratch_dsn(dsn: str) -> None:
    """Abort unless ``dsn`` is the scratch database. Never advisory."""
    from sqlalchemy.engine import make_url

    try:
        url = make_url(dsn)
    except Exception as exc:  # noqa: BLE001 - an unparseable DSN is a refusal too
        raise SystemExit(f"REFUSING: cannot parse database URL ({exc})")

    problems = []
    if not url.drivername.startswith("postgresql"):
        problems.append(f"driver is {url.drivername!r}, not postgresql")
    if url.host not in (SCRATCH_HOST, "localhost"):
        problems.append(f"host is {url.host!r}, not {SCRATCH_HOST}")
    if url.port != SCRATCH_PORT:
        problems.append(f"port is {url.port!r}, not {SCRATCH_PORT}")
    if url.database != SCRATCH_DB:
        problems.append(f"database is {url.database!r}, not {SCRATCH_DB}")
    if "supabase" in dsn.lower() or "pooler" in dsn.lower():
        problems.append("the URL names Supabase/a pooler")

    if problems:
        raise SystemExit(
            "REFUSING TO RUN: this harness only runs against the scratch "
            f"database {SCRATCH_DSN}\n  - " + "\n  - ".join(problems)
            + "\nThe deployment database is not a load-test target."
        )


# --------------------------------------------------------------------------- #
# Stub provider
# --------------------------------------------------------------------------- #


def _stub_hash(text: str) -> int:
    h = 0
    for ch in text:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
        if h >= 2**31:
            h -= 2**32
    return abs(h)


def _stub_answer(prompt: str) -> tuple[str, int, int]:
    seed = _stub_hash(prompt)
    is_reply = seed % 3 != 0
    pool = STUB_REPLIES if is_reply else STUB_POSTS
    text = pool[seed % len(pool)]
    content = f"ACTION: {'reply' if is_reply else 'post'}\nTEXT: {text}"
    prompt_tokens = 60 + (seed % 120)
    completion_tokens = 12 + (seed % 20)
    return content, prompt_tokens, completion_tokens


def start_stub_server():
    """A local HTTP server speaking Ollama's /api/tags and /api/chat."""
    import json as _json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):  # silence per-request logging
            return

        def _send(self, status: int, payload: dict) -> None:
            body = _json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API
            if self.path.startswith("/api/tags"):
                self._send(
                    200,
                    {
                        "models": [
                            {"name": STUB_MODEL, "model": STUB_MODEL, "digest": STUB_DIGEST}
                        ]
                    },
                )
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802 - http.server API
            if not self.path.startswith("/api/chat"):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            try:
                body = _json.loads(raw.decode("utf-8"))
                prompt = "\n".join(
                    m.get("content", "") for m in body.get("messages", [])
                )
            except Exception:  # noqa: BLE001 - a malformed body still gets an answer
                prompt = ""
            content, prompt_tokens, completion_tokens = _stub_answer(prompt)
            self._send(
                200,
                {
                    "model": STUB_MODEL,
                    "created_at": "2026-10-18T00:00:00Z",
                    "message": {"role": "assistant", "content": content},
                    "done": True,
                    "done_reason": "stop",
                    "total_duration": 2_000_000,
                    "eval_count": completion_tokens,
                    "prompt_eval_count": prompt_tokens,
                    "prompt_eval_cached_count": 0,
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="stub-llm", daemon=True)
    thread.start()
    return server, server.server_address[1]


class InProcessStub:
    """The same answer without HTTP, so the DB path can be measured alone."""

    name = "ollama"

    def __init__(self, settings):
        from synthsim.interfaces import ModelInfo

        self.settings = settings
        self._info = ModelInfo(
            provider="ollama", model=STUB_MODEL, digest=STUB_DIGEST, extra={}
        )

    def describe(self):
        return self._info

    def health(self):
        return {"ok": True, "provider": "ollama", "model": STUB_MODEL}

    def complete(self, prompt, params, ctx):
        from synthsim.interfaces import LLMResponse
        from synthsim.llm.base import estimate_tokens  # noqa: F401
        from synthsim.schemas import TokenUsage

        content, prompt_tokens, completion_tokens = _stub_answer(prompt)
        return LLMResponse(
            text=content,
            usage=TokenUsage(
                provider="ollama",
                model=STUB_MODEL,
                model_digest=STUB_DIGEST,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=0.0,
                cost_usd=None,
                estimated=False,
            ),
            raw={"done_reason": "stop"},
        )


# --------------------------------------------------------------------------- #
# Process measurement helpers
# --------------------------------------------------------------------------- #


def rss_mb() -> float:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def mem_available_mb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


class Progress:
    """A tiny JSON file the driver can read while the child runs.

    The driver cannot ask a process that has just been killed how far it got,
    and the database can tell it the last committed turn only if it knows the
    run id before the run starts (it does, creation happens first). ``phase``
    separates "still building a million personas" from "turning".
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict = {"phase": "starting", "run_id": None, "seq": 0}

    def update(self, **kwargs) -> None:
        self.data.update(kwargs)
        if self.path:
            write_json_atomic(self.path, self.data)


# --------------------------------------------------------------------------- #
# One measured point
# --------------------------------------------------------------------------- #


def seed_pricing(session) -> None:
    """No-op in the B2B-stripped research build (pricing removed)."""
    return None


def clean_scratch() -> None:
    """Empty the scratch database's run tables. Scratch only, by construction."""
    from sqlalchemy import text

    from synthsim.db import get_engine

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE runs CASCADE"))
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        for table in (
            "runs",
            "run_turns",
            "token_ledger",
            "traces",
            "reports",
            "run_events",
            "credit_ledger",
            "audit_log",
        ):
            try:
                conn.execute(text(f"VACUUM {table}"))
            except Exception:  # noqa: BLE001 - vacuum is housekeeping, not evidence
                pass


def table_stats(run_id: str) -> dict:
    from sqlalchemy import text

    from synthsim.db import get_engine

    engine = get_engine()
    out: dict = {}
    with engine.connect() as conn:
        for table, where in (
            ("run_turns", "WHERE run_id = :rid"),
            ("token_ledger", "WHERE run_id = :rid"),
        ):
            count = conn.execute(
                text(f"SELECT count(*) FROM {table} {where}"), {"rid": run_id}
            ).scalar_one()
            out[f"{table}_rows"] = int(count)
        for table in ("run_turns", "token_ledger", "traces", "reports", "runs"):
            out[f"{table}_bytes"] = int(
                conn.execute(
                    text("SELECT pg_total_relation_size(to_regclass(:t))"),
                    {"t": table},
                ).scalar_one()
            )
        out["trace_json_bytes"] = int(
            conn.execute(
                text(
                    "SELECT COALESCE(sum(pg_column_size(trace)), 0) FROM traces "
                    "WHERE run_id = :rid"
                ),
                {"rid": run_id},
            ).scalar_one()
        )
        out["database_bytes"] = int(
            conn.execute(text("SELECT pg_database_size(current_database())")).scalar_one()
        )
    return out


def ledger_summary(run_id: str) -> dict:
    """Per-call token and latency statistics, straight from ``token_ledger``.

    Stage 2's constants come from here. Percentiles are computed by the
    database so a million-row run does not have to be pulled into Python.
    """
    from sqlalchemy import text

    from synthsim.db import get_engine

    out: dict = {}
    with get_engine().connect() as conn:
        for purpose in ("agent_turn", "overview"):
            row = conn.execute(
                text(
                    """
                    SELECT count(*) AS calls,
                           COALESCE(sum(prompt_tokens), 0) AS prompt_tokens,
                           COALESCE(sum(completion_tokens), 0) AS completion_tokens,
                           COALESCE(sum(total_tokens), 0) AS total_tokens,
                           COALESCE(sum(cost_usd), 0) AS cost_usd,
                           COALESCE(avg(prompt_tokens), 0) AS prompt_mean,
                           COALESCE(avg(completion_tokens), 0) AS completion_mean,
                           COALESCE(avg(latency_ms), 0) AS latency_mean,
                           COALESCE(min(latency_ms), 0) AS latency_min,
                           COALESCE(max(latency_ms), 0) AS latency_max,
                           COALESCE(percentile_cont(0.5) WITHIN GROUP (
                               ORDER BY latency_ms), 0) AS latency_p50,
                           COALESCE(percentile_cont(0.95) WITHIN GROUP (
                               ORDER BY latency_ms), 0) AS latency_p95
                    FROM token_ledger
                    WHERE run_id = :rid AND purpose = :purpose
                    """
                ),
                {"rid": run_id, "purpose": purpose},
            ).mappings().one()
            out[purpose] = {
                key: (float(value) if isinstance(value, float) else int(value))
                for key, value in row.items()
            }
    return out


def run_point(args: argparse.Namespace) -> dict:
    dsn = args.database_url or SCRATCH_DSN
    assert_scratch_dsn(dsn)

    # Environment first: Settings reads it, and the cache must be dropped.
    os.environ["DATABASE_URL"] = dsn
    os.environ["LLM_PROVIDER"] = "ollama"
    os.environ["SEARCH_MODE"] = "off"
    os.environ["WORKER_ENABLED"] = "false"

    if args.provider == "real":
        # Deliberately leave the provider settings alone: .env supplies the
        # real endpoint, model, key, timeout and retry count. Stage 2 must
        # measure the deployment's own call path, not a harness variant.
        server = None
    else:
        server = None
        os.environ["OLLAMA_MODEL"] = STUB_MODEL
        os.environ["OLLAMA_THINK"] = "false"
        os.environ["LLM_MAX_RETRIES"] = "0"
        os.environ["LLM_TIMEOUT_SECONDS"] = "30"
        # An empty key would make the provider look like Ollama Cloud; the
        # stub is a local daemon and takes no Authorization header.
        os.environ.pop("OLLAMA_API_KEY", None)
        if args.provider == "stub-http":
            server, port = start_stub_server()
            os.environ["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{port}"
        else:
            os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:9"

    from synthsim import config as config_module

    config_module.reset_settings_cache()
    settings = config_module.get_settings()
    config_module.configure_logging(level=os.environ.get("LOG_LEVEL", "WARNING"))

    from synthsim import db as db_module

    db_module.reset_engine()
    db_module.init_engine(dsn)
    db_module.create_all()

    from synthsim.service import RunService
    import synthsim.service as service_module

    if args.provider == "stub-inprocess":
        stub = InProcessStub(settings)
        service_module.build_provider = lambda _settings=None, _name=None: stub

    if args.provider == "real":
        config_module.reset_settings_cache()
        settings = config_module.get_settings()
        if not settings.ollama_api_key:
            raise SystemExit(
                "stage 2 requires OLLAMA_API_KEY (read from .env); not set"
            )
        # Budget guard, before a single call. The estimate is the worst case
        # the run could spend if every call used its full completion budget and
        # the full measured prompt size. Refuse if it could cross the ceiling.
        prices = settings.price_for("ollama", settings.ollama_model)
        if not prices:
            raise SystemExit(
                f"no price for ollama/{settings.ollama_model} in .env PRICE_TABLE; "
                "cost would be unmeasured"
            )
        per_call = (
            4_000 / 1000.0 * float(prices["input"])
            + 3_200 / 1000.0 * float(prices["output"])
        )
        worst = (args.personas * args.rounds + 1) * per_call
        if worst > args.max_spend_usd:
            raise SystemExit(
                f"REFUSING: worst-case spend ${worst:.4f} exceeds the "
                f"${args.max_spend_usd:.2f} ceiling"
            )
        print(
            f"stage 2 budget: {args.personas * args.rounds + 1} calls, "
            f"worst case ${worst:.4f} of ${args.max_spend_usd:.2f}",
            flush=True,
        )

    if args.clean:
        clean_scratch()

    from synthsim.db import session_scope
    from synthsim.schemas import RunParameters, RunSpec, SeedItem

    spec = RunSpec(
        seed=args.seed,
        persona_count=args.personas,
        rounds=args.rounds,
        seed_items=[
            SeedItem(
                id="seed-1",
                kind="text",
                label="brief",
                text=(
                    "A twelve-bottle coffee subscription at $12 a month, "
                    "delivered every two weeks."
                ),
            )
        ],
        parameters=RunParameters(),
        search_mode="off",
        engine="reference",
        label=f"scale-{args.personas}x{args.rounds}-{args.provider}",
    )

    progress = Progress(Path(args.progress) if args.progress else None)
    progress.update(phase="create", personas=args.personas, rounds=args.rounds)

    service = RunService(settings)
    with session_scope() as session:
        seed_pricing(session)
        created = service.create(session, spec)
    run_id = created.run_id
    progress.update(phase="created", run_id=run_id)

    from synthsim import models
    from synthsim.db import get_engine
    from sqlalchemy import func, select

    # Instrument the two phases a killed process would otherwise hide. The
    # wrappers only record; they never change behaviour.
    import synthsim.persona as persona_module
    import synthsim.engine.reference as reference_module

    original_persona_build = persona_module.PersonaFactory.build
    original_engine_run = reference_module.ReferenceEngineAdapter.run

    def persona_build(self, *fargs, **fkwargs):
        progress.update(phase="personas")
        started = time.perf_counter()
        result = original_persona_build(self, *fargs, **fkwargs)
        progress.update(
            phase="personas_done",
            personas_wall_s=round(time.perf_counter() - started, 3),
            rss_after_personas_mb=round(rss_mb(), 1),
            personas_built=len(result),
        )
        return result

    def engine_run(self, *fargs, **fkwargs):
        progress.update(phase="engine", rss_at_engine_start_mb=round(rss_mb(), 1))
        return original_engine_run(self, *fargs, **fkwargs)

    persona_module.PersonaFactory.build = persona_build
    reference_module.ReferenceEngineAdapter.run = engine_run

    samples: list[dict] = []
    stop_monitor = threading.Event()

    def monitor() -> None:
        while not stop_monitor.is_set():
            sample = {
                "t_s": round(time.perf_counter() - started_at, 3),
                "rss_mb": round(rss_mb(), 1),
                "available_mb": round(mem_available_mb(), 1),
            }
            try:
                with get_engine().connect() as conn:
                    sample["seq"] = int(
                        conn.execute(
                            select(func.max(models.RunTurn.seq)).where(
                                models.RunTurn.run_id == run_id
                            )
                        ).scalar_one_or_none()
                        or 0
                    )
            except Exception:  # noqa: BLE001 - a sample failure is not a run failure
                sample["seq"] = None
            samples.append(sample)
            progress.update(seq=sample["seq"] or 0)
            stop_monitor.wait(1.0)

    started_at = time.perf_counter()
    monitor_thread = threading.Thread(target=monitor, name="rss-monitor", daemon=True)
    monitor_thread.start()
    peak_observed = rss_mb()
    error: str | None = None

    try:
        with session_scope() as session:
            service.execute(session, run_id)
    except BaseException as exc:  # noqa: BLE001 - a failed point is a measurement
        error = f"{type(exc).__name__}: {exc}"
    finally:
        stop_monitor.set()
        monitor_thread.join(timeout=3)
        persona_module.PersonaFactory.build = original_persona_build
        reference_module.ReferenceEngineAdapter.run = original_engine_run
        if server is not None:
            server.shutdown()

    wall = time.perf_counter() - started_at
    progress.update(phase="done")

    stats = table_stats(run_id)
    from synthsim.db import session_scope as scope2

    run_status = None
    run_error = None
    tokens = {}
    with scope2() as session:
        run = session.get(models.Run, run_id)
        if run is not None:
            run_status = run.status
            run_error = run.error
            tokens = {
                "prompt_tokens": run.prompt_tokens,
                "completion_tokens": run.completion_tokens,
                "total_tokens": run.total_tokens,
                "llm_calls": run.llm_calls,
                "cost_usd": run.cost_usd,
                "latency_ms": run.latency_ms,
            }

    turns = int(stats["run_turns_rows"])
    peak_rss = max(
        [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0]
        + [s["rss_mb"] for s in samples]
    )
    result = {
        "personas": args.personas,
        "rounds": args.rounds,
        "turns_expected": args.personas * args.rounds,
        "provider": args.provider,
        "run_id": run_id,
        "status": run_status,
        "error": error or run_error,
        "wall_s": round(wall, 3),
        "turns_measured": turns,
        "turns_per_second": round(turns / wall, 2) if wall > 0 else None,
        "ms_per_turn": round(1000.0 * wall / turns, 3) if turns else None,
        "peak_rss_mb": round(peak_rss, 1),
        "final_rss_mb": round(rss_mb(), 1),
        "tokens": tokens,
        "ledger": ledger_summary(run_id),
        **stats,
        "mem_available_at_start_mb": args.mem_available_mb,
        "samples": samples[-20:],
    }
    if args.out:
        write_json_atomic(Path(args.out), result)
    return result


# --------------------------------------------------------------------------- #
# Microbenchmarks
# --------------------------------------------------------------------------- #


def micro_quadratic(args: argparse.Namespace) -> dict:
    """Engine-only cost at increasing turn counts. No database, no model.

    Isolates the reference engine's per-turn work. If reply-target selection
    scans the whole accumulated feed, this is where an O(n^2) shows: the time
    per point quadruples when the turn count doubles.
    """
    from synthsim.engine.reference import ReferenceEngineAdapter
    from synthsim.interfaces import LLMResponse, ModelInfo, RunContext
    from synthsim.persona import DEFAULT_SEGMENTS, PersonaFactory
    from synthsim.schemas import RunParameters, RunSpec, SeedItem, TokenUsage

    class Noop:
        name = "noop"

        def describe(self):
            return ModelInfo(provider="noop", model="noop", digest="noop")

        def complete(self, prompt, params, ctx):
            return LLMResponse(
                text="ACTION: post\nTEXT: a short answer.",
                usage=TokenUsage(
                    provider="noop",
                    model="noop",
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                    latency_ms=0.0,
                ),
            )

    results = []
    for count in args.sizes:
        rss_before = rss_mb()
        personas = PersonaFactory(DEFAULT_SEGMENTS).build(seed=1, count=count)
        rss_personas = rss_mb()
        spec = RunSpec(
            seed=1,
            persona_count=count,
            rounds=args.rounds,
            seed_items=[SeedItem(id="s1", kind="text", text="brief")],
            parameters=RunParameters(),
            engine="reference",
        )
        ctx = RunContext(
            run_id="micro",
            seed=1,
            personas=personas,
            seed_items=list(spec.seed_items),
            llm=Noop(),
            search=None,  # search_mode is off, so it is never touched
            parameters=spec.parameters,
            search_mode="off",
        )
        engine = ReferenceEngineAdapter()
        started = time.perf_counter()
        trace = engine.run(spec, ctx)
        wall = time.perf_counter() - started
        turns = sum(len(r.turns) for r in trace.rounds)
        results.append(
            {
                "personas": count,
                "rounds": args.rounds,
                "turns": turns,
                "wall_s": round(wall, 3),
                "ms_per_turn": round(1000.0 * wall / max(1, turns), 4),
                "rss_before_mb": round(rss_before, 1),
                "rss_after_personas_mb": round(rss_personas, 1),
                "rss_after_run_mb": round(rss_mb(), 1),
                "bytes_per_persona": round(
                    (rss_personas - rss_before) * 1024 * 1024 / max(1, count), 1
                ),
                "bytes_per_turn": round(
                    (rss_mb() - rss_personas) * 1024 * 1024 / max(1, turns), 1
                ),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            }
        )
        del trace, personas, ctx
    return {"sizes": args.sizes, "rounds": args.rounds, "results": results}


def micro_persona_memory(args: argparse.Namespace) -> dict:
    """Bytes of resident memory per persona, measured by delta."""
    from synthsim.persona import DEFAULT_SEGMENTS, PersonaFactory

    factory = PersonaFactory(DEFAULT_SEGMENTS)
    baseline = rss_mb()
    started = time.perf_counter()
    personas = factory.build(seed=1, count=args.count)
    build_s = time.perf_counter() - started
    after = rss_mb()
    bytes_each = (after - baseline) * 1024 * 1024 / max(1, len(personas))
    return {
        "count": args.count,
        "build_s": round(build_s, 3),
        "rss_before_mb": round(baseline, 1),
        "rss_after_mb": round(after, 1),
        "bytes_per_persona": round(bytes_each, 1),
        "personas_built": len(personas),
    }


def micro_components(args: argparse.Namespace) -> dict:
    """Per-turn component costs on the scratch database."""
    dsn = args.database_url or SCRATCH_DSN
    assert_scratch_dsn(dsn)
    os.environ["DATABASE_URL"] = dsn
    from synthsim import config as config_module

    config_module.reset_settings_cache()
    from synthsim import db as db_module

    db_module.reset_engine()
    db_module.init_engine(dsn)
    db_module.create_all()
    if args.clean:
        clean_scratch()

    from synthsim.db import session_scope
    from synthsim.live import LiveTurnStore
    from synthsim.schemas import AgentTurn, TokenUsage

    n = args.count
    out: dict = {}

    # a) one run_turns INSERT + COMMIT per turn (the live path)
    from synthsim.service import RunService
    from synthsim.schemas import RunSpec, SeedItem, RunParameters

    service = RunService()
    with session_scope() as session:
        created = service.create(
            session,
            RunSpec(
                seed=1,
                persona_count=1,
                rounds=1,
                seed_items=[SeedItem(id="s", kind="text", text="t")],
                parameters=RunParameters(),
                engine="reference",
            ),
        )
    store = LiveTurnStore(created.run_id)
    turn = AgentTurn(
        round=0,
        turn=0,
        agent_id="a",
        persona_id="a",
        segment="s",
        action="post",
        content="x" * 120,
        references=[],
        usage=TokenUsage(
            provider="stub",
            model="stub",
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            latency_ms=1.0,
        ),
    )
    started = time.perf_counter()
    for _ in range(n):
        store.record(turn)
    wall = time.perf_counter() - started
    out["live_turn_commit"] = {
        "n": n,
        "wall_s": round(wall, 3),
        "ms_each": round(1000.0 * wall / n, 4),
    }

    # b) the cancellation probe: one short SELECT on its own session per turn
    check = service._cancellation_check(created.run_id)
    started = time.perf_counter()
    for _ in range(n):
        check()
    wall = time.perf_counter() - started
    out["cancellation_probe"] = {
        "n": n,
        "wall_s": round(wall, 3),
        "ms_each": round(1000.0 * wall / n, 4),
    }

    # c) ledger rows: one bulk transaction of N ORM inserts
    from synthsim.models import LedgerRow

    started = time.perf_counter()
    with session_scope() as session:
        for index in range(n):
            session.add(
                LedgerRow(
                    run_id=created.run_id,
                    round_index=0,
                    turn_index=index,
                    agent_id="a",
                    purpose="agent_turn",
                    provider="stub",
                    model="stub",
                    model_digest="d",
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                    latency_ms=1.0,
                    cost_usd=None,
                    estimated=False,
                )
            )
    wall = time.perf_counter() - started
    out["ledger_bulk_insert"] = {
        "n": n,
        "wall_s": round(wall, 3),
        "ms_each": round(1000.0 * wall / n, 4),
    }

    # d) trace serialization: N AgentTurns, model_dump(mode="json")
    from synthsim.schemas import AgentTurn as AT

    turns = [
        AT(
            round=0,
            turn=i,
            agent_id=f"agent{i%50}",
            persona_id=f"agent{i%50}",
            segment="seg",
            action="reply",
            content="a sentence of synthetic opinion " * 3,
            references=[],
            usage=turn.usage,
        )
        for i in range(n)
    ]
    started = time.perf_counter()
    dumped = [t.model_dump(mode="json") for t in turns]
    wall = time.perf_counter() - started
    out["trace_dump"] = {
        "n": n,
        "wall_s": round(wall, 3),
        "ms_each": round(1000.0 * wall / n, 4),
        "json_bytes": len(json.dumps(dumped)),
    }
    del turns, dumped

    if args.provider == "stub-http":
        server, port = start_stub_server()
        os.environ["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{port}"
        os.environ["OLLAMA_MODEL"] = STUB_MODEL
        os.environ["OLLAMA_API_KEY"] = ""
        os.environ["LLM_MAX_RETRIES"] = "0"
        config_module.reset_settings_cache()
        from synthsim.llm import build_provider
        from synthsim.interfaces import LLMCallContext

        provider = build_provider(config_module.get_settings())
        ctx = LLMCallContext(run_id="m", round=0, turn=0, agent_id="a")
        params = RunParameters()
        started = time.perf_counter()
        for _ in range(n):
            provider.complete("a short prompt", params, ctx)
        wall = time.perf_counter() - started
        out["stub_http_call"] = {
            "n": n,
            "wall_s": round(wall, 3),
            "ms_each": round(1000.0 * wall / n, 4),
        }
        server.shutdown()

    return out


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

STAGE1_SINGLE = [(1000, 1), (10000, 1), (100000, 1), (1000000, 1)]
STAGE1_ROUNDS = [(50, rounds) for rounds in (1, 5, 10, 20, 30, 40, 50, 60)]
#: Stage 2. 200 x 1 is the brief's point; 50 x 5 is the product's advertised
#: shape and is where the prompt carries a feed window, which changes the
#: per-turn token count materially (see docs/scale_limits.md).
STAGE2 = [(200, 1), (50, 5)]


def _child_command(args, personas: int, rounds: int, out: Path, progress: Path) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "point",
        "--personas",
        str(personas),
        "--rounds",
        str(rounds),
        "--provider",
        args.provider,
        "--database-url",
        args.database_url or SCRATCH_DSN,
        "--out",
        str(out),
        "--progress",
        str(progress),
        "--clean",
        "--mem-available-mb",
        str(round(mem_available_mb(), 1)),
    ]
    if getattr(args, "max_spend_usd", None) is not None:
        command += ["--max-spend-usd", str(args.max_spend_usd)]
    return command


def _run_child(command: list[str], kill_rss_mb: float, timeout_s: float) -> dict:
    """Run one point child, watching its RSS, and record how it ended."""
    out = Path(command[command.index("--out") + 1])
    progress_path = Path(command[command.index("--progress") + 1])
    log_path = out.with_suffix(".log")
    started = time.perf_counter()
    # A pipe would deadlock the child once its log exceeded the 64 KB kernel
    # buffer, because nobody reads it while the RSS loop runs.
    log_handle = open(log_path, "wb")
    proc = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )
    peak = 0.0
    killed_for_rss = False
    timed_out = False
    while proc.poll() is None:
        elapsed = time.perf_counter() - started
        try:
            with open(f"/proc/{proc.pid}/status", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        peak = max(peak, int(line.split()[1]) / 1024.0)
                        break
        except OSError:
            pass
        if peak > kill_rss_mb:
            killed_for_rss = True
            proc.kill()
            break
        if elapsed > timeout_s:
            timed_out = True
            proc.kill()
            break
        time.sleep(0.5)
    proc.wait()
    log_handle.close()
    try:
        last_output = log_path.read_bytes()[-4000:]
    except OSError:
        last_output = b""
    wall = time.perf_counter() - started
    result: dict = {}
    if out.exists():
        try:
            result = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result = {}
    progress: dict = {}
    if progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            progress = {}
    result.update(
        {
            "exit_code": proc.returncode,
            "driver_wall_s": round(wall, 3),
            "driver_peak_rss_mb": round(peak, 1),
            "killed_for_rss": killed_for_rss,
            "timed_out": timed_out,
            "progress": progress,
            "turns_committed_at_exit": progress.get("seq"),
            "stderr_tail": last_output.decode("utf-8", "replace")[-2000:],
        }
    )
    if (killed_for_rss or timed_out) and progress.get("run_id"):
        # A process killed mid-run leaves its row behind. Record what state the
        # database is in, because that state is part of the finding.
        try:
            from sqlalchemy import create_engine, text

            engine = create_engine(SCRATCH_DSN, future=True)
            with engine.connect() as conn:
                row = conn.execute(
                    text("SELECT status, attempts FROM runs WHERE run_id = :rid"),
                    {"rid": progress["run_id"]},
                ).mappings().first()
            result["run_row_after_kill"] = dict(row) if row else None
            engine.dispose()
        except Exception as exc:  # noqa: BLE001 - evidence, not a failure
            result["run_row_after_kill"] = f"unreadable: {exc}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def suite(args: argparse.Namespace) -> dict:
    if args.name == "stage1":
        points = STAGE1_SINGLE
    elif args.name == "stage1-rounds":
        points = STAGE1_ROUNDS
    elif args.name == "stage2":
        points = STAGE2
    else:
        raise SystemExit(f"unknown suite {args.name!r}")

    run_dir = RESULTS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for personas, rounds in points:
        label = f"{personas}x{rounds}"
        out = run_dir / f"point_{label}.json"
        progress = run_dir / f"point_{label}.progress.json"
        if out.exists() and not args.force:
            try:
                existing = json.loads(out.read_text(encoding="utf-8"))
                if existing.get("status") == "succeeded" or existing.get("exit_code", 1) != 0:
                    print(f"skip {label}: already measured", flush=True)
                    results.append(existing)
                    continue
            except json.JSONDecodeError:
                pass
        print(f"=== point {label} ({args.provider}) ===", flush=True)
        command = _child_command(args, personas, rounds, out, progress)
        result = _run_child(command, args.kill_rss_mb, args.timeout_s)
        print(
            f"    status={result.get('status')} turns={result.get('turns_measured')} "
            f"wall={result.get('wall_s') or result.get('driver_wall_s')}s "
            f"peak_rss={result.get('peak_rss_mb') or result.get('driver_peak_rss_mb')}MB "
            f"killed_rss={result.get('killed_for_rss')}",
            flush=True,
        )
        results.append(result)

    summary = {"name": args.name, "provider": args.provider, "results": results}
    write_json_atomic(RESULTS_DIR / f"{args.name}.json", summary)
    return summary


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--database-url", default=None)
        sub.add_argument("--provider", default="stub-http",
                         choices=["stub-http", "stub-inprocess", "real"])
        sub.add_argument("--seed", type=int, default=20261018)
        sub.add_argument("--out", default=None)
        sub.add_argument("--progress", default=None)
        sub.add_argument("--clean", action="store_true")
        sub.add_argument("--mem-available-mb", type=float, default=0.0)
        sub.add_argument("--force", action="store_true")

    point = subs.add_parser("point")
    common(point)
    point.add_argument("--personas", type=int, required=True)
    point.add_argument("--rounds", type=int, required=True)
    point.add_argument("--max-spend-usd", type=float, default=5.0)

    suite_parser = subs.add_parser("suite")
    common(suite_parser)
    suite_parser.add_argument("--name", required=True,
                              choices=["stage1", "stage1-rounds", "stage2"])
    suite_parser.add_argument("--kill-rss-mb", type=float, default=3200.0)
    suite_parser.add_argument("--timeout-s", type=float, default=3600.0)
    suite_parser.add_argument("--max-spend-usd", type=float, default=2.0)

    micro = subs.add_parser("micro")
    common(micro)
    micro.add_argument("--name", required=True,
                       choices=["quadratic", "persona-memory", "components"])
    micro.add_argument("--sizes", type=int, nargs="*",
                       default=[1000, 2000, 4000, 8000, 16000])
    micro.add_argument("--count", type=int, default=5000)
    micro.add_argument("--rounds", type=int, default=1)

    args = parser.parse_args()

    if args.command == "point":
        result = run_point(args)
        print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
        return 0 if result.get("status") in ("succeeded", None) else 1

    if args.command == "suite":
        suite(args)
        return 0

    if args.command == "micro":
        if args.name == "quadratic":
            result = {"name": "quadratic", **micro_quadratic(args)}
        elif args.name == "persona-memory":
            result = {"name": "persona-memory", **micro_persona_memory(args)}
        else:
            result = {"name": "components", **micro_components(args)}
        out = Path(args.out) if args.out else RESULTS_DIR / f"micro_{args.name}.json"
        write_json_atomic(out, result)
        print(json.dumps(result, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
