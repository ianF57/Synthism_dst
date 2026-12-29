#!/usr/bin/env python
"""Run the POC: N same-seed runs, unattended, saving every artefact.

Configuration per the POC spec (overridable by flag):

  50 personas, 5 rounds, one seed item, Ollama, search off, 3 runs, one seed.

What it does
------------
1. Checks the LLM backend is reachable *before* starting, so it fails fast
   rather than 40 minutes in.
2. Creates and executes each run through ``RunService`` — the same code path
   the API and the worker use.
3. Saves per run: ``trace.json``, ``report.json``, ``report.md``, ``cost.json``,
   ``run.json``.
4. Measures same-seed similarity across the runs (see ``compare_runs.py`` for
   the metric definitions) and writes ``results/poc/summary.json``.

The similarity metric and its threshold are stated in ``docs/poc_results.md``.

Usage:
  python scripts/run_poc.py --runs 3 --personas 50 --rounds 5 --seed 20261013
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))  # so `scripts.compare_runs` is importable

from synthsim import config as config_module  # noqa: E402
from synthsim import db as db_module  # noqa: E402
from synthsim.llm import build_provider  # noqa: E402
from synthsim.service import RunService  # noqa: E402
from scripts.compare_runs import compare, flatten, load_trace  # noqa: E402

POC_DIR = REPO / "results" / "poc"
RUNS_DIR = POC_DIR / "runs"


def preflight(settings) -> tuple[bool, str]:
    """Verify the configured LLM backend answers before we commit to a long run."""
    provider = build_provider(settings)
    health = provider.health()
    if not health.get("ok"):
        return False, f"provider {provider.name} not reachable: {health}"
    info = provider.describe()
    if provider.name == "ollama" and not info.digest:
        return False, (
            f"ollama model {info.model!r} is not available at "
            f"{settings.ollama_base_url} (no digest in /api/tags). "
            f"Pull it first: ollama pull {info.model}"
        )
    return True, f"{provider.name}/{info.model} digest={info.digest}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--personas", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--seed-fixture", default="data/fixtures/seed_poc.json")
    parser.add_argument("--database-url", default=None,
                        help="defaults to $DATABASE_URL, else a SQLite file under results/poc/")
    parser.add_argument("--label", default="poc")
    args = parser.parse_args()

    config_module.configure_logging()
    settings = config_module.get_settings()

    database_url = args.database_url or settings.database_url
    using_sqlite = database_url.startswith("sqlite")

    print("=" * 72)
    print("synthsim POC run")
    print("=" * 72)
    print(f"  engine        : {settings.engine}")
    print(f"  provider      : {settings.llm_provider}")
    print(f"  search mode   : {settings.search_mode}")
    print(f"  personas      : {args.personas}")
    print(f"  rounds        : {args.rounds}")
    print(f"  seed          : {args.seed}")
    print(f"  runs          : {args.runs}")
    print(f"  database      : {database_url.split('://')[0]}"
          f"{' (SQLite — PostgreSQL unavailable on this host)' if using_sqlite else ''}")
    print(f"  price table   : {'set' if settings.has_price_table else 'UNSET (cost will be null)'}")
    print("")

    ok, detail = preflight(settings)
    print(f"  preflight     : {'OK' if ok else 'FAILED'} — {detail}")
    if not ok:
        print("\nAborting before starting a long run.")
        return 2

    db_module.init_engine(database_url)
    db_module.create_all()

    service = RunService(settings)
    seed_payload = json.loads((REPO / args.seed_fixture).read_text(encoding="utf-8"))

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for index in range(1, args.runs + 1):
        print(f"\n--- run {index}/{args.runs} ---")
        spec = service.create_payload_to_spec(
            {
                "seed": args.seed,
                "persona_count": args.personas,
                "rounds": args.rounds,
                "label": f"{args.label}-{index}",
                "seeds": seed_payload,
            }
        )

        started = time.time()
        run_id = None
        with db_module.session_scope() as session:
            created = service.create(session, spec)
            run_id = created.run_id
        print(f"  run_id        : {run_id}")

        status = "failed"
        with db_module.session_scope() as session:
            try:
                service.execute(session, run_id)
                status = "succeeded"
            except Exception as exc:  # noqa: BLE001
                print(f"  FAILED        : {type(exc).__name__}: {exc}")
                status = "failed"

        elapsed = time.time() - started

        with db_module.session_scope() as session:
            run = service.get(session, run_id)
            record = service.to_record(run).model_dump(mode="json")
            trace = service.get_trace(session, run_id)
            report = service.get_report(session, run_id)
            markdown = service.get_report_markdown(session, run_id)
            cost = service.get_cost(session, run_id)

        out = RUNS_DIR / run_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        (out / "cost.json").write_text(json.dumps(cost, indent=2, default=str), encoding="utf-8")
        if trace is not None:
            (out / "trace.json").write_text(
                json.dumps(trace.model_dump(mode="json"), indent=2), encoding="utf-8"
            )
        if report is not None:
            (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if markdown:
            (out / "report.md").write_text(markdown, encoding="utf-8")

        record["wall_seconds"] = round(elapsed, 2)
        records.append(record)

        totals = record["token_totals"]
        print(f"  status        : {status}")
        print(f"  wall time     : {elapsed:.1f}s")
        print(f"  llm calls     : {totals['calls']}")
        print(f"  total tokens  : {totals['total_tokens']:,}")
        print(f"  agent turns   : {cost['totals']['agent_turns']}")
        print(f"  tok/agent-turn: {cost['totals']['tokens_per_agent_turn']}")
        print(f"  saved         : {out}")

    # ---------------------------------------------------------------- similarity
    print("\n" + "=" * 72)
    print("same-seed similarity")
    print("=" * 72)

    saved = sorted(p for p in RUNS_DIR.glob("run_*") if (p / "trace.json").exists())
    pairwise = []
    for i, a in enumerate(saved):
        for b in saved[i + 1 :]:
            ta, tb = load_trace(a), load_trace(b)
            result = compare(ta, tb)
            result["pair"] = [a.name, b.name]
            pairwise.append(result)

    def agg(key: str) -> float:
        vals = [p[key] for p in pairwise if key in p]
        return sum(vals) / len(vals) if vals else 0.0

    similarity = {
        "method": {
            "structural_identity": "fraction of (round,turn) slots agreeing on (agent_id, action)",
            "exact_content_identity": "fraction of slots with byte-identical content",
            "mean_token_jaccard": "mean Jaccard over stopword-stripped token sets per slot",
            "mean_edit_similarity": "mean 1 - levenshtein/max_len over normalised content",
        },
        "thresholds": {
            "structural_identity": 1.0,
            "mean_token_jaccard": 0.85,
            "rationale": (
                "structural identity must be exact (no RNG in the engine); "
                "content Jaccard >= 0.85 indicates the model reproduced its own "
                "output under a fixed sampling seed"
            ),
        },
        "run_count": len(saved),
        "pairs": len(pairwise),
        "mean_structural_identity": agg("structural_identity"),
        "mean_exact_content_identity": agg("exact_content_identity"),
        "mean_token_jaccard": agg("mean_token_jaccard"),
        "min_token_jaccard": min((p["mean_token_jaccard"] for p in pairwise), default=0.0),
        "mean_edit_similarity": agg("mean_edit_similarity"),
        "pairwise": pairwise,
    }

    print(f"  pairs                          : {similarity['pairs']}")
    print(f"  structural identity            : {similarity['mean_structural_identity']:.4f} "
          f"(threshold {similarity['thresholds']['structural_identity']})")
    print(f"  exact content identity         : {similarity['mean_exact_content_identity']:.4f}")
    print(f"  mean token Jaccard             : {similarity['mean_token_jaccard']:.4f} "
          f"(threshold {similarity['thresholds']['mean_token_jaccard']})")
    print(f"  mean edit similarity           : {similarity['mean_edit_similarity']:.4f}")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "engine": settings.engine,
            "provider": settings.llm_provider,
            "model": settings.ollama_model if settings.llm_provider == "ollama"
                     else settings.openai_model,
            "search_mode": settings.search_mode,
            "personas": args.personas,
            "rounds": args.rounds,
            "seed": args.seed,
            "runs": args.runs,
            "database_url_scheme": database_url.split("://")[0],
            "price_table_set": settings.has_price_table,
        },
        "runs": records,
        "similarity": similarity,
    }
    (POC_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nwrote {POC_DIR / 'summary.json'}")

    failed = [r for r in records if r["status"] != "succeeded"]
    print(f"\n{len(records) - len(failed)}/{len(records)} runs succeeded")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
