#!/usr/bin/env python
"""Evaluate a stored run or a saved trace.

Examples:

    # a run in the configured database
    python scripts/evaluate.py --run-id run_...

    # a saved POC trace, with its report and a source-text JSON map
    python scripts/evaluate.py --trace results/poc/runs/run_x/trace.json \
        --report results/poc/runs/run_x/report.json \
        --sources my_sources.json --table

    # evaluate and persist the metrics under an existing study
    python scripts/evaluate.py --run-id run_... --study-id eval_...

The output is descriptive. Every metric carries its sample size and caveat; no
result is an accuracy claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim import config as config_module  # noqa: E402
from synthsim import db as db_module  # noqa: E402
from synthsim.evaluation.report import evaluate_trace, metric_table  # noqa: E402
from synthsim.evaluation.store import EvaluationStore  # noqa: E402
from synthsim.schemas import SeedItem, Trace  # noqa: E402
from synthsim.service import RunService  # noqa: E402


def _sources_from_run(run) -> dict[str, str]:
    spec = run.spec if isinstance(run.spec, dict) else {}
    sources: dict[str, str] = {}
    for raw in spec.get("seed_items") or []:
        try:
            item = SeedItem(**raw)
        except (TypeError, ValueError):
            continue
        if item.text:
            sources[item.id] = item.text
        elif item.structured:
            sources[item.id] = ", ".join(
                f"{key}: {value}" for key, value in sorted(item.structured.items())
            )
    return sources


def _load_json(path: str | None) -> dict | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _from_database(run_id: str):
    config_module.configure_logging("WARNING", "text", "development")
    db_module.init_engine()
    with db_module.session_scope() as session:
        run = RunService.get(session, run_id)
        if run is None:
            raise SystemExit(f"unknown run {run_id}")
        trace = RunService.get_trace(session, run_id)
        if trace is None:
            raise SystemExit(f"run {run_id} has no stored trace")
        report = RunService.get_report(session, run_id)
        sources = _sources_from_run(run)
        return trace, report, sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="evaluate this run from the database")
    parser.add_argument("--trace", help="evaluate this saved trace JSON")
    parser.add_argument("--report", help="report JSON for claim-support metrics")
    parser.add_argument(
        "--sources",
        help="JSON object mapping seed item id to full source text",
    )
    parser.add_argument("--planted-fact", help="fact to check for recall")
    parser.add_argument(
        "--reference",
        help="JSON reference distributions for a fidelity comparison",
    )
    parser.add_argument("--study-id", help="persist the metrics under this study")
    parser.add_argument("--condition-id", help="condition to attach the metrics to")
    parser.add_argument("--out", help="write the evaluation JSON here")
    parser.add_argument(
        "--table", action="store_true", help="print a compact metric table"
    )
    parser.add_argument(
        "--compare-to",
        help="a second trace JSON; report repeat reliability against it",
    )
    args = parser.parse_args(argv)

    if bool(args.run_id) == bool(args.trace):
        parser.error("pass exactly one of --run-id or --trace")

    sources: dict[str, str] = {}
    report: dict | None = None
    if args.run_id:
        trace, report, sources = _from_database(args.run_id)
    else:
        raw = json.loads(Path(args.trace).read_text(encoding="utf-8"))
        trace = Trace(**raw)
        report = _load_json(args.report)
        sources = {
            str(key): str(value)
            for key, value in (_load_json(args.sources) or {}).items()
        }

    reference = _load_json(args.reference)
    evaluation = evaluate_trace(
        trace,
        report=report,
        sources=sources,
        reference=reference,
        planted_fact=args.planted_fact,
    )

    if args.compare_to:
        from synthsim.evaluation.reliability import repeated_trace_reliability

        other = Trace(
            **json.loads(Path(args.compare_to).read_text(encoding="utf-8"))
        )
        reliability = repeated_trace_reliability([trace, other])
        evaluation.provenance["repeat_reliability"] = reliability

    if args.study_id:
        db_module.init_engine()
        with db_module.session_scope() as session:
            if EvaluationStore.get_study(session, args.study_id) is None:
                raise SystemExit(f"unknown study {args.study_id}")
            EvaluationStore.record_report(
                session,
                args.study_id,
                evaluation,
                condition_id=args.condition_id,
            )

    payload = evaluation.model_dump(mode="json")
    if args.out:
        Path(args.out).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.out}")

    if args.table:
        rows = metric_table(evaluation)
        width = max((len(row["metric"]) for row in rows), default=5)
        for row in rows:
            value = "—" if row["value"] is None else f"{row['value']:.6g}"
            interval = ""
            if row["ci_low"] is not None and row["ci_high"] is not None:
                interval = f" [{row['ci_low']:.4g}, {row['ci_high']:.4g}]"
            print(
                f"{row['metric']:<{width}}  {value:>12}{interval}  "
                f"n={row['n']}  {row['source']}"
            )
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
