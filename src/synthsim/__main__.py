"""Command-line interface for SynthSim (``python -m synthsim`` / ``synthsim``).

Provides reproducible local commands without requiring an HTTP server or
external database:

* ``synthsim info`` — display active configuration (secrets redacted) and version
* ``synthsim run`` — execute a simulation run against a configured provider or deterministic offline stub
* ``synthsim evaluate`` — compute provenance, context, and board-dynamics metrics on a saved trace JSON
* ``synthsim compare`` — compute pairwise structural/lexical similarity across saved traces
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import SYNTHETIC_NOT_VALIDATED, __version__
from . import config as config_module
from . import db as db_module
from .engine.reference import ReferenceEngineAdapter, content_similarity
from .evaluation.report import evaluate_trace, metric_table
from .interfaces import LLMCallContext, LLMResponse, ModelInfo, RunContext
from .ledger import AccountingLLMProvider, TokenLedger
from .llm.factory import build_provider
from .persona import DEFAULT_SEGMENTS, PersonaFactory
from .report import ReportBuilder
from .schemas import RunParameters, RunSpec, SeedItem, TokenUsage, Trace
from .search import NullSearchAdapter
from .tokenize import mean, normalized_edit_similarity


class _OfflineStubProvider:
    """Deterministic zero-network provider for offline smoke checks and tests."""

    name = "stub"

    def __init__(self, model: str = "stub-deterministic") -> None:
        self.model = model

    def describe(self) -> ModelInfo:
        return ModelInfo(provider=self.name, model=self.model, digest="stub-v1")

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        seed = int(params.extra.get("seed", 0))
        flavour = ["useful", "expensive", "good value", "unclear", "solid"][seed % 5]
        stance = [-2, -1, 0, 1, 2][seed % 5]
        text = (
            f"ACTION: post\n"
            f"TEXT: This concept looks {flavour} given the supplied brief.\n"
            f"STANCE: {stance:+d}"
        )
        pt = max(1, len(prompt) // 4)
        ct = max(1, len(text) // 4)
        return LLMResponse(
            text=text,
            usage=TokenUsage(
                provider=self.name,
                model=self.model,
                model_digest="stub-v1",
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                latency_ms=0.1,
                cost_usd=None,
            ),
        )


def _cmd_info(_args: argparse.Namespace) -> int:
    settings = config_module.get_settings()
    payload = {
        "package": "synthsim",
        "version": __version__,
        "synthetic_not_validated": SYNTHETIC_NOT_VALIDATED,
        "config": config_module.redacted(settings),
        "config_hash": config_module.compute_config_hash(settings),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    settings = config_module.get_settings()
    config_module.configure_logging(settings.log_level, settings.log_format)

    if args.brief_file:
        brief_text = Path(args.brief_file).read_text(encoding="utf-8")
    else:
        brief_text = args.brief

    spec = RunSpec(
        seed=args.seed,
        persona_count=args.personas,
        rounds=args.rounds,
        segments=list(DEFAULT_SEGMENTS),
        seed_items=[SeedItem(id="seed_0", kind="text", label="brief", text=brief_text)],
        parameters=RunParameters(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            boards=args.boards or None,
        ),
        search_mode="off",
        label=args.label,
    )

    if args.provider == "stub":
        base_provider = _OfflineStubProvider()
    else:
        base_provider = build_provider(settings)

    run_id = f"cli_seed{args.seed}_{args.personas}x{args.rounds}"
    ledger = TokenLedger(run_id)
    provider = AccountingLLMProvider(base_provider, ledger)
    personas = PersonaFactory(spec.segments).build(spec.seed, spec.persona_count)
    engine = ReferenceEngineAdapter()
    ctx = RunContext(
        run_id=run_id,
        seed=spec.seed,
        personas=personas,
        seed_items=spec.seed_items,
        llm=provider,
        search=NullSearchAdapter(),
        parameters=spec.parameters,
        search_mode="off",
    )
    trace = engine.run(spec, ctx)
    builder = ReportBuilder(settings)
    report = builder.build(
        trace, token_totals=ledger.totals(), cost_usd=ledger.totals().cost_usd
    )

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "trace.json").write_text(
            trace.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_dir / "report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_dir / "report.md").write_text(
            builder.to_markdown(report), encoding="utf-8"
        )
        print(f"Wrote trace.json, report.json, and report.md to {out_dir}")
    else:
        print(builder.to_markdown(report))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    trace_data = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    trace = Trace(**trace_data)
    report_data = (
        json.loads(Path(args.report).read_text(encoding="utf-8"))
        if args.report
        else None
    )
    ev = evaluate_trace(trace, report=report_data)
    if args.json:
        print(json.dumps(ev.model_dump(mode="json"), indent=2))
    else:
        print(metric_table(ev))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    traces = [
        Trace(**json.loads(Path(p).read_text(encoding="utf-8"))) for p in args.traces
    ]
    if len(traces) < 2:
        print("compare requires at least 2 trace files", file=sys.stderr)
        return 2

    pairs = []
    for i in range(len(traces)):
        for j in range(i + 1, len(traces)):
            slots_a = {(t.round, t.turn): t for t in traces[i].iter_turns()}
            slots_b = {(t.round, t.turn): t for t in traces[j].iter_turns()}
            shared = sorted(set(slots_a) & set(slots_b))
            n = len(shared)
            agent_matches = sum(
                1 for k in shared if slots_a[k].agent_id == slots_b[k].agent_id
            )
            action_matches = sum(
                1 for k in shared if slots_a[k].action == slots_b[k].action
            )
            struct_matches = sum(
                1
                for k in shared
                if slots_a[k].agent_id == slots_b[k].agent_id
                and slots_a[k].action == slots_b[k].action
            )
            exact_matches = sum(
                1 for k in shared if slots_a[k].content == slots_b[k].content
            )
            jaccards = [
                content_similarity(slots_a[k].content, slots_b[k].content)
                for k in shared
            ]
            edits = [
                normalized_edit_similarity(slots_a[k].content, slots_b[k].content)
                for k in shared
            ]
            pairs.append(
                {
                    "a": Path(args.traces[i]).name,
                    "b": Path(args.traces[j]).name,
                    "slots": n,
                    "agent_identity": round(agent_matches / n, 4) if n else 0.0,
                    "action_identity": round(action_matches / n, 4) if n else 0.0,
                    "structural_identity": round(struct_matches / n, 4) if n else 0.0,
                    "exact_content_identity": round(exact_matches / n, 4) if n else 0.0,
                    "mean_token_jaccard": round(mean(jaccards), 4) if jaccards else 0.0,
                    "mean_edit_similarity": round(mean(edits), 4) if edits else 0.0,
                }
            )
    print(json.dumps({"pairs": pairs}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synthsim",
        description="SynthSim multi-agent simulation & evaluation research CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version and redacted active config")
    p_info.set_defaults(func=_cmd_info)

    p_run = sub.add_parser("run", help="Run a local simulation and build a cited report")
    p_run.add_argument("--brief", default="A subscription coffee service at $12/month.")
    p_run.add_argument("--brief-file", help="Path to a text file containing the brief")
    p_run.add_argument("--seed", type=int, default=4242)
    p_run.add_argument("--personas", type=int, default=12)
    p_run.add_argument("--rounds", type=int, default=3)
    p_run.add_argument("--temperature", type=float, default=0.8)
    p_run.add_argument("--max-tokens", type=int, default=256)
    p_run.add_argument("--boards", nargs="*", help="Optional message-board names")
    p_run.add_argument(
        "--provider",
        choices=("stub", "configured"),
        default="stub",
        help="LLM backend: deterministic offline stub (default) or configured provider",
    )
    p_run.add_argument("--label", help="Optional human-readable label")
    p_run.add_argument("--out-dir", help="Write trace.json, report.json, report.md here")
    p_run.set_defaults(func=_cmd_run)

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved trace JSON file")
    p_eval.add_argument("--trace", required=True, help="Path to trace.json")
    p_eval.add_argument("--report", help="Optional path to report.json")
    p_eval.add_argument("--json", action="store_true", help="Output JSON instead of table")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_cmp = sub.add_parser(
        "compare", help="Compute pairwise structural and lexical similarity across traces"
    )
    p_cmp.add_argument("traces", nargs="+", help="Paths to two or more trace.json files")
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    rc = args.func(args)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
