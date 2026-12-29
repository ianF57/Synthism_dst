#!/usr/bin/env python
"""Phase 2 board-dynamics pilot.

Runs a small panel across all seven named boards and computes the social
metrics. The default provider is a deterministic stub whose choices vary by
board: it exists to exercise the metrics, not to model a platform. Use
``--provider configured`` to spend tokens on the configured provider.

A stub result is labelled ``HARNESS VALIDATION``. It says nothing about how a
real model or a real platform behaves.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim import config as config_module  # noqa: E402
from synthsim.engine.boards import PLATFORMS, PRIMARY_PLATFORMS  # noqa: E402
from synthsim.engine.reference import ReferenceEngineAdapter  # noqa: E402
from synthsim.evaluation import dynamics  # noqa: E402
from synthsim.evaluation.report import evaluate_trace  # noqa: E402
from synthsim.interfaces import LLMCallContext, LLMResponse, ModelInfo, RunContext  # noqa: E402
from synthsim.llm.factory import build_provider  # noqa: E402
from synthsim.persona import PersonaFactory  # noqa: E402
from synthsim.schemas import RunParameters, RunSpec, SeedItem, TokenUsage  # noqa: E402
from synthsim.search import NullSearchAdapter  # noqa: E402

BOARD_STANCE = {
    "linkedin": 1,
    "x": 0,
    "instagram": 2,
    "tiktok": 2,
    "youtube": 1,
    "reddit": -1,
    "facebook": 0,
}


class BoardEchoStub:
    """Deterministic provider that varies by board and reacts to visible score."""

    name = "stub"

    def describe(self) -> ModelInfo:
        return ModelInfo(provider="stub", model="board-echo", digest="board-echo-v1")

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        # Match the board from the prompt's own sentence. Substring matching
        # on the key is wrong: "x" occurs inside "synthetic", so every prompt
        # would be classified as X.
        match = re.search(r"You are posting to ([^.]+)\.", prompt)
        display = match.group(1).strip() if match else ""
        board = next(
            (
                key
                for key, profile in PLATFORMS.items()
                if profile.display_name == display
            ),
            "linkedin",
        )
        stance = BOARD_STANCE.get(board, 0)
        score = re.search(r"visible score is ([+-]\d+)", prompt)
        if score is None:
            action = "post"
        else:
            observed = int(score.group(1))
            if observed > 0:
                action = "like"
                stance = min(2, stance + 1)
            elif observed < 0:
                action = "reply"
                stance = max(-2, stance - 1)
            else:
                action = "reply"
        word = {-2: "very weak", -1: "weak", 0: "ordinary", 1: "strong", 2: "very strong"}[stance]
        text = (
            f"ACTION: {action}\n"
            f"TEXT: On {board}, the offer reads like a {word} proposition.\n"
            f"STANCE: {stance}"
        )
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(text) // 4)
        usage = TokenUsage(
            provider="stub",
            model="board-echo",
            model_digest="board-echo-v1",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=0.0,
        )
        return LLMResponse(text=text, usage=usage)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("stub", "configured"), default="stub")
    parser.add_argument("--personas", type=int, default=28)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--out", default="results/evaluation/phase2_boards.json")
    parser.add_argument("--trace-out", default="results/evaluation/traces/phase2_boards.trace.json")
    args = parser.parse_args(argv)

    provider = build_provider() if args.provider == "configured" else BoardEchoStub()
    source = SeedItem(
        id="brief",
        kind="text",
        label="brief",
        text="A subscription coffee service at $12 per month with a free grinder.",
    )
    people = PersonaFactory().build(args.seed, args.personas)
    spec = RunSpec(
        seed=args.seed,
        persona_count=args.personas,
        rounds=args.rounds,
        seed_items=[source],
        parameters=RunParameters(
            platforms=list(PRIMARY_PLATFORMS),
            temperature=0.2,
            top_p=0.9,
            max_tokens=512,
        ),
    )
    ctx = RunContext(
        run_id=f"eval_boards_{uuid.uuid4().hex[:8]}",
        seed=args.seed,
        personas=people,
        seed_items=[source],
        llm=provider,
        search=NullSearchAdapter(),
        parameters=spec.parameters,
        search_mode="off",
    )
    trace = ReferenceEngineAdapter(commit="evaluation-phase2").run(spec, ctx)
    evaluation = evaluate_trace(
        trace, sources={source.id: source.text or ""}
    )
    info = provider.describe()
    result = {
        "status": "HARNESS VALIDATION" if args.provider == "stub" else "MODEL RESULT",
        "synthetic_not_validated": True,
        "provider": args.provider,
        "provider_name": info.provider,
        "model": info.model,
        "shape": {"personas": args.personas, "rounds": args.rounds, "seed": args.seed},
        "run_id": trace.run_id,
        "social": dynamics.social_report(trace),
        "evaluation": evaluation.model_dump(mode="json"),
        "caveat": (
            "A stub validates the metrics. A configured provider produces a model "
            "result, which remains descriptive and is not a platform measurement."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    trace_out = Path(args.trace_out)
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    trace_out.write_text(
        json.dumps(trace.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["social"]["boards"], indent=2))
    print(f"wrote {out} and {trace_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
