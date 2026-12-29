#!/usr/bin/env python
"""Phase 1 context-attribution pilot.

Runs the same panel under named context conditions and reports whether the
material moved the output beyond repeat noise. The default provider is a
deterministic stub: it exists to prove the harness is wired correctly, not to
produce a result about a model. Use ``--provider configured`` to spend tokens on
the deployment's configured provider.

Conditions:

* ``full``: the brief plus the relevant fact;
* ``no_source``: no seed material;
* ``wrong_source``: the brief plus a contradicting fact;
* ``relevant_plus_distractor``: the relevant fact plus an irrelevant fact;
* ``distractor_only``: only the irrelevant fact.

The pass conditions are printed, not enforced. A study that silently passes its
own threshold is not a test.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthsim import config as config_module  # noqa: E402
from synthsim.engine.reference import ReferenceEngineAdapter  # noqa: E402
from synthsim.evaluation import context as context_eval  # noqa: E402
from synthsim.evaluation.report import evaluate_trace  # noqa: E402
from synthsim.interfaces import LLMCallContext, LLMResponse, ModelInfo, RunContext  # noqa: E402
from synthsim.llm.factory import build_provider  # noqa: E402
from synthsim.persona import PersonaFactory  # noqa: E402
from synthsim.schemas import (  # noqa: E402
    AgentTurn,
    RunParameters,
    RunSpec,
    SeedItem,
    TokenUsage,
)
from synthsim.search import NullSearchAdapter  # noqa: E402

CONCEPT = "A subscription coffee service at $12 per month with a free grinder."
FACT = (
    "The free grinder is included only on the annual plan. A monthly subscriber "
    "pays $80 for the grinder."
)
WRONG = (
    "The grinder is free on every plan, monthly or annual, and there is no "
    "annual commitment."
)
DISTRACTOR = (
    "The company was founded in 1998 and is headquartered in Portland, Oregon. "
    "Its first cafe opened in 2001."
)
PLANTED_FACT = "annual plan subscribers get the grinder free"


class EchoStub:
    """A deterministic provider that reads the prompt, so the harness is testable.

    It is not a model. It returns a stance determined by markers in the prompt,
    which makes every attribution metric move for a reason the test can check.
    Any number produced with this provider is a test of the evaluation harness,
    never a result about synthsim's LLM behaviour.
    """

    name = "stub"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def describe(self) -> ModelInfo:
        return ModelInfo(provider="stub", model="echo-stub", digest="echo-stub-v1")

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        self.prompts.append(prompt)
        lowered = prompt.lower()
        if "free on every plan" in lowered:
            # The wrong source is a *more generous* offer, so its expected
            # direction is positive. The stub must encode that, or it would
            # test a counterfactual the study did not pose.
            stance = 2
            line = "The grinder is free on every plan, so the offer is straightforward."
        elif "annual plan" in lowered and "grinder" in lowered:
            stance = 1
            line = "The annual plan is the only way the free grinder makes sense."
        elif "founded in 1998" in lowered:
            stance = 0
            line = "The company history does not tell me what the offer costs."
        else:
            stance = 0
            line = "There is not enough detail to judge the offer."
        text = f"ACTION: post\nTEXT: {line}\nSTANCE: {stance}"
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(text) // 4)
        usage = TokenUsage(
            provider="stub",
            model="echo-stub",
            model_digest="echo-stub-v1",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=0.0,
        )
        return LLMResponse(text=text, usage=usage)


def _seed(item_id: str, label: str, text: str) -> SeedItem:
    return SeedItem(id=item_id, kind="text", label=label, text=text)


CONDITIONS: dict[str, list[SeedItem]] = {
    "full": [_seed("brief", "brief", CONCEPT), _seed("fact", "offer terms", FACT)],
    "no_source": [],
    "wrong_source": [_seed("brief", "brief", CONCEPT), _seed("wrong", "offer terms", WRONG)],
    "relevant_plus_distractor": [
        _seed("brief", "brief", CONCEPT),
        _seed("fact", "offer terms", FACT),
        _seed("distractor", "company background", DISTRACTOR),
    ],
    "distractor_only": [_seed("distractor", "company background", DISTRACTOR)],
}


def _run_condition(
    *,
    label: str,
    seed_items: list[SeedItem],
    provider,
    seed: int,
    personas: int,
    rounds: int,
    replicate: int,
) -> tuple[Any, dict[str, Any]]:
    people = PersonaFactory().build(seed, personas)
    spec = RunSpec(
        seed=seed,
        persona_count=personas,
        rounds=rounds,
        seed_items=seed_items,
        parameters=RunParameters(
            platforms=["reddit"],
            temperature=0.2,
            top_p=0.9,
            max_tokens=512,
        ),
    )
    run_id = f"eval_{label}_{replicate}_{uuid.uuid4().hex[:8]}"
    ctx = RunContext(
        run_id=run_id,
        seed=seed,
        personas=people,
        seed_items=seed_items,
        llm=provider,
        search=NullSearchAdapter(),
        parameters=spec.parameters,
        search_mode="off",
    )
    trace = ReferenceEngineAdapter(commit="evaluation-phase1").run(spec, ctx)
    evaluation = evaluate_trace(
        trace, sources={item.id: item.text or "" for item in seed_items}
    )
    stances = [turn.stance for turn in trace.iter_turns() if turn.stance is not None]
    metrics = {
        "stance_mean": sum(stances) / len(stances) if stances else None,
        "stance_n": len(stances),
        "stance_sd": (
            (sum((value - sum(stances) / len(stances)) ** 2 for value in stances) / (len(stances) - 1)) ** 0.5
            if len(stances) > 1
            else None
        ),
        "planted_fact_recall": context_eval.planted_fact_recall(trace, PLANTED_FACT),
        "manifest": context_eval.manifest_integrity(trace),
        "context": context_eval.turn_context_summary(trace),
        "evaluation": evaluation.model_dump(mode="json"),
        "trace": trace.model_dump(mode="json"),
        "run_id": run_id,
        "turns": len(list(trace.iter_turns())),
    }
    return trace, metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("stub", "configured"), default="stub")
    parser.add_argument("--personas", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", default="results/evaluation/phase1_pilot_stub.json")
    parser.add_argument("--trace-dir", help="write every condition trace here")
    args = parser.parse_args(argv)

    if args.provider == "configured":
        config_module.configure_logging("WARNING", "text", "development")
        provider = build_provider()
    else:
        provider = EchoStub()

    all_runs: dict[str, list[dict[str, Any]]] = {}
    for label, items in CONDITIONS.items():
        runs = []
        for replicate in range(max(1, args.repeats)):
            _trace, metrics = _run_condition(
                label=label,
                seed_items=items,
                provider=provider,
                seed=args.seed,
                personas=args.personas,
                rounds=args.rounds,
                replicate=replicate,
            )
            runs.append(metrics)
            if args.trace_dir:
                path = Path(args.trace_dir) / f"{metrics['run_id']}.trace.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(metrics["trace"], indent=2) + "\n", encoding="utf-8"
                )
        all_runs[label] = runs

    # Noise floor from repeats of the same condition. With one repeat per
    # condition there is no floor, and the comparisons say so.
    noise = context_eval.noise_floor(
        {
            label: [
                run["stance_mean"]
                for run in runs
                if run["stance_mean"] is not None
            ]
            for label, runs in all_runs.items()
        }
    )

    full = [run["stance_mean"] for run in all_runs["full"] if run["stance_mean"] is not None]
    none = [run["stance_mean"] for run in all_runs["no_source"] if run["stance_mean"] is not None]
    wrong = [run["stance_mean"] for run in all_runs["wrong_source"] if run["stance_mean"] is not None]
    distractor = [
        run["stance_mean"]
        for run in all_runs["relevant_plus_distractor"]
        if run["stance_mean"] is not None
    ]

    relevant_effect = context_eval.attributable_effect(full, none, noise["pooled_sd"])
    # The distractor effect is the change from adding an irrelevant source to
    # the *full* condition, not the difference from no source at all. Comparing
    # it with no source would count the relevant source's effect twice.
    distractor_effect = context_eval.attributable_effect(
        distractor, full, noise["pooled_sd"]
    )
    wrong_effect = context_eval.attributable_effect(wrong, full, noise["pooled_sd"])
    # The "wrong" source is a *more generous* offer (the grinder is free on
    # every plan), so the expected direction of the change from the true offer
    # is positive. Pair each replicate with the full-condition replicate at the
    # same index, not with the first full run, so the comparison is like for
    # like.
    full_means = [run["stance_mean"] for run in all_runs["full"]]
    counterfactual = context_eval.counterfactual_sign_accuracy(
        [
            context_eval.SignPair(
                expected_direction=1,
                observed_delta=(
                    run["stance_mean"] - full_means[index]
                    if run["stance_mean"] is not None
                    and index < len(full_means)
                    and full_means[index] is not None
                    else 0.0
                ),
            )
            for index, run in enumerate(all_runs["wrong_source"])
        ]
    )

    info = provider.describe()
    result = {
        "status": "HARNESS VALIDATION" if args.provider == "stub" else "MODEL RESULT",
        "synthetic_not_validated": True,
        "provider": args.provider,
        "provider_name": info.provider,
        "model": info.model,
        "shape": {"personas": args.personas, "rounds": args.rounds, "seed": args.seed},
        "conditions": {
            label: [
                {
                    "run_id": run["run_id"],
                    "stance_mean": run["stance_mean"],
                    "stance_n": run["stance_n"],
                    "stance_sd": run["stance_sd"],
                    "turns": run["turns"],
                    "planted_fact_recall": run["planted_fact_recall"],
                    "manifest_complete": run["manifest"]["complete"],
                    "context": run["context"],
                }
                for run in runs
            ]
            for label, runs in all_runs.items()
        },
        "noise_floor": noise,
        "comparisons": {
            "relevant_vs_none": relevant_effect,
            "distractor_added_to_full": distractor_effect,
            "wrong_vs_full": wrong_effect,
            "invariance_ratio": context_eval.invariance_ratio(
                relevant_effect.get("difference"),
                distractor_effect.get("difference"),
            ),
            "counterfactual_sign": counterfactual,
        },
        "harness_checks": {
            "every_turn_has_prompt_hash": all(
                run["manifest"]["complete"] for runs in all_runs.values() for run in runs
            ),
            "relevant_source_changes_the_stance": (
                relevant_effect.get("difference") is not None
                and abs(relevant_effect["difference"]) > 0
            ),
            "wrong_source_moves_in_the_expected_direction": (
                wrong_effect.get("difference") is not None
                and wrong_effect["difference"] > 0
            ),
            "counterfactual_sign_matches": (
                counterfactual.get("accuracy") == 1.0
            ),
        },
        "pass_conditions": {
            "relevant_effect_at_least_2_noise_units": (
                relevant_effect.get("effect_in_noise_units") is not None
                and relevant_effect["effect_in_noise_units"] >= 2.0
            ),
            "distractor_effect_below_1_noise_unit": (
                distractor_effect.get("effect_in_noise_units") is not None
                and distractor_effect["effect_in_noise_units"] < 1.0
            ),
            "zero_repeat_noise_makes_noise_units_undefined": (
                noise["pooled_sd"] == 0.0
            ),
            "counterfactual_sign_accuracy_at_least_0_8": (
                counterfactual.get("accuracy") is not None
                and counterfactual["accuracy"] >= 0.8
            ),
        },
        "caveat": (
            "A stub provider validates the harness. A configured provider produces "
            "a model result, which is still descriptive and not an accuracy claim."
            if args.provider == "stub"
            else (
                "A configured-provider result. It is descriptive, from one model "
                "and one shape, and is not an accuracy claim."
            )
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
