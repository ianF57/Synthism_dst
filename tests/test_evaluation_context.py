"""Context-attribution metrics: repeat noise, counterfactuals and provenance."""

from __future__ import annotations

import hashlib

import pytest

from synthsim.evaluation import context
from synthsim.schemas import AgentTurn, EngineInfo, Round, SourceSpan, Trace


def span(source_id: str, text: str) -> SourceSpan:
    return SourceSpan(
        source_id=source_id,
        kind="text",
        start=0,
        end=len(text),
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        chars=len(text),
    )


def turn(
    round_index: int,
    index: int,
    content: str,
    *,
    stance: int | None = None,
    sources: list[str] | None = None,
    spans: list[SourceSpan] | None = None,
    prompt_hash: str | None = None,
    tokens: int = 100,
) -> AgentTurn:
    return AgentTurn(
        round=round_index,
        turn=index,
        agent_id=f"a{index}",
        persona_id=f"a{index}",
        segment="value_shopper",
        action="post",
        content=content,
        stance=stance,
        source_ids=sources or [],
        source_spans=spans or [],
        prompt_hash=prompt_hash,
        context_tokens=tokens,
    )


def trace_of(turns: list[AgentTurn]) -> Trace:
    rounds: dict[int, list[AgentTurn]] = {}
    for item in turns:
        rounds.setdefault(item.round, []).append(item)
    return Trace(
        run_id="run_ctx",
        engine=EngineInfo(name="reference"),
        seed=1,
        persona_count=len(turns),
        rounds=[Round(index=index, turns=rows) for index, rows in sorted(rounds.items())],
    )


def test_noise_floor_is_pooled_within_condition_and_none_without_repeats():
    result = context.noise_floor({"a": [1.0, 2.0, 3.0], "b": [10.0, 11.0]})
    # sds: 1 and 0.7071; pooled var = (2*1 + 1*0.5)/3 = 0.8333 -> sd 0.9129
    assert result["pooled_sd"] == pytest.approx(0.9129, rel=1e-4)
    assert result["degrees_of_freedom"] == 3
    empty = context.noise_floor({"a": [1.0]})
    assert empty["pooled_sd"] is None
    assert "unmeasured" in empty["reason"]


def test_attributable_effect_is_difference_in_noise_units():
    result = context.attributable_effect([2.0, 3.0], [0.0, 1.0], 0.5)
    assert result["difference"] == pytest.approx(2.0)
    assert result["effect_in_noise_units"] == pytest.approx(4.0)
    without_noise = context.attributable_effect([2.0], [0.0], None)
    assert without_noise["effect_in_noise_units"] is None
    assert "no repeat noise" in without_noise["reason"]


def test_invariance_ratio_and_counterfactual_sign_accuracy():
    assert context.invariance_ratio(2.0, 0.5) == pytest.approx(0.25)
    assert context.invariance_ratio(0.0, 1.0) is None
    result = context.counterfactual_sign_accuracy(
        [
            context.SignPair(expected_direction=-1, observed_delta=-2.0),
            context.SignPair(expected_direction=-1, observed_delta=1.0),
            context.SignPair(expected_direction=1, observed_delta=0.0),
        ]
    )
    assert result["n"] == 3
    assert result["hits"] == 1
    assert result["ties"] == 1
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["ci_low"] < result["accuracy"] < result["ci_high"]


def test_lexical_support_is_a_screen_not_entailment():
    assert context.lexical_support(
        "free grinder annual plan", ["the grinder is free on the annual plan"]
    ) == pytest.approx(1.0)
    assert context.lexical_support("free grinder", ["a totally unrelated sentence"]) == 0.0
    assert context.lexical_support("", ["anything"]) is None
    rate = context.lexical_support_rate(
        [("free grinder", ["free grinder"]), ("annual plan", ["no words here"])]
    )
    assert rate["n"] == 2
    assert rate["supported"] == 1
    assert rate["rate"] == pytest.approx(0.5)


def test_retrieval_metrics_on_a_known_ranking():
    result = context.retrieval_metrics(["b", "a", "c"], {"a", "b"})
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(1.0)
    assert result["mrr"] == pytest.approx(1.0)
    assert result["ndcg"] == pytest.approx(1.0)
    assert context.retrieval_metrics([], {"a"})["precision"] is None


def test_context_rot_slope_and_drop():
    result = context.context_rot([(1000, 0.9), (2000, 0.8), (3000, 0.7)])
    assert result["slope_per_1k_tokens"] == pytest.approx(-0.1)
    assert result["drop"] == pytest.approx(-0.2)
    assert result["r2"] == pytest.approx(1.0)
    assert context.context_rot([(1, 1.0)])["slope_per_1k_tokens"] is None


def test_manifest_integrity_and_source_span_verification():
    text = "the grinder is free on the annual plan"
    good = span("s1", text)
    assert context.source_span_contains(good, text)
    assert not context.source_span_contains(good, "different text")
    trace = trace_of(
        [
            turn(
                0,
                0,
                "post",
                sources=["s1"],
                spans=[good],
                prompt_hash="a" * 64,
            ),
            turn(
                0,
                1,
                "post",
                sources=["s2"],
                spans=[span("s2", "another source")],
                prompt_hash="b" * 64,
            ),
        ]
    )
    integrity = context.manifest_integrity(trace)
    assert integrity["turns"] == 2
    assert integrity["turns_with_sources"] == 2
    assert integrity["source_coverage"] == 1.0
    assert integrity["complete"] is True
    summary = context.turn_context_summary(trace)
    assert summary["distinct_sources"] == 2
    assert summary["prompt_diversity"] == 1.0


def test_manifest_integrity_detects_a_malformed_hash():
    bad = SourceSpan(
        source_id="s1",
        kind="text",
        start=0,
        end=4,
        text_sha256="short",
        chars=4,
    )
    trace = trace_of([turn(0, 0, "post", sources=["s1"], spans=[bad], prompt_hash="a" * 64)])
    integrity = context.manifest_integrity(trace)
    assert integrity["malformed_hashes"] == 1
    assert integrity["complete"] is False


def test_planted_fact_recall_and_trace_similarity():
    fact = "annual plan subscribers get the grinder free"
    trace = trace_of(
        [
            turn(0, 0, "annual plan subscribers get the grinder free"),
            turn(0, 1, "unrelated post"),
        ]
    )
    recall = context.planted_fact_recall(trace, fact)
    assert recall["recalled"] == 1
    assert recall["rate"] == pytest.approx(0.5)

    same = trace_of([turn(0, 0, "annual plan subscribers get the grinder free")])
    similarity = context.trace_text_similarity(trace, same)
    assert similarity["matched"] == 2
    assert similarity["exact"] == pytest.approx(0.5)
    assert similarity["mean_jaccard"] == pytest.approx(0.5)
