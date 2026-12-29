"""The assembled evaluation record."""

from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from synthsim.evaluation.report import EvaluationReport, evaluate_trace
from synthsim.schemas import AgentTurn, EngineInfo, Round, SourceSpan, Trace


def trace_of() -> Trace:
    text = "the grinder is free on the annual plan"
    return Trace(
        run_id="run_eval",
        engine=EngineInfo(name="reference"),
        seed=1,
        persona_count=1,
        rounds=[
            Round(
                index=0,
                turns=[
                    AgentTurn(
                        round=0,
                        turn=0,
                        agent_id="a0",
                        persona_id="a0",
                        segment="value_shopper",
                        action="post",
                        content="The annual plan includes the free grinder.",
                        platform="reddit",
                        stance=2,
                        source_ids=["fact"],
                        source_spans=[
                            SourceSpan(
                                source_id="fact",
                                kind="text",
                                start=0,
                                end=len(text),
                                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                chars=len(text),
                            )
                        ],
                        prompt_hash="a" * 64,
                        context_tokens=200,
                    )
                ],
            )
        ],
    )


def test_evaluate_trace_produces_context_and_social_sections():
    report = {
        "claims": [
            {
                "claim_id": "C1",
                "text": "The annual plan includes the free grinder.",
                "kind": "highlight",
                "confidence": "high",
                "confidence_basis": "n=1",
                "evidence": [
                    {"ref": {"round": 0, "turn": 0, "agent_id": "a0"}, "quote": "The annual"}
                ],
            }
        ]
    }
    evaluation = evaluate_trace(
        trace_of(),
        report=report,
        sources={"fact": "the grinder is free on the annual plan"},
        planted_fact="free grinder annual plan",
    )
    metrics = {row["metric"]: row for row in evaluation.flat()}
    assert evaluation.synthetic_not_validated is True
    assert metrics["context.source_coverage"]["value"] == 1.0
    assert metrics["context.manifest_complete"]["value"] == 1.0
    assert metrics["context.planted_fact_recall"]["value"] == 1.0
    assert metrics["context.claim_to_source_support"]["value"] is not None
    assert "social.max_depth" in metrics
    assert "social.board_separation_ratio" in metrics


def test_fidelity_section_uses_supplied_reference():
    evaluation = evaluate_trace(
        trace_of(),
        reference={
            "stance": {
                "synthetic": [0, 0, 1, 0, 0],
                "human": [1, 2, 2, 1, 0],
                "labels": ["-2", "-1", "0", "1", "2"],
            }
        },
    )
    metrics = {row["metric"]: row for row in evaluation.flat()}
    assert "fidelity.stance_tv_distance" in metrics
    assert metrics["fidelity.stance_tv_distance"]["value"] is not None


def test_report_cannot_be_built_as_validated():
    with pytest.raises(ValidationError):
        EvaluationReport(synthetic_not_validated=False)
