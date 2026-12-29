"""Report traceability: every claim resolves to a real round + agent turn."""

from __future__ import annotations

import pytest

from synthsim.engine.reference import ReferenceEngineAdapter
from synthsim.interfaces import RunContext
from synthsim.ledger import AccountingLLMProvider, TokenLedger
from synthsim.report import ReportBuilder
from synthsim.schemas import Report, RunSpec, TurnRef
from synthsim.search import NullSearchAdapter
from synthsim.persona import DEFAULT_SEGMENTS, PersonaFactory


def build_trace(seed: int = 11, personas: int = 12, rounds: int = 3):
    spec = RunSpec(seed=seed, persona_count=personas, rounds=rounds)
    people = PersonaFactory().build(seed, personas)
    ledger = TokenLedger("run_report")
    ctx = RunContext(
        run_id="run_report",
        seed=seed,
        personas=people,
        seed_items=spec.seed_items,
        llm=None,  # set below
        search=NullSearchAdapter(),
        parameters=spec.parameters,
    )
    from tests.conftest import StubLLMProvider

    ctx.llm = AccountingLLMProvider(StubLLMProvider(), ledger)
    trace = ReferenceEngineAdapter(commit="testcommit").run(spec, ctx)
    return trace, ledger, spec


def test_report_has_no_uncited_claims():
    trace, ledger, _ = build_trace()
    report = ReportBuilder().build(trace, token_totals=ledger.totals())
    assert report.claims, "expected at least one claim"
    for claim in report.claims:
        assert claim.evidence, f"claim {claim.claim_id} has no evidence"
        assert claim.confidence in ("low", "medium", "high")
        assert claim.confidence_basis


def test_every_citation_resolves_to_a_real_turn():
    trace, ledger, _ = build_trace()
    builder = ReportBuilder()
    report = builder.build(trace, token_totals=ledger.totals())

    assert builder.verify_traceability(report, trace) == []

    # And positively: walk the evidence and find the actual turns.
    for claim in report.claims:
        for ev in claim.evidence:
            turn = trace.find_turn(ev.ref)
            assert turn is not None, f"{claim.claim_id} cites a missing turn"
            assert turn.agent_id == ev.ref.agent_id
            assert turn.round == ev.ref.round
            assert turn.turn == ev.ref.turn


def test_dangling_citation_is_detected():
    """A citation to a turn that does not exist must be caught, not ignored."""
    trace, ledger, _ = build_trace()
    builder = ReportBuilder()
    report = builder.build(trace, token_totals=ledger.totals())

    doctored = report.model_copy(deep=True)
    doctored.claims[0].evidence[0].ref = TurnRef(round=99, turn=99, agent_id="ghost")
    missing = builder.verify_traceability(doctored, trace)
    assert len(missing) == 1
    assert missing[0]["claim_id"] == doctored.claims[0].claim_id


def test_report_validates_against_json_schema():
    trace, ledger, _ = build_trace()
    builder = ReportBuilder()
    report = builder.build(trace, token_totals=ledger.totals())

    errors = builder.validate(report)
    assert errors == [], f"report failed schema validation: {errors}"

    import jsonschema

    jsonschema.validate(report.model_dump(mode="json"), builder.json_schema())


def test_report_is_flagged_synthetic_and_cannot_be_unflagged():
    trace, ledger, _ = build_trace()
    report = ReportBuilder().build(trace, token_totals=ledger.totals())
    assert report.synthetic_not_validated is True

    payload = report.model_dump(mode="json")
    payload["synthetic_not_validated"] = False
    with pytest.raises(Exception):
        Report(**payload)


def test_uncited_claim_is_rejected_by_schema():
    with pytest.raises(Exception):
        Report(
            run_id="r",
            engine={"name": "reference"},
            persona_count=1,
            round_count=1,
            seed=0,
            token_totals={},
            claims=[
                {
                    "claim_id": "C1",
                    "text": "unsupported",
                    "confidence": "high",
                    "confidence_basis": "none",
                    "evidence": [],
                }
            ],
        )


def test_markdown_carries_inline_citations_and_the_flag():
    trace, ledger, _ = build_trace()
    builder = ReportBuilder()
    report = builder.build(trace, token_totals=ledger.totals())
    md = builder.to_markdown(report)

    assert "SYNTHETIC, NOT VALIDATED" in md
    assert "[r0/t" in md, "expected inline [round/turn/agent] citations"
    assert "## Claims" in md
    assert f"`{report.engine.name}`" in md
