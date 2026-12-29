"""TokenLedger accounting: per agent-turn and per run."""

from __future__ import annotations

import pytest

from synthsim.interfaces import LLMCallContext
from synthsim.ledger import AccountingLLMProvider, TokenLedger
from synthsim.overview import OVERVIEW_AGENT_ID
from synthsim.schemas import RunParameters, TokenUsage


def _usage(p: int, c: int, cost=None) -> TokenUsage:
    return TokenUsage(
        provider="stub",
        model="stub-1",
        model_digest="digest",
        prompt_tokens=p,
        completion_tokens=c,
        total_tokens=p + c,
        latency_ms=5.0,
        cost_usd=cost,
    )


def test_ledger_totals_and_per_turn():
    ledger = TokenLedger("run_x")
    ledger.record(LLMCallContext("run_x", 0, 0, "a1"), _usage(10, 5))
    ledger.record(LLMCallContext("run_x", 0, 1, "a2"), _usage(20, 10))
    ledger.record(LLMCallContext("run_x", 1, 0, "a1"), _usage(30, 15))

    totals = ledger.totals()
    assert totals.calls == 3
    assert totals.prompt_tokens == 60
    assert totals.completion_tokens == 30
    assert totals.total_tokens == 90

    per_turn = ledger.per_agent_turn()
    assert len(per_turn) == 3
    assert per_turn[(0, 0, "a1")].total_tokens == 15

    summary = ledger.summary()
    assert summary["tokens_per_agent_turn"] == pytest.approx(30.0)
    assert summary["agent_turns"] == 3
    assert summary["mean_latency_ms"] == pytest.approx(5.0)


def test_the_overview_call_is_not_averaged_into_per_turn_tokens():
    """One definition of the figure, at one grain, on both sides.

    Two agent turns (45 tokens together) and one synthesis call (150 tokens):
    the per-turn figure is 45/2, not 195/3 or 195/2. The synthesis is visible
    as its own purpose instead of hiding inside the average.
    """
    ledger = TokenLedger("run_ov")
    ledger.record(LLMCallContext("run_ov", 0, 0, "a1"), _usage(10, 5))
    ledger.record(LLMCallContext("run_ov", 0, 1, "a2"), _usage(20, 10))
    ledger.record(
        LLMCallContext("run_ov", 0, 0, OVERVIEW_AGENT_ID, purpose="overview"),
        _usage(100, 50),
    )

    summary = ledger.summary()
    assert summary["total_tokens"] == 195
    assert summary["agent_turn_tokens"] == 45
    assert summary["agent_turns"] == 2
    assert summary["tokens_per_agent_turn"] == pytest.approx(22.5)


def test_accounting_provider_records_every_call(stub_provider):
    ledger = TokenLedger("run_y")
    provider = AccountingLLMProvider(stub_provider, ledger)

    params = RunParameters()
    for turn in range(4):
        provider.complete(
            "prompt " * 20, params, LLMCallContext("run_y", 0, turn, f"a{turn}")
        )

    assert len(ledger) == 4
    assert ledger.totals().calls == 4
    assert ledger.totals().total_tokens > 0
    assert {e.ref.agent_id for e in ledger.entries} == {"a0", "a1", "a2", "a3"}


def test_cost_is_none_when_price_table_unset(stub_provider):
    """An unset price table means 'unknown', never a misleading 0.0."""
    ledger = TokenLedger("run_z")
    provider = AccountingLLMProvider(stub_provider, ledger)
    provider.complete("x", RunParameters(), LLMCallContext("run_z", 0, 0, "a"))

    assert ledger.totals().cost_usd is None
    assert ledger.entries[0].usage.cost_usd is None


def test_ledger_rows_are_persistable(session):
    from synthsim.models import LedgerRow, Run

    session.add(
        Run(
            run_id="run_persist",
            status="succeeded",
            seed=1,
            engine_name="reference",
            engine_commit="abc123",
            provider="stub",
            model_id="stub-1",
            parameters={},
            persona_count=2,
            round_count=1,
            search_mode="off",
            config_hash="deadbeef",
            spec={},
        )
    )
    ledger = TokenLedger("run_persist")
    ledger.record(LLMCallContext("run_persist", 0, 0, "a1"), _usage(11, 7))
    for entry in ledger.entries:
        session.add(LedgerRow(**entry.to_row()))
    session.commit()

    rows = session.query(LedgerRow).filter_by(run_id="run_persist").all()
    assert len(rows) == 1
    assert rows[0].prompt_tokens == 11
    assert rows[0].agent_id == "a1"
    assert rows[0].cost_usd is None
