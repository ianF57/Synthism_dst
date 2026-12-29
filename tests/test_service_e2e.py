"""End-to-end: create -> execute -> trace -> report -> cost, plus the API."""

from __future__ import annotations

import pytest

from synthsim.interfaces import LLMCallContext
from synthsim.ledger import AccountingLLMProvider, TokenLedger
from synthsim.report import ReportBuilder
from synthsim.service import RunService
from tests.conftest import StubLLMProvider


@pytest.fixture
def patched_provider(monkeypatch):
    """Swap the configured provider for the stub, everywhere it is built."""
    stub = StubLLMProvider()

    def _build(settings=None, name=None):
        return stub

    monkeypatch.setattr("synthsim.service.build_provider", _build)
    return stub


def test_full_run_end_to_end(session, patched_provider):
    service = RunService()
    spec = service.create_payload_to_spec(
        {
            "seed": 7,
            "persona_count": 10,
            "rounds": 3,
            "label": "e2e",
            "seeds": {"texts": ["a subscription coffee service"]},
        }
    )
    created = service.create(session, spec)
    session.commit()

    service.execute(session, created.run_id)
    session.commit()

    run = service.get(session, created.run_id)
    assert run.status == "succeeded"
    assert run.error is None

    # --- accounting -------------------------------------------------------
    # 10 personas x 3 rounds, plus the one overview synthesis call: the summary
    # is an LLM call and it is counted, not hidden.
    assert run.llm_calls == 31
    assert run.total_tokens > 0
    assert run.cost_usd is None  # price table unset
    assert run.model_digest == "stubdigest0000"

    # --- trace ------------------------------------------------------------
    trace = service.get_trace(session, created.run_id)
    assert trace is not None
    assert len(trace.rounds) == 3
    assert sum(len(r.turns) for r in trace.rounds) == 30
    assert trace.engine.name == "reference"
    assert trace.engine.commit  # recorded, never blank

    # --- report -----------------------------------------------------------
    report = service.get_report(session, created.run_id)
    assert report is not None
    assert report["synthetic_not_validated"] is True
    assert len(report["claims"]) > 0
    assert service.get_report_markdown(session, created.run_id).startswith("#")

    # schema-validate the persisted report
    errors = ReportBuilder().validate(report)
    assert errors == []


def test_ledger_rows_are_persisted_per_agent_turn(session, patched_provider):
    service = RunService()
    spec = service.create_payload_to_spec(
        {"seed": 3, "persona_count": 5, "rounds": 2, "seeds": {"texts": ["a thing"]}}
    )
    created = service.create(session, spec)
    session.commit()
    service.execute(session, created.run_id)
    session.commit()

    cost = service.get_cost(session, created.run_id)
    by_purpose = {row["purpose"]: row for row in cost["by_purpose"]}
    assert cost["totals"]["agent_turns"] == 10
    assert by_purpose["agent_turn"]["calls"] == 10
    # The overview synthesis is its own purpose: it is not an agent turn, and
    # /cost must say so rather than folding it into the per-turn grain.
    assert by_purpose["overview"]["calls"] == 1
    assert cost["totals"]["llm_calls"] == 11
    assert cost["totals"]["tokens_per_agent_turn"] > 0
    assert cost["cost_usd"] is None
    assert "price table unset" in cost["cost_basis"]

    # Every per-turn row is attributable to a specific round/turn/agent.
    keys = {(r["round"], r["turn"], r["agent_id"]) for r in cost["per_agent_turn"]}
    assert len(keys) == 10


def test_run_record_carries_every_required_field(session, patched_provider):
    service = RunService()
    spec = service.create_payload_to_spec(
        {"seed": 5, "persona_count": 4, "rounds": 2, "seeds": {"texts": ["x"]}}
    )
    created = service.create(session, spec)
    session.commit()
    record = service.to_record(service.get(session, created.run_id))

    required = {
        "run_id", "seed", "engine_name", "engine_commit", "provider", "model_id",
        "model_digest", "parameters", "persona_count", "round_count", "search_mode",
        "token_totals", "cost_usd", "config_hash", "created_at",
    }
    dumped = record.model_dump()
    assert required <= set(dumped), f"missing: {required - set(dumped)}"

    assert record.seed == 5
    assert record.persona_count == 4
    assert record.round_count == 2
    assert record.search_mode == "off"
    assert record.engine_commit
    assert len(record.config_hash) == 64


def test_same_seed_is_reproducible_with_the_stub_provider(session, patched_provider):
    """Structural determinism: identical traces for identical seeds."""
    service = RunService()

    traces = []
    for _ in range(2):
        spec = service.create_payload_to_spec(
            {"seed": 4242, "persona_count": 6, "rounds": 2, "seeds": {"texts": ["x"]}}
        )
        created = service.create(session, spec)
        session.commit()
        service.execute(session, created.run_id)
        session.commit()
        trace = service.get_trace(session, created.run_id)
        traces.append(
            [(t.round, t.turn, t.agent_id, t.action, t.content) for t in trace.iter_turns()]
        )

    assert traces[0] == traces[1]


def test_failing_provider_marks_run_failed(session, monkeypatch):
    from tests.conftest import FailingLLMProvider

    monkeypatch.setattr(
        "synthsim.service.build_provider", lambda settings=None, name=None: FailingLLMProvider()
    )

    service = RunService()
    spec = service.create_payload_to_spec(
        {"seed": 1, "persona_count": 2, "rounds": 1, "seeds": {"texts": ["x"]}}
    )
    created = service.create(session, spec)
    session.commit()

    with pytest.raises(Exception):
        service.execute(session, created.run_id)
    session.commit()

    run = service.get(session, created.run_id)
    assert run.status == "failed"
    assert run.error and "provider unreachable" in run.error




def test_service_run_sync_and_cancel_retry(session, patched_provider):
    service = RunService()
    spec = service.create_payload_to_spec(
        {"seed": 12, "persona_count": 4, "rounds": 2, "seeds": {"texts": ["a subscription coffee service"]}}
    )
    rec = service.run_sync(session, spec)
    assert rec.status == "succeeded"
    assert rec.cost_usd is None
    assert len(service.list_runs(session)) >= 1

    # Cancel a queued run and retry it
    queued = service.create(session, spec)
    session.commit()
    cancelled = service.cancel(session, queued.run_id)
    assert cancelled.status == "cancelled"
    retried = service.retry(session, queued.run_id)
    assert retried.status == "queued"
