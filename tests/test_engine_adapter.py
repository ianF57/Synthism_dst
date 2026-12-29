"""Engine adapter selection and OASIS availability probing.

The OASIS engine is genuinely optional: it needs Python 3.11 and a CPU-only
torch install. These tests pin down how the service behaves in *both* states —
installed and not — because "silently degrades to another engine" would be the
worst possible failure mode for a run record.
"""

from __future__ import annotations

import pytest

from synthsim.engine import build_engine
from synthsim.engine.oasis_adapter import (
    EngineUnavailable,
    OasisEngineAdapter,
    probe_oasis,
)
from synthsim.engine.reference import ReferenceEngineAdapter
from synthsim.schemas import RunSpec


def test_reference_engine_is_always_available():
    engine = build_engine(name="reference")
    assert isinstance(engine, ReferenceEngineAdapter)
    assert engine.health()["ok"] is True


def test_unknown_engine_name_is_rejected():
    with pytest.raises(ValueError, match="unknown engine"):
        build_engine(name="definitely-not-an-engine")


def test_engine_commit_is_recorded_on_the_adapter():
    """The commit must reach the adapter, or a trace cannot be attributed."""
    engine = build_engine(name="reference", commit="abc123def456")
    assert engine.commit == "abc123def456"


def test_probe_oasis_never_raises():
    """The probe is used by /health, so it must never take the service down."""
    ok, error = probe_oasis()
    assert isinstance(ok, bool)
    if ok:
        assert error is None
    else:
        assert error, "a failed probe must explain itself"


def test_oasis_health_reports_availability_and_reason():
    health = OasisEngineAdapter(commit="deadbeef").health()
    assert health["engine"] == "oasis"
    assert health["python_requires"] == ">=3.10,<3.12"
    assert isinstance(health["ok"], bool)
    if not health["ok"]:
        # Not installed here -> the note must point at the fix, and the error
        # must name the real cause.
        assert health["error"]
        assert "probe_oasis_cpu" in health["note"]


def test_oasis_run_refuses_rather_than_degrading():
    """If OASIS is missing, run() must raise -- never quietly run something else.

    A run record that claims `engine=oasis` while another engine produced the
    trace is worse than a failed run.
    """
    ok, _ = probe_oasis()
    if ok:
        pytest.skip("OASIS is importable in this interpreter; refusal path N/A")

    from synthsim.interfaces import RunContext
    from synthsim.persona import PersonaFactory
    from synthsim.search import NullSearchAdapter

    spec = RunSpec(seed=1, persona_count=2, rounds=1)
    ctx = RunContext(
        run_id="r",
        seed=1,
        personas=PersonaFactory().build(1, 2),
        seed_items=spec.seed_items,
        llm=None,
        search=NullSearchAdapter(),
        parameters=spec.parameters,
    )
    with pytest.raises(EngineUnavailable, match="not importable"):
        OasisEngineAdapter().run(spec, ctx)


def test_oasis_health_is_surfaceable_in_health_endpoint():
    """`/health` must expose the engine inventory without importing OASIS."""
    from synthsim.engine.factory import available_engines

    engines = {e["name"]: e for e in available_engines()}
    assert "reference" in engines and "oasis" in engines
    assert engines["reference"]["available"] is True
    assert isinstance(engines["oasis"]["available"], bool)
