"""The generated overview: anchored, counted, drop-aware, accounted.

The overview is the most-read part of a report, which is exactly why it is the
most dangerous one. These tests pin the four properties that keep it honest:

* every statement it makes resolves to a real claim and, through it, to a real
  turn;
* a statement that does not anchor is dropped and **counted**, not shown and not
  repaired;
* a divided trace still gets a decision, and the overview explains the split
  instead of refusing to answer;
* the synthesis call is an accounted LLM call (``purpose="overview"``) that
  appears in ``/runs/{id}/cost`` and in the run's totals.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema

from synthsim import db as db_module
from synthsim.engine.reference import ReferenceEngineAdapter
from synthsim.interfaces import OverviewBuilderProtocol, RunContext
from synthsim.ledger import AccountingLLMProvider, TokenLedger
from synthsim.overview import OVERVIEW_AGENT_ID, OverviewBuilder
from synthsim.persona import PersonaFactory
from synthsim.report import ReportBuilder, overview_statements
from synthsim.schemas import Overview, RunSpec, SegmentSpec
from synthsim.search import NullSearchAdapter
from synthsim.service import RunService

from .conftest import FailingLLMProvider, StubLLMProvider

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs" / "report.schema.json"

#: Three equally weighted segments, so no segment can be the panel's position.
SPLIT_SEGMENTS = [
    SegmentSpec(name="alpha", description="one of three", weight=1.0),
    SegmentSpec(name="beta", description="one of three", weight=1.0),
    SegmentSpec(name="gamma", description="one of three", weight=1.0),
]

#: One segment that genuinely holds most of the panel.
DOMINANT_SEGMENTS = [
    SegmentSpec(name="alpha", description="most of the panel", weight=10.0),
    SegmentSpec(name="beta", description="a few", weight=1.0),
    SegmentSpec(name="gamma", description="a few", weight=1.0),
]


# --------------------------------------------------------------------------- #
# A trace to summarise
# --------------------------------------------------------------------------- #


def build_trace(seed: int = 11, personas: int = 9, rounds: int = 2, segments=None):
    spec = RunSpec(
        seed=seed,
        persona_count=personas,
        rounds=rounds,
        segments=list(segments) if segments else [],
    )
    factory = PersonaFactory(segments) if segments else PersonaFactory()
    people = factory.build(seed, personas, segments)
    ledger = TokenLedger("run_ov")
    ctx = RunContext(
        run_id="run_ov",
        seed=seed,
        personas=people,
        seed_items=spec.seed_items,
        llm=AccountingLLMProvider(StubLLMProvider(), ledger),
        search=NullSearchAdapter(),
        parameters=spec.parameters,
    )
    trace = ReferenceEngineAdapter(commit="testcommit").run(spec, ctx)
    return trace, ledger, spec


def build_report(trace, ledger):
    return ReportBuilder().build(trace, token_totals=ledger.totals())


# --------------------------------------------------------------------------- #
# A stub model that answers the overview prompt
# --------------------------------------------------------------------------- #

_CLAIM_LINE = re.compile(r"^- (C\d+) \[.*?\(cites: (.*?)\)$", re.MULTILINE)
_TURN = re.compile(r"r(\d+)/t(\d+)/(\w+)")


def claims_in_prompt(prompt: str) -> list[tuple[str, list[dict]]]:
    """Read the claims back out of the prompt, as a model would have to."""
    out = []
    for claim_id, cites in _CLAIM_LINE.findall(prompt):
        refs = [
            {"round": int(r), "turn": int(t), "agent_id": agent}
            for r, t, agent in _TURN.findall(cites)
        ]
        out.append((claim_id, refs))
    return out


class OverviewModelProvider(StubLLMProvider):
    """A stub model that answers the overview prompt with JSON.

    It cites the claim ids it was given in the prompt rather than hard-coded
    ones, so the same provider works against whatever trace the test built. The
    knobs on it are the failure modes the anchoring rules exist for.
    """

    name = "stub-overview"

    def __init__(
        self,
        *,
        agreement: str = "strong",
        unknown_claim_id: str | None = None,
        uncited_theme: bool = False,
        recommendations: int = 2,
    ) -> None:
        super().__init__(model="stub-overview-1", digest="ovdigest0000")
        self.agreement = agreement
        self.unknown_claim_id = unknown_claim_id
        self.uncited_theme = uncited_theme
        self.recommendations = recommendations
        self.overview_calls = 0

    def complete(self, prompt, params, ctx):
        if ctx.purpose != "overview":
            return super().complete(prompt, params, ctx)

        self.overview_calls += 1
        claims = claims_in_prompt(prompt)
        assert claims, "the overview prompt must carry the claims with their ids"
        assert "THE PANEL'S DECISION" in prompt, (
            "the prompt must carry the decision the model is explaining"
        )
        assert "never write \"no clear consensus\"" in prompt.lower(), (
            "the prompt must forbid refusing to decide"
        )
        assert "Do not use em dashes or en dashes" in prompt

        first_id, first_refs = claims[0]
        last_id, last_refs = claims[-1]

        def ref(refs, index=0):
            return refs[index % len(refs)]

        payload = {
            "consensus": {
                "text": "The panel's centre of gravity is the largest group's.",
                "agreement": self.agreement,
                "evidence": [
                    {
                        "claim_id": self.unknown_claim_id or first_id,
                        "ref": ref(first_refs),
                    }
                ],
            },
            "feeling": {
                "text": "The tone reads positive on balance.",
                "tone": "positive",
                "evidence": [{"claim_id": last_id, "ref": ref(last_refs)}],
            },
            "themes": [
                {
                    "text": "Price comes up repeatedly.",
                    "support": 4,
                    "evidence": [],
                }
                if self.uncited_theme
                else {
                    "text": "Price comes up repeatedly.",
                    "support": 4,
                    "evidence": [{"claim_id": first_id, "ref": ref(first_refs)}],
                }
            ],
            "recommendations": [
                {
                    "rank": index + 1,
                    "text": f"Recommendation {index + 1}.",
                    "rationale": "Because the cited claim says so.",
                    "confidence": "medium",
                    "evidence": [{"claim_id": first_id, "ref": ref(first_refs, index)}],
                }
                for index in range(self.recommendations)
            ],
            "next_steps": [
                {
                    "text": "Read the cited turns.",
                    "evidence": [{"claim_id": first_id, "ref": ref(first_refs)}],
                }
            ],
            "caveats": ["Synthetic panel, not real people."],
        }
        response = super().complete(prompt, params, ctx)
        response.text = json.dumps(payload)
        return response


def build_overview(trace, report, ledger, provider):
    wrapped = AccountingLLMProvider(provider, ledger)
    return OverviewBuilder().build(trace, report, provider=wrapped, ledger=ledger)


# --------------------------------------------------------------------------- #
# Anchoring
# --------------------------------------------------------------------------- #


def test_the_builder_sits_behind_its_interface():
    assert isinstance(OverviewBuilder(), OverviewBuilderProtocol)


def test_every_generated_statement_resolves_to_a_claim_and_a_turn():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    provider = OverviewModelProvider()

    overview = build_overview(trace, report, ledger, provider)

    assert overview.method == "llm"
    assert overview.model_id == "stub-overview-1"
    assert provider.overview_calls == 1
    assert overview.dropped == 0

    # Negatively: the report's own checker finds nothing wrong with it.
    probe = report.model_copy(deep=False)
    probe.overview = overview
    assert ReportBuilder.verify_traceability(probe, trace) == []

    # ...and positively: walk each citation back to the turn it names.
    by_id = {claim.claim_id: claim for claim in report.claims}
    statements = overview_statements(overview)
    assert statements, "expected at least one statement"
    for where, statement in statements:
        assert statement.evidence, f"{where} is unanchored"
        for evidence in statement.evidence:
            claim = by_id[evidence.claim_id]
            turn = trace.find_turn(evidence.ref)
            assert turn is not None, f"{where} cites a turn absent from the trace"
            assert turn.agent_id == evidence.ref.agent_id
            assert any(other.ref == evidence.ref for other in claim.evidence), (
                f"{where} cites a turn the claim {claim.claim_id} does not carry"
            )


def test_a_statement_citing_an_unknown_claim_is_dropped_and_counted():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    provider = OverviewModelProvider(unknown_claim_id="C999")

    overview = build_overview(trace, report, ledger, provider)

    # Dropped, not shown and not stripped of its citation.
    assert overview.consensus is None
    assert overview.dropped == 1
    assert "C999" not in overview.model_dump_json()
    # The statements that did anchor are still there.
    assert overview.feeling is not None
    assert overview.themes


def test_an_uncited_statement_is_dropped_and_counted():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    provider = OverviewModelProvider(uncited_theme=True)

    overview = build_overview(trace, report, ledger, provider)

    assert overview.themes == []
    assert overview.dropped == 1
    # A statement with citations is untouched by a sibling's failure.
    assert overview.consensus is not None


def test_recommendations_are_ranked_from_one_and_capped_at_five():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    overview = build_overview(
        trace, report, ledger, OverviewModelProvider(recommendations=8)
    )

    assert len(overview.recommendations) == 5
    assert [r.rank for r in overview.recommendations] == [1, 2, 3, 4, 5]


def test_dropping_a_recommendation_leaves_no_gap_in_the_ranks():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)

    class _SecondRecUnanchored(OverviewModelProvider):
        def complete(self, prompt, params, ctx):
            response = super().complete(prompt, params, ctx)
            if ctx.purpose == "overview":
                payload = json.loads(response.text)
                payload["recommendations"][1]["evidence"] = [
                    {"claim_id": "C999", "ref": {"round": 0, "turn": 0, "agent_id": "ghost"}}
                ]
                response.text = json.dumps(payload)
            return response

    overview = build_overview(trace, report, ledger, _SecondRecUnanchored())

    assert overview.dropped == 1
    assert [r.rank for r in overview.recommendations] == list(
        range(1, len(overview.recommendations) + 1)
    )


# --------------------------------------------------------------------------- #
# Scope: recommendations about the product, not about the report
# --------------------------------------------------------------------------- #


class _MetaRecommendationProvider(OverviewModelProvider):
    """Adds a recommendation that is about the report, not the product.

    The example is from a real run's overview: an instruction to rearrange the
    findings, which a launch team cannot act on. It cites a real claim and turn,
    so the only check it can fail is the scope guard.
    """

    meta_only = False

    def complete(self, prompt, params, ctx):
        response = super().complete(prompt, params, ctx)
        if ctx.purpose != "overview":
            return response
        first_id, first_refs = claims_in_prompt(prompt)[0]
        meta = {
            "rank": 99,
            "text": (
                "Report the split between reactive and new-thread turns "
                "alongside the action counts."
            ),
            "rationale": "The trace holds both numbers already.",
            "confidence": "high",
            "evidence": [{"claim_id": first_id, "ref": first_refs[0]}],
        }
        if self.meta_only:
            response.text = json.dumps({"recommendations": [meta]})
        else:
            payload = json.loads(response.text)
            payload["recommendations"].append(meta)
            response.text = json.dumps(payload)
        return response


def test_recommendations_about_the_report_are_dropped_and_counted():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)

    overview = build_overview(trace, report, ledger, _MetaRecommendationProvider())

    assert overview.method == "llm"
    assert overview.dropped == 1
    assert len(overview.recommendations) == 2
    assert all(
        "action counts" not in rec.text for rec in overview.recommendations
    ), "a recommendation about the report must not survive"
    # The ranks close up: 1 and 2, no gap where the dropped one was.
    assert [rec.rank for rec in overview.recommendations] == [1, 2]


def test_an_overview_that_is_only_report_actions_falls_back_to_counting():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)

    provider = _MetaRecommendationProvider()
    provider.meta_only = True
    overview = build_overview(trace, report, ledger, provider)

    # Nothing the model wrote survived the scope check: that is a synthesis
    # failure, not a finding, so the counted overview is used instead.
    assert overview.method == "deterministic_fallback"


def test_the_prompt_carries_families_and_quotes_and_forbids_report_actions():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    prompt = OverviewBuilder()._prompt(report)

    assert "- C1 [" in prompt
    assert "what r0/t" in prompt, "the prompt must carry the agents' own words"
    assert "about the product under test" in prompt
    assert "Never write a recommendation about this report" in prompt
    assert "THE PANEL'S DECISION" in prompt
    assert "never refuse to decide" in prompt.lower()


def test_a_model_reply_that_is_not_json_falls_back_to_counting():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)

    # StubLLMProvider answers with the two-line agent format, which is what a
    # model that ignored the format instruction would produce.
    overview = build_overview(trace, report, ledger, StubLLMProvider())

    assert overview.method == "deterministic_fallback"
    assert overview.model_id is None


# --------------------------------------------------------------------------- #
# No consensus
# --------------------------------------------------------------------------- #


def test_a_split_trace_still_gets_a_decision_and_names_the_dissent():
    """Three equal segments: the panel is divided, but it still decides."""
    trace, ledger, _ = build_trace(segments=SPLIT_SEGMENTS, personas=9, rounds=2)
    report = build_report(trace, ledger)

    assert report.decision is not None
    assert report.decision.verdict in {
        "proceed",
        "proceed_with_changes",
        "do_not_proceed",
        "test_further",
    }

    # Counted, with no model anywhere in the path.
    overview = OverviewBuilder().deterministic(trace, report)

    assert overview.consensus is not None
    assert overview.consensus.agreement in ("mixed", "none")
    assert "no clear consensus" not in overview.consensus.text.lower()
    assert report.decision.headline.split(".")[0] in overview.consensus.text
    assert overview.consensus.evidence, "the explanation must be anchored"

    # And a model that marks the panel as divided must survive intact.
    spoken = build_overview(
        trace, report, ledger, OverviewModelProvider(agreement="none")
    )
    assert spoken.consensus is not None
    assert spoken.consensus.agreement == "none"


def test_the_explanation_agreement_follows_the_decision():
    """The badge is a mapping of the decision, not a second judgement."""
    trace, ledger, _ = build_trace(segments=DOMINANT_SEGMENTS, personas=12, rounds=2)
    report = build_report(trace, ledger)

    overview = OverviewBuilder().deterministic(trace, report)

    assert overview.consensus is not None
    expected = (
        "strong"
        if report.decision.agreement == "strong"
        else "mixed"
        if report.decision.agreement in ("lean", "divided")
        else "none"
    )
    assert overview.consensus.agreement == expected
    assert "no clear consensus" not in overview.consensus.text.lower()


def test_a_model_agreement_value_outside_the_vocabulary_is_not_trusted():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    overview = build_overview(
        trace, report, ledger, OverviewModelProvider(agreement="everyone agrees!!")
    )
    assert overview.consensus is not None
    assert overview.consensus.agreement == "mixed"


# --------------------------------------------------------------------------- #
# The fallback
# --------------------------------------------------------------------------- #


def test_the_deterministic_fallback_is_schema_valid_with_no_model_reachable():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)

    overview = OverviewBuilder().build(
        trace, report, provider=AccountingLLMProvider(FailingLLMProvider(), ledger)
    )

    assert overview.method == "deterministic_fallback"
    assert overview.model_id is None
    assert overview.dropped == 0
    assert any("Counted, not generated" in c for c in overview.caveats)

    # Anchored to real claims and real turns, like the generated one.
    probe = report.model_copy(deep=False)
    probe.overview = overview
    assert ReportBuilder.verify_traceability(probe, trace) == []

    report.overview = overview
    assert ReportBuilder().validate(report) == []


def test_the_fallback_without_a_provider_is_the_default():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    overview = OverviewBuilder().build(trace, report)
    assert overview.method == "deterministic_fallback"


def test_the_fallback_with_no_claims_still_validates():
    """A trace with no parsable turns must not produce an invented overview."""
    trace, ledger, _ = build_trace()
    empty = build_report(trace, ledger)
    empty.claims = []

    overview = OverviewBuilder().deterministic(trace, empty)

    assert overview.consensus is None
    assert overview.recommendations == []
    assert overview.dropped == 0
    empty.overview = overview
    assert ReportBuilder().validate(empty) == []


# --------------------------------------------------------------------------- #
# The schema
# --------------------------------------------------------------------------- #


def test_the_report_validates_against_the_committed_schema_with_and_without_an_overview():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert "overview" in schema["properties"], (
        "the committed report schema must declare the overview; run `make schema`"
    )

    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)

    # Without one: the field is optional, so a report built before the overview
    # existed still validates.
    assert report.overview is None
    jsonschema.validate(report.model_dump(mode="json"), schema)

    report.overview = build_overview(
        trace, report, ledger, OverviewModelProvider()
    )
    jsonschema.validate(report.model_dump(mode="json"), schema)


def test_an_overview_with_nothing_in_it_still_validates():
    """Every section is optional, so an empty synthesis is not a build failure."""
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    report.overview = Overview(method="llm", dropped=3)
    assert ReportBuilder().validate(report) == []


def test_the_markdown_carries_the_overview_and_its_citations():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    report.overview = build_overview(
        trace, report, ledger, OverviewModelProvider()
    )

    markdown = ReportBuilder().to_markdown(report)

    assert "## Generated overview" in markdown
    assert "### Top recommendations" in markdown
    assert "[C1 r" in markdown, "expected claim-anchored inline citations"
    # The overview sits above the findings.
    assert markdown.index("## Generated overview") < markdown.index("## Claims")


def test_the_fallback_markdown_is_labelled_as_counted():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    report.overview = OverviewBuilder().deterministic(trace, report)
    markdown = ReportBuilder().to_markdown(report)
    assert "Counted, not generated" in markdown


# --------------------------------------------------------------------------- #
# The ledger
# --------------------------------------------------------------------------- #


def test_the_synthesis_call_is_accounted_under_its_own_purpose():
    trace, ledger, _ = build_trace()
    report = build_report(trace, ledger)
    before = ledger.totals()

    build_overview(trace, report, ledger, OverviewModelProvider())

    purposes = [entry.purpose for entry in ledger.entries]
    assert purposes.count("overview") == 1
    assert purposes.count("agent_turn") == len(purposes) - 1

    overview_entries = [e for e in ledger.entries if e.purpose == "overview"]
    assert overview_entries[0].ref.agent_id == OVERVIEW_AGENT_ID

    after = ledger.totals()
    assert after.calls == before.calls + 1
    assert after.total_tokens > before.total_tokens


# --------------------------------------------------------------------------- #
# End to end, through RunService
# --------------------------------------------------------------------------- #


def _run_synchronously(session, payload: dict) -> str:
    service = RunService()
    spec = service.create_payload_to_spec(payload, session=session)
    created = service.create(session, spec)
    session.commit()
    service.execute(session, created.run_id)
    session.commit()
    return created.run_id


def test_the_overview_appears_in_cost_and_run_totals(session, monkeypatch):
    provider = OverviewModelProvider()
    monkeypatch.setattr("synthsim.service.build_provider", lambda settings=None, name=None: provider)

    run_id = _run_synchronously(
        session,
        {"seed": 21, "persona_count": 4, "rounds": 2, "seeds": {"texts": ["a subscription coffee service"]}},
    )
    service = RunService()
    cost = service.get_cost(session, run_id)
    by_purpose = {row["purpose"]: row for row in cost["by_purpose"]}

    assert "overview" in by_purpose
    assert by_purpose["overview"]["calls"] == 1
    assert by_purpose["agent_turn"]["calls"] == 8
    assert cost["totals"]["llm_calls"] == 9
    assert cost["totals"]["total_tokens"] == (
        by_purpose["agent_turn"]["total_tokens"] + by_purpose["overview"]["total_tokens"]
    )
    assert cost["totals"]["agent_turns"] == 8
    assert cost["cost_usd"] is None
    assert by_purpose["overview"]["cost_usd"] is None

    report = service.get_report(session, run_id)
    overview = report["overview"]
    assert overview["method"] == "llm"
    assert overview["model_id"] == "stub-overview-1"
    assert overview["consensus"]["agreement"] == "strong"


class OverviewDownProvider(StubLLMProvider):
    name = "stub-overview-down"

    def complete(self, prompt, params, ctx):
        if ctx.purpose == "overview":
            raise RuntimeError("overview model unreachable")
        return super().complete(prompt, params, ctx)


def test_a_synthesis_failure_does_not_fail_the_run(session, monkeypatch):
    monkeypatch.setattr(
        "synthsim.service.build_provider",
        lambda settings=None, name=None: OverviewDownProvider(),
    )
    run_id = _run_synchronously(
        session, {"seed": 5, "persona_count": 3, "rounds": 1, "seeds": {"texts": ["x"]}}
    )
    service = RunService()
    run = service.get(session, run_id)
    assert run.status == "succeeded"

    report = service.get_report(session, run_id)
    assert report["overview"]["method"] == "deterministic_fallback"
    assert report["overview"]["model_id"] is None

    cost = service.get_cost(session, run_id)
    assert cost["totals"]["llm_calls"] == 3
    assert {row["purpose"] for row in cost["by_purpose"]} == {"agent_turn"}
    assert ReportBuilder().validate(report) == []


def test_a_report_always_carries_an_overview(session, monkeypatch):
    monkeypatch.setattr(
        "synthsim.service.build_provider",
        lambda settings=None, name=None: StubLLMProvider(),
    )
    run_id = _run_synchronously(
        session, {"seed": 8, "persona_count": 3, "rounds": 1, "seeds": {"texts": ["x"]}}
    )
    service = RunService()
    report = service.get_report(session, run_id)
    assert report["overview"] is not None
    assert report["overview"]["method"] in ("llm", "deterministic_fallback")
    assert ReportBuilder().validate(report) == []
    markdown = service.get_report_markdown(session, run_id)
    assert "## Generated overview" in markdown
