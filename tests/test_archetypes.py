"""The persona library: generate once, reuse on the next run.

The whole point of ``persona_archetypes`` is the reuse path, so that is what
these tests exercise hardest: a run for plumbing in Cape Town creates the
archetypes, and the next run for the same industry and region makes **no model
call for them at all**.

The other half is determinism. Personas are derived from
``(seed, segment, slot, archetype)`` by HMAC, so:

* the same seed and the same archetype version gives the same population;
* a regenerated archetype gives a different one, which is why the run record
  carries the version it used;
* a run with no industry and no region derives exactly the personas this service
  produced before archetypes existed, checked against the v1 message by hand.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from synthsim.archetypes import (
    ARCHETYPE_AGENT_ID,
    ARCHETYPE_PURPOSE,
    ATTRIBUTE_FIELDS,
    ArchetypeLibrary,
    archetype_key,
    build_prompt,
    clean_attributes,
)
from synthsim.interfaces import LLMResponse
from synthsim.models import KNOWLEDGE_CONTEXT_SYNTHESIS, KnowledgeEntry, PersonaArchetypeRow
from synthsim.persona import DERIVATION_VERSION, PersonaFactory
from synthsim.schemas import TokenUsage
from synthsim.service import RunService
from tests.conftest import StubLLMProvider

INDUSTRY = "plumbing"
REGION = "Cape Town"


def _payload_for(prompt: str) -> dict:
    """A reply shaped like the one the prompt asks for, about what it asked."""
    industry = prompt.split("Occupation: ", 1)[1].split("\n", 1)[0].strip()
    region = prompt.split("Region: ", 1)[1].split("\n", 1)[0].strip()
    attribute = {
        field: [
            f"{industry} detail one in {region}",
            f"{industry} detail two in {region}",
            f"{industry} detail three in {region}",
            f"{industry} detail four in {region}",
        ]
        for field in ATTRIBUTE_FIELDS
    }
    return {
        "role_title": f"{industry} tradesperson",
        "role_summary": (
            f"Works as a {industry} around {region}, mostly on callouts and small "
            "installations, with a bakkie that is also the office."
        ),
        "local_context": (
            f"{region} work arrives by word of mouth and through two large "
            "property managers; distances are long and traffic decides the day."
        ),
        **attribute,
        "not_applicable": ["nothing here is inapplicable to this trade"],
    }


class ArchetypeProvider(StubLLMProvider):
    """A stub that answers the archetype prompt the way a model should.

    Counts archetype calls separately, because "the second run made no model call
    for it" is the property under test and it has to be counted, not assumed.
    """

    def __init__(self, *, fail_archetype: bool = False, payload=None) -> None:
        super().__init__()
        self.archetype_calls: list[str] = []
        self.archetype_prompts: list[str] = []
        self.fail_archetype = fail_archetype
        self._payload = payload

    def complete(self, prompt, params, ctx):  # noqa: ANN001
        if ctx.purpose == ARCHETYPE_PURPOSE:
            self.archetype_calls.append(ctx.agent_id)
            self.archetype_prompts.append(prompt)
            if self.fail_archetype:
                raise RuntimeError("the model is unreachable")
            payload = self._payload(prompt) if callable(self._payload) else _payload_for(prompt)
            text = json.dumps(payload)
            return LLMResponse(
                text=text,
                usage=TokenUsage(
                    provider=self.name,
                    model=self.model,
                    model_digest=self.digest,
                    prompt_tokens=len(prompt) // 4,
                    completion_tokens=len(text) // 4,
                    total_tokens=(len(prompt) + len(text)) // 4,
                    latency_ms=2.0,
                    cost_usd=None,
                ),
            )
        return super().complete(prompt, params, ctx)


@pytest.fixture
def provider(monkeypatch):
    stub = ArchetypeProvider()

    def _build(settings=None, name=None):
        return stub

    monkeypatch.setattr("synthsim.service.build_provider", _build)
    return stub


def _create(service: RunService, session, **extra):
    payload = {
        "seed": 7,
        "persona_count": 8,
        "rounds": 1,
        "seeds": {"texts": ["an ad for plumbing services"]},
        **extra,
    }
    spec = service.create_payload_to_spec(payload, session=session)
    created = service.create(session, spec)
    session.commit()
    return created.run_id


def _execute(service: RunService, session, run_id: str):
    service.execute(session, run_id)
    session.commit()


def _persona_ids(service: RunService, session, run_id: str) -> list[str]:
    trace = service.get_trace(session, run_id)
    return sorted({t.persona_id for r in trace.rounds for t in r.turns})


# --------------------------------------------------------------------------- #
# Generate on miss, reuse on the next run
# --------------------------------------------------------------------------- #


def test_an_archetype_is_generated_once_and_reused_by_the_next_run(
    session, provider, monkeypatch
):
    service = RunService()
    monkeypatch.setenv("SEARCH_MODE", "off")

    first = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, first)
    generated = len(provider.archetype_calls)
    assert generated == 6, "one archetype per segment the run allocates to"
    assert all(agent == ARCHETYPE_AGENT_ID for agent in provider.archetype_calls)

    rows = list(session.execute(select(PersonaArchetypeRow)).scalars())
    assert len(rows) == 6
    assert {r.segment for r in rows} == {
        "novelty_seeker",
        "value_shopper",
        "brand_loyalist",
        "skeptic",
        "convenience_first",
        "social_broadcaster",
    }
    assert all(r.basis == "generated" for r in rows)

    second = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, second)

    assert len(provider.archetype_calls) == generated, (
        "the second run for the same industry and region must make no model call "
        "for its archetypes"
    )
    assert len(list(session.execute(select(PersonaArchetypeRow)).scalars())) == 6

    # And the personas are the same population, because the same seed met the
    # same archetype versions.
    assert _persona_ids(service, session, first) == _persona_ids(service, session, second)


def test_a_reused_archetype_is_marked_as_cached_on_the_personas(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    service = RunService()
    library = ArchetypeLibrary()

    spec = service.create_payload_to_spec(
        {"seed": 3, "persona_count": 8, "rounds": 1, "industry": INDUSTRY, "region": REGION,
         "seeds": {"texts": ["x"]}},
        session=session,
    )
    first, _refs, _warnings = library.ensure_for_run(
        session, spec, segments=["value_shopper", "skeptic"],
        provider=provider, run_id="run_first",
    )
    session.commit()
    assert first and all(a.basis == "generated" for a in first.values())

    second, _refs, _warnings = library.ensure_for_run(
        session, spec, segments=["value_shopper", "skeptic"], provider=provider
    )
    session.commit()
    assert second and all(a.basis == "cached" for a in second.values())
    assert all(a.version == 1 for a in second.values())
    assert len(provider.archetype_calls) == 2, "the second lookup must make no model call"

    # And a persona derived from the reused archetype says so.
    personas = PersonaFactory().build(seed=3, count=8, archetypes=second)
    enriched = [p for p in personas if p.segment in second]
    assert enriched
    assert {p.derivation["archetype_basis"] for p in enriched} == {"cached"}


def test_the_lookup_key_is_normalised_so_casing_cannot_split_the_library(session):
    library = ArchetypeLibrary()
    assert archetype_key("Plumbing", "Cape Town", "value_shopper") == archetype_key(
        "  plumbing ", "cape   town", "value_shopper"
    )

    provider = ArchetypeProvider()
    made, _ = library.get_or_create(
        session, industry="Plumbing", region="Cape Town", segment="value_shopper",
        provider=provider, run_id="run_a",
    )
    session.commit()
    assert made is not None

    again, reused = library.get_or_create(
        session, industry="plumbing", region="cape town", segment="value_shopper"
    )
    session.commit()
    assert reused is True
    assert again is not None and again.archetype_id == made.archetype_id
    assert len(list(session.execute(select(PersonaArchetypeRow)).scalars())) == 1


# --------------------------------------------------------------------------- #
# The bill
# --------------------------------------------------------------------------- #


def test_the_archetype_call_appears_in_cost_under_its_own_purpose(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    service = RunService()

    run_id = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, run_id)

    cost = service.get_cost(session, run_id)
    by_purpose = {row["purpose"]: row for row in cost["by_purpose"]}
    assert "persona_archetype" in by_purpose, (
        "an archetype is an LLM call and must be visible on the bill"
    )
    assert by_purpose["persona_archetype"]["calls"] == 6
    assert by_purpose["persona_archetype"]["total_tokens"] > 0
    # The price table is unset, so the cost is unknown, never 0.0.
    assert by_purpose["persona_archetype"]["cost_usd"] is None
    assert by_purpose["agent_turn"]["calls"] == 8


def test_a_cached_archetype_is_not_charged_for_again(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    service = RunService()

    warm = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, warm)

    second = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, second)

    cost = service.get_cost(session, second)
    purposes = {row["purpose"] for row in cost["by_purpose"]}
    assert "persona_archetype" not in purposes, (
        "an archetype served from the library must not produce a ledger row"
    )
    assert cost["totals"]["llm_calls"] == 9  # 8 agent turns + the overview, no archetype


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_the_same_seed_and_archetype_give_the_same_population(session):
    library = ArchetypeLibrary()
    provider = ArchetypeProvider()
    archetype, _ = library.get_or_create(
        session, industry=INDUSTRY, region=REGION, segment="value_shopper",
        provider=provider, run_id="run_x",
    )
    session.commit()

    a = PersonaFactory().build(seed=11, count=12, archetypes={"value_shopper": archetype})
    b = PersonaFactory().build(seed=11, count=12, archetypes={"value_shopper": archetype})
    assert a == b
    assert [p.persona_id for p in a] == [p.persona_id for p in b]

    enriched = [p for p in a if p.segment == "value_shopper"]
    assert enriched, "the sample must contain an enriched persona"
    for persona in enriched:
        assert persona.derivation["version"] == "v2"
        assert persona.derivation["archetype_id"] == archetype.archetype_id
        assert persona.derivation["archetype_version"] == 1
        assert "age_band" in persona.attributes
        assert REGION in json.dumps(persona.attributes)


def test_personas_of_one_segment_are_not_all_identical(session):
    """Unique consumers, not one consumer repeated: the picks vary per slot."""
    library = ArchetypeLibrary()
    provider = ArchetypeProvider()
    archetype, _ = library.get_or_create(
        session, industry=INDUSTRY, region=REGION, segment="value_shopper",
        provider=provider, run_id="run_y",
    )
    session.commit()

    personas = [
        p
        for p in PersonaFactory().build(seed=5, count=40, archetypes={"value_shopper": archetype})
        if p.segment == "value_shopper"
    ]
    assert len({p.attributes["age_band"] for p in personas}) > 1
    assert len({p.attributes["first_objection"] for p in personas}) > 1
    # And they still carry the segment's own traits, so enrichment adds rather
    # than replaces.
    assert {p.attributes["risk_appetite"] for p in personas} == {"low"}


def test_a_regenerated_archetype_changes_the_population(session, provider, monkeypatch):
    """The version is what makes an old run reproducible, so it must matter."""
    monkeypatch.setenv("SEARCH_MODE", "off")
    service = RunService()

    first = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, first)
    ids_before = _persona_ids(service, session, first)

    # Age every archetype past its TTL, and the synthesis with it.
    past = datetime.now(timezone.utc) - timedelta(days=1)
    for row in session.execute(select(PersonaArchetypeRow)).scalars():
        row.expires_at = past
    for row in session.execute(select(KnowledgeEntry)).scalars():
        row.expires_at = past
    session.commit()

    second = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, second)

    assert len(provider.archetype_calls) == 12, "an expired archetype is regenerated"
    versions = {row.version for row in session.execute(select(PersonaArchetypeRow)).scalars()}
    assert versions == {2}, "a regeneration bumps the version"
    assert _persona_ids(service, session, second) != ids_before, (
        "a regenerated archetype is a different population from the same seed, "
        "which is why the run records the version it used"
    )

    record = service.to_record(service.get(session, second))
    assert {ref.version for ref in record.archetypes} == {2}


def test_a_run_records_the_archetype_versions_it_used(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    service = RunService()
    run_id = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, run_id)

    record = service.to_record(service.get(session, run_id))
    assert record.industry == INDUSTRY and record.region == REGION
    assert len(record.archetypes) == 6
    for ref in record.archetypes:
        assert ref.version == 1
        assert ref.basis in ("cached", "generated")
        assert ref.evidence, "an archetype must name the knowledge entries behind it"

    # And it is on the stored spec, so the run can be re-read later.
    run = service.get(session, run_id)
    assert len(run.spec["archetypes"]) == 6
    assert run.spec["industry"] == INDUSTRY


# --------------------------------------------------------------------------- #
# No industry and no region: exactly the old behaviour
# --------------------------------------------------------------------------- #


def test_a_run_with_no_industry_or_region_behaves_exactly_as_before(session, provider):
    """Checked against the derivation message by hand, not against a memory."""
    service = RunService()
    run_id = _create(service, session)  # no industry, no region
    _execute(service, session, run_id)

    assert provider.archetype_calls == []
    assert session.execute(select(PersonaArchetypeRow)).scalars().all() == []
    assert session.execute(select(KnowledgeEntry)).scalars().all() == []

    cost = service.get_cost(session, run_id)
    assert {row["purpose"] for row in cost["by_purpose"]} == {"agent_turn", "overview"}
    record = service.to_record(service.get(session, run_id))
    assert record.archetypes == [] and record.industry is None and record.region is None

    # The v1 message, recomputed here: same seed, same segment, same slot.
    digest = hmac.new(
        b"7", b"synthsim/persona/v1/value_shopper/0", hashlib.sha256
    ).digest()
    expected_id = hashlib.sha256(digest).hexdigest()[:16]
    assert expected_id in _persona_ids(service, session, run_id)


def test_an_industry_without_a_region_uses_no_archetype(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    service = RunService()
    run_id = _create(service, session, industry=INDUSTRY)  # region missing
    _execute(service, session, run_id)
    assert provider.archetype_calls == []
    assert service.to_record(service.get(session, run_id)).archetypes == []


def test_an_unenriched_persona_still_carries_the_v1_derivation():
    personas = PersonaFactory().build(seed=9, count=3)
    for persona in personas:
        assert persona.derivation["version"] == DERIVATION_VERSION
        assert "archetype_id" not in persona.derivation
        assert "age_band" not in persona.attributes


# --------------------------------------------------------------------------- #
# Failure, and the cap
# --------------------------------------------------------------------------- #


def test_a_model_failure_does_not_fail_the_run(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    provider.fail_archetype = True
    service = RunService()

    run_id = _create(service, session, industry=INDUSTRY, region=REGION)
    _execute(service, session, run_id)

    run = service.get(session, run_id)
    assert run.status == "succeeded"
    assert provider.archetype_calls, "the call was attempted"
    assert session.execute(select(PersonaArchetypeRow)).scalars().all() == []

    trace = service.get_trace(session, run_id)
    assert any("no persona archetype was available" in w for w in trace.warnings), (
        "the trace must say the panel carries no occupation context rather than "
        "leaving a reader to infer it"
    )
    # The panel is still complete, derived exactly as it was before archetypes.
    assert len(_persona_ids(service, session, run_id)) == 8
    cost = service.get_cost(session, run_id)
    assert {row["purpose"] for row in cost["by_purpose"]} == {"agent_turn", "overview"}


def test_the_per_run_cap_is_honoured_and_said_out_loud(session, provider, monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "off")
    monkeypatch.setenv("ARCHETYPE_MAX_PER_RUN", "2")
    from synthsim import config as config_module

    config_module.reset_settings_cache()
    try:
        service = RunService()
        run_id = _create(service, session, industry=INDUSTRY, region=REGION)
        _execute(service, session, run_id)

        assert len(provider.archetype_calls) == 2
        assert len(service.to_record(service.get(session, run_id)).archetypes) == 2
        trace = service.get_trace(session, run_id)
        assert sum("no persona archetype was looked up" in w for w in trace.warnings) == 4
        assert sum("no persona archetype was available" in w for w in trace.warnings) == 0
    finally:
        config_module.reset_settings_cache()


# --------------------------------------------------------------------------- #
# What an archetype contains, and what it must not
# --------------------------------------------------------------------------- #


def test_an_archetype_carries_the_extensive_attribute_families(session):
    library = ArchetypeLibrary()
    provider = ArchetypeProvider()
    archetype, _ = library.get_or_create(
        session, industry=INDUSTRY, region=REGION, segment="skeptic",
        provider=provider, run_id="run_z",
    )
    session.commit()

    assert archetype is not None
    attributes = archetype.attributes
    for field in ATTRIBUTE_FIELDS:
        assert field in attributes and len(attributes[field]) >= 1, field
    assert attributes["role_title"] == "plumbing tradesperson"
    assert REGION in attributes["role_summary"]
    assert attributes["not_applicable"]
    # It is stored with the evidence that informed it, and how it was made.
    assert archetype.basis == "generated"
    assert archetype.evidence
    entry = session.get(KnowledgeEntry, archetype.evidence[0])
    assert entry.kind == KNOWLEDGE_CONTEXT_SYNTHESIS
    assert entry.content["attributes"]["role_title"] == "plumbing tradesperson"
    assert entry.source == "llm"


def test_identifying_data_never_reaches_an_archetype_or_a_knowledge_entry(session):
    """A model that volunteers a name and a number must not get it stored."""
    library = ArchetypeLibrary()

    def _dirty(prompt: str) -> dict:
        payload = _payload_for(prompt)
        payload["role_summary"] = (
            "Ask for John Smith on +27 82 123 4567, or email john.smith@example.com."
        )
        payload["recurring_frustrations"] = [
            "Mr Thabo Nkosi never returns the van on time",
            "the wholesaler closes at three",
            "traffic between jobs",
            "quoting is guesswork",
        ]
        return payload

    archetype, _ = library.get_or_create(
        session, industry=INDUSTRY, region=REGION, segment="skeptic",
        provider=ArchetypeProvider(payload=_dirty), run_id="run_dirty",
    )
    session.commit()

    assert archetype is not None
    stored = json.dumps(archetype.attributes)
    for needle in ("John Smith", "Thabo Nkosi", "123 4567", "john.smith@example.com", "82 123"):
        assert needle not in stored, f"{needle!r} reached a persona archetype"

    entry = session.execute(select(KnowledgeEntry)).scalars().one()
    assert "John Smith" not in json.dumps(entry.content)
    assert "82 123" not in json.dumps(entry.content)

    # And the personas drawn from it carry none of it either.
    personas = PersonaFactory().build(seed=2, count=10, archetypes={"skeptic": archetype})
    rendered = json.dumps([p.model_dump() for p in personas])
    assert "John Smith" not in rendered and "82 123" not in rendered
    # The material that is not identifying survives.
    assert REGION in rendered


def test_clean_attributes_drops_what_it_cannot_use_and_says_so():
    cleaned = clean_attributes(
        {
            "role_title": "plumber",
            "age_bands": ["25 to 34", "35 to 44"],
            "tools_and_systems": [{"name": "a van"}, "a phone"],
            "measured_on": [],
            "weird": 12,
            "nested": {"a": 1},
        }
    )
    assert cleaned["role_title"] == "plumber"
    assert cleaned["age_bands"] == ["25 to 34", "35 to 44"]
    assert cleaned["tools_and_systems"] == ["a phone"]
    assert sorted(cleaned["dropped_fields"]) == ["measured_on", "nested", "tools_and_systems", "weird"]


def test_the_prompt_forbids_names_dashes_and_any_claim_of_accuracy():
    prompt = build_prompt(
        industry=INDUSTRY, region=REGION, segment="value_shopper",
        grounding={"snippets": [{"title": "t", "snippet": "s"}]},
    )
    assert "Do not name anyone" in prompt
    assert "no em dashes or en dashes" in prompt or "em dashes" in prompt
    assert "not accurate, predictive" in prompt or "predictive" in prompt
    # The grounding is labelled as unverified rather than as fact.
    assert "unverified" in prompt
    # Nothing about the ask leaks an em dash or an en dash into what we send.
    assert "—" not in prompt and "–" not in prompt


def test_the_prompt_scrubs_a_name_typed_into_the_subject():
    prompt = build_prompt(
        industry="plumbing (ask for John Smith)",
        region=REGION,
        segment="skeptic",
    )
    assert "John Smith" not in prompt
    assert "[redacted]" in prompt


# --------------------------------------------------------------------------- #
# Grounding: the archetype rests on material the provider already returned
# --------------------------------------------------------------------------- #


class FakeSearch:
    """A configured provider adapter, counting how often it is asked."""

    name = "brave"
    enabled = True
    unavailable_reason = None

    def __init__(self) -> None:
        self.calls: list[str] = []

    def search(self, query, limit=5):  # noqa: ANN001
        from synthsim.interfaces import SearchResult

        self.calls.append(query)
        return [
            SearchResult(
                title="Cape Town plumbing market",
                url="https://example.com/market",
                snippet="Registered plumbers in the Western Cape report long travel times.",
            )
        ]

    def health(self) -> dict:
        return {"ok": True, "adapter": self.name}


def test_an_archetype_is_grounded_in_cached_search_results(session, provider):
    """The retrieved material is put in front of the model and named as evidence.

    One search per region, not per segment: six panels of one place should stand
    on the same material, and asking six times would be six provider calls for
    one answer. It goes through the knowledge cache, so a repeat is free.
    """
    from synthsim import config as config_module
    from synthsim.knowledge import CachedSearchAdapter, KnowledgeCache

    cache = KnowledgeCache(config_module.get_settings(), session=session, run_id="run_g")
    search = FakeSearch()
    adapter = CachedSearchAdapter(search, cache)

    spec = RunService().create_payload_to_spec(
        {"seed": 1, "persona_count": 12, "rounds": 1, "industry": INDUSTRY,
         "region": REGION, "seeds": {"texts": ["x"]}},
        session=session,
    )
    archetypes, refs, warnings = ArchetypeLibrary().ensure_for_run(
        session, spec, segments=["value_shopper", "skeptic", "brand_loyalist"],
        provider=provider, run_id="run_g", cache=cache, search=adapter,
    )
    session.commit()

    assert len(search.calls) == 1, "one query per region, not one per segment"
    assert len(archetypes) == 3
    assert warnings == []

    prompt = provider.archetype_prompts[0]
    assert "Cape Town plumbing market" in prompt
    assert "unverified" in prompt, "retrieved snippets must not be presented as fact"

    for ref in refs:
        kinds = {session.get(KnowledgeEntry, entry_id).kind for entry_id in ref.evidence}
        assert kinds == {"search_result_set", "context_synthesis"}, (
            "an archetype must name both the material it was given and the "
            f"synthesis it produced: {ref.evidence}"
        )


def test_grounding_is_absent_when_no_provider_is_configured(session, provider):
    """No provider means no evidence, and the archetype says so by naming none."""
    spec = RunService().create_payload_to_spec(
        {"seed": 1, "persona_count": 8, "rounds": 1, "industry": INDUSTRY,
         "region": REGION, "seeds": {"texts": ["x"]}},
        session=session,
    )
    _archetypes, refs, _warnings = ArchetypeLibrary().ensure_for_run(
        session, spec, segments=["skeptic"], provider=provider, run_id="run_n", search=None
    )
    session.commit()
    assert len(refs) == 1
    kinds = {session.get(KnowledgeEntry, entry_id).kind for entry_id in refs[0].evidence}
    assert kinds == {"context_synthesis"}
