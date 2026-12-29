"""Audience categories suggested from the prompt, and what they cost.

Three properties, and each is the reason the feature exists:

* a **suggestion step** that asks the model for categories for *this* concept and
  returns them for the customer to edit;
* a **cache** in ``knowledge_entries`` under a normalised key, so the same
  subject, trade and region is not paid for twice, with ``basis`` saying which
  happened;
* a **fallback that always works** (the six) with the reason stated, and a
  **refusal** of anything that looks like it is naming people rather than
  categories.

Plus the cost consequence: a category with no archetype for a trade and place is
synthesised on the first run for that pair, and the reservation accounts for it.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import select

from synthsim.interfaces import LLMResponse
from synthsim.models import KNOWLEDGE_CONTEXT_SYNTHESIS, KnowledgeEntry
from synthsim.persona import DEFAULT_SEGMENTS
from synthsim.schemas import TokenUsage
from synthsim.segments import (
    AUDIENCE_PURPOSE,
    BASIS_CACHED,
    BASIS_FALLBACK,
    BASIS_GENERATED,
    REASON_NO_MODEL,
    REASON_REFUSED,
    REASON_UNUSABLE,
    AudienceSuggester,
    build_audience_prompt,
    clean_categories,
    known_archetype_segments,
    new_archetype_names,
)
from synthsim.service import RunService
from tests.conftest import FailingLLMProvider, StubLLMProvider

SUBJECT = "Northwind Cold Brew, a subscription cold-brew service at R250 a month."


def _categories_payload(names: list[str] | None = None) -> dict:
    names = names or [
        "budget-conscious commuter",
        "convenience-first office worker",
        "health-focused switcher",
        "habitual cafe regular",
        "price-led bulk buyer",
    ]
    return {
        "categories": [
            {"name": name, "description": f"People who are {name} and care about the price.", "weight": 1.0}
            for name in names
        ]
    }


class AudienceProvider(StubLLMProvider):
    """A stub that answers the audience prompt, and counts the calls it made."""

    def __init__(self, *, payload=None, text: str | None = None) -> None:
        super().__init__()
        self.audience_calls: list[str] = []
        self.audience_prompts: list[str] = []
        self._payload = payload
        self._text = text

    def complete(self, prompt, params, ctx):  # noqa: ANN001
        if ctx.purpose != AUDIENCE_PURPOSE:
            return super().complete(prompt, params, ctx)
        self.audience_calls.append(ctx.agent_id)
        self.audience_prompts.append(prompt)
        text = self._text
        if text is None:
            payload = self._payload(prompt) if callable(self._payload) else self._payload
            text = json.dumps(payload or _categories_payload())
        return LLMResponse(
            text=text,
            usage=TokenUsage(
                provider=self.name,
                model=self.model,
                model_digest=self.digest,
                prompt_tokens=len(prompt) // 4,
                completion_tokens=len(text) // 4,
                total_tokens=(len(prompt) + len(text)) // 4,
                latency_ms=3.0,
                cost_usd=None,
            ),
        )


# --------------------------------------------------------------------------- #
# The suggestion, and its cache
# --------------------------------------------------------------------------- #


def test_a_suggestion_is_generated_then_reused_without_a_second_call(session):
    provider = AudienceProvider()
    suggester = AudienceSuggester()

    first = suggester.suggest(session, subject=SUBJECT, provider=provider)
    assert first.basis == BASIS_GENERATED
    assert 4 <= len(first.categories) <= 8
    assert len(provider.audience_calls) == 1
    # Metered: the call's tokens are reported, not left unaccounted.
    assert first.usage is not None and first.usage.total_tokens > 0
    assert first.usage.estimated is False

    second = suggester.suggest(session, subject=SUBJECT, provider=provider)
    assert second.basis == BASIS_CACHED
    assert len(provider.audience_calls) == 1, "a cache hit makes no model call"
    assert second.usage is None
    assert [c.name for c in second.categories] == [c.name for c in first.categories]

    rows = list(session.execute(select(KnowledgeEntry)).scalars())
    assert [r.kind for r in rows] == [KNOWLEDGE_CONTEXT_SYNTHESIS]
    assert rows[0].scope["topic"] == "audience_categories"


def test_the_cache_key_is_normalised_so_casing_and_word_order_do_not_pay_twice(session):
    provider = AudienceProvider()
    suggester = AudienceSuggester()
    first = suggester.suggest(session, subject="Cold Brew For Commuters", provider=provider)
    second = suggester.suggest(session, subject="commuters cold brew for", provider=provider)
    assert first.basis == BASIS_GENERATED
    assert second.basis == BASIS_CACHED
    assert len(provider.audience_calls) == 1


def test_a_different_concept_is_not_served_from_the_cache(session):
    provider = AudienceProvider()
    suggester = AudienceSuggester()
    suggester.suggest(session, subject=SUBJECT, provider=provider)
    other = suggester.suggest(session, subject="A diesel bakkie for weekend farmers", provider=provider)
    assert other.basis == BASIS_GENERATED
    assert len(provider.audience_calls) == 2


def test_the_prompt_asks_for_population_level_categories_only():
    prompt = build_audience_prompt(SUBJECT, "plumbing", "Cape Town")
    assert SUBJECT in prompt
    assert "plumbing" in prompt and "Cape Town" in prompt
    assert "Between 4 and 8 categories" in prompt
    assert "Never name a person" in prompt
    assert "population" in prompt


# --------------------------------------------------------------------------- #
# The refusal, and the fallback
# --------------------------------------------------------------------------- #


def test_a_reply_that_names_people_is_refused_rather_than_shown(session):
    """A category that names people must never reach a panel."""
    naming = {
        "categories": [
            {"name": "Mr Thabo Nkosi", "description": "Ask for Riaan about the coffee.", "weight": 1.0},
            {"name": "budget-conscious commuter", "description": "Watches the monthly cost.", "weight": 1.0},
            {"name": "convenience-first worker", "description": "Short on time in the morning.", "weight": 1.0},
        ]
    }
    provider = AudienceProvider(payload=naming)
    result = AudienceSuggester().suggest(session, subject=SUBJECT, provider=provider)

    # Three usable categories is below the floor of four, so the whole reply is
    # not shown: the six are, and the run says why.
    assert result.basis == BASIS_FALLBACK
    assert result.reason == REASON_REFUSED
    assert any("Thabo Nkosi" in r or "Riaan" in r for r in result.refused)
    assert not any("Thabo" in c.name for c in result.categories)
    names = {c.name for c in result.categories}
    assert names == {s.name for s in DEFAULT_SEGMENTS}


def test_a_category_that_names_people_is_dropped_and_the_rest_kept(session):
    payload = _categories_payload(
        [
            "Mr Thabo Nkosi",
            "budget-conscious commuter",
            "convenience-first office worker",
            "health-focused switcher",
            "habitual cafe regular",
            "price-led bulk buyer",
        ]
    )
    provider = AudienceProvider(payload=payload)
    result = AudienceSuggester().suggest(session, subject=SUBJECT, provider=provider)
    assert result.basis == BASIS_GENERATED
    assert not any("Thabo" in c.name for c in result.categories)
    assert len(result.refused) == 1


def test_a_narrow_demographic_slice_is_refused(session):
    payload = _categories_payload(
        [
            "34-year-old Sandton commuter",
            "budget-conscious commuter",
            "convenience-first office worker",
            "health-focused switcher",
            "habitual cafe regular",
        ]
    )
    provider = AudienceProvider(payload=payload)
    result = AudienceSuggester().suggest(session, subject=SUBJECT, provider=provider)
    assert not any("34" in c.name for c in result.categories)
    assert any("narrow demographic slice" in r for r in result.refused)


def test_no_model_reachable_falls_back_to_the_six_and_says_so(session):
    result = AudienceSuggester().suggest(session, subject=SUBJECT, provider=FailingLLMProvider())
    assert result.basis == BASIS_FALLBACK
    assert result.reason == REASON_NO_MODEL
    assert {c.name for c in result.categories} == {s.name for s in DEFAULT_SEGMENTS}
    assert result.categories, "the panel is never empty"


def test_an_unparseable_reply_falls_back_to_the_six(session):
    provider = AudienceProvider(text="I would rather not answer that in JSON.")
    result = AudienceSuggester().suggest(session, subject=SUBJECT, provider=provider)
    assert result.basis == BASIS_FALLBACK
    assert result.reason == REASON_UNUSABLE
    assert {c.name for c in result.categories} == {s.name for s in DEFAULT_SEGMENTS}


def test_too_few_categories_falls_back(session):
    provider = AudienceProvider(payload=_categories_payload(["one shopper", "another shopper"]))
    result = AudienceSuggester().suggest(session, subject=SUBJECT, provider=provider)
    assert result.basis == BASIS_FALLBACK
    assert result.reason == REASON_UNUSABLE


def test_clean_categories_normalises_weights_and_bounds_the_count():
    kept, refused = clean_categories(
        {
            "categories": [
                {"name": f"category {i}", "description": "who they are", "weight": weight}
                for i, weight in enumerate([0.01, 1.0, 99.0, None, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            ]
        }
    )
    assert refused == []
    assert len(kept) == 8, "never more than the maximum"
    assert kept[0].weight == 0.1, "a weight below the floor is clamped, not dropped"
    assert kept[2].weight == 5.0
    assert kept[3].weight == 1.0, "an unparseable weight is neutral, not zero"


def test_an_empty_subject_falls_back_without_calling_anything(session):
    provider = AudienceProvider()
    result = AudienceSuggester().suggest(session, subject="   ", provider=provider)
    assert result.basis == BASIS_FALLBACK
    assert provider.audience_calls == []


# --------------------------------------------------------------------------- #
# The cost consequence
# --------------------------------------------------------------------------- #


def test_new_archetype_names_is_empty_without_a_trade_and_place(session, settings):
    assert new_archetype_names(session, settings, industry=None, region=None, segments=["a"]) == []
    assert new_archetype_names(session, settings, industry="plumbing", region=None, segments=["a"]) == []
    assert new_archetype_names(session, settings, industry=None, region="Cape Town", segments=["a"]) == []
    # With both, and an empty library, every category would be synthesised.
    assert known_archetype_segments(
        session, settings, industry="plumbing", region="Cape Town", segments=["a", "b"]
    ) == ([], ["a", "b"])
