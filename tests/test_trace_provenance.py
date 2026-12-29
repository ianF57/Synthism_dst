"""Trace provenance: what the model was shown is recorded per turn."""

from __future__ import annotations

import hashlib

from synthsim.engine.reference import ReferenceEngineAdapter
from synthsim.evaluation.context import manifest_integrity, source_span_contains
from synthsim.interfaces import LLMResponse, ModelInfo, RunContext
from synthsim.persona import PersonaFactory
from synthsim.schemas import (
    RunParameters,
    RunSpec,
    SeedItem,
    TokenUsage,
)
from synthsim.search import NullSearchAdapter


class RecordingProvider:
    name = "recording"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def describe(self) -> ModelInfo:
        return ModelInfo(provider=self.name, model="recording-1", digest="rec1")

    def complete(self, prompt, params, ctx):
        self.prompts.append(prompt)
        text = "ACTION: post\nTEXT: A grounded response.\nSTANCE: 1"
        usage = TokenUsage(
            provider=self.name,
            model="recording-1",
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=4,
            total_tokens=max(5, len(prompt) // 4 + 4),
            latency_ms=1.0,
        )
        return LLMResponse(text=text, usage=usage)


class SearchStub:
    name = "stub-search"
    enabled = True
    unavailable_reason = None

    def search(self, query: str, limit: int = 5):
        from synthsim.interfaces import SearchResult

        return [
            SearchResult(
                title="Coffee subscription market",
                url="https://example.test/market",
                snippet="The subscription coffee market grew in 2025.",
                score=1.0,
            )
        ]


def _run(seed_items, search_mode="off", search=None):
    provider = RecordingProvider()
    people = PersonaFactory().build(42, 4)
    spec = RunSpec(
        seed=42,
        persona_count=4,
        rounds=2,
        seed_items=seed_items,
        parameters=RunParameters(platforms=["reddit"]),
    )
    ctx = RunContext(
        run_id="run_prov",
        seed=42,
        personas=people,
        seed_items=seed_items,
        llm=provider,
        search=search or NullSearchAdapter(),
        parameters=spec.parameters,
        search_mode=search_mode,
    )
    return ReferenceEngineAdapter(commit="prov").run(spec, ctx), provider


def test_every_turn_records_sources_prompt_hash_and_tokens():
    source_text = "The annual plan includes a free grinder."
    sheet = {"price": "$12/month", "commitment": "annual"}
    items = [
        SeedItem(id="brief", kind="text", label="brief", text=source_text),
        SeedItem(id="sheet", kind="product_sheet", label="sheet", structured=sheet),
        SeedItem(id="link", kind="url", url="https://example.test/unfetched"),
    ]
    trace, provider = _run(items)
    assert len(provider.prompts) == 8
    for turn in trace.iter_turns():
        assert turn.source_ids == ["brief", "sheet", "link"]
        assert len(turn.source_spans) == 2
        assert turn.prompt_hash is not None and len(turn.prompt_hash) == 64
        assert turn.context_tokens > 0
        # The prompt is the thing hashed, not a reconstruction.
        assert turn.prompt_hash == hashlib.sha256(
            provider.prompts[turn.round * 4 + turn.turn].encode()
        ).hexdigest()
        brief_span = next(span for span in turn.source_spans if span.source_id == "brief")
        assert source_span_contains(brief_span, source_text)
        sheet_span = next(span for span in turn.source_spans if span.source_id == "sheet")
        assert source_span_contains(
            sheet_span, "commitment: annual, price: $12/month"
        )

    integrity = manifest_integrity(trace)
    assert integrity["complete"] is True
    assert integrity["source_coverage"] == 1.0


def test_search_results_become_source_spans_with_urls():
    items = [SeedItem(id="brief", kind="text", label="brief", text="A coffee offer.")]
    trace, _ = _run(items, search_mode="on", search=SearchStub())
    first = next(trace.iter_turns())
    assert first.search_query is not None
    assert first.search_result_count == 1
    assert "search:0" in first.source_ids
    span = next(span for span in first.source_spans if span.source_id == "search:0")
    assert span.url == "https://example.test/market"
    assert span.kind == "search_result"
    assert span.text_sha256 == hashlib.sha256(
        "The subscription coffee market grew in 2025.".encode()
    ).hexdigest()


def test_archetype_version_is_recorded_when_a_persona_uses_one():
    from synthsim.schemas import PersonaArchetype

    archetype = PersonaArchetype(
        archetype_id="arch_1",
        industry="Tech",
        region="Gauteng",
        segment="value_shopper",
        attributes={"role_title": "Developer"},
        basis="cached",
        version=3,
    )
    people = PersonaFactory().build(42, 4, archetypes={"value_shopper": archetype})
    provider = RecordingProvider()
    spec = RunSpec(
        seed=42,
        persona_count=4,
        rounds=1,
        parameters=RunParameters(platforms=["reddit"]),
    )
    ctx = RunContext(
        run_id="run_prov2",
        seed=42,
        personas=people,
        seed_items=[],
        llm=provider,
        search=NullSearchAdapter(),
        parameters=spec.parameters,
        search_mode="off",
    )
    trace = ReferenceEngineAdapter(commit="prov").run(spec, ctx)
    for turn in trace.iter_turns():
        if turn.segment == "value_shopper":
            assert turn.archetype_versions == {"arch_1": 3}
