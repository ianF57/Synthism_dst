"""The subject-facing claim families: objections, highlights, intent, contrast.

The report used to be able to say only what the panel did structurally ("reply
was the most frequent action", "the term 'heritage' recurs across 225 turns")
and never what it objected to, what landed, or what agents said they would do.
These families are deterministic cue readers, so they are tested on hand-built
traces where every match is readable by eye rather than on model output.
"""

from __future__ import annotations

from synthsim.report import ReportBuilder
from synthsim.schemas import AgentTurn, EngineInfo, Round, Trace

ALLOWED_KINDS = {
    "objection",
    "highlight",
    "intent",
    "contrast",
    "phrase",
    "volume",
    "action",
    "stance",
    "structure",
    "social",
    "generic",
}


def turn(n, segment, content, *, round_index=0, action="post", agent=None):
    agent_id = agent or f"a{n:02d}"
    return AgentTurn(
        round=round_index,
        turn=n,
        agent_id=agent_id,
        persona_id=agent_id,
        segment=segment,
        action=action,
        content=content,
        references=[],
    )


def trace_of(turns):
    return Trace(
        run_id="run_subject",
        engine=EngineInfo(name="reference"),
        seed=1,
        persona_count=len({t.agent_id for t in turns}),
        rounds=[Round(index=0, turns=list(turns))],
    )


def build(turns):
    return ReportBuilder().build(trace_of(turns))


# --------------------------------------------------------------------------- #
# Objections
# --------------------------------------------------------------------------- #


def test_objections_are_grouped_by_class_and_cite_the_matching_turns():
    turns = [
        turn(0, "value", "Honestly it is too expensive for what it is."),
        turn(1, "value", "The price point is high and I cannot afford this."),
        turn(2, "skeptic", "The setup is a bit confusing to me."),
        turn(3, "skeptic", "Confusing, and unclear how it works."),
        turn(4, "fan", "I love the design."),
    ]
    report = build(turns)
    objections = [c for c in report.claims if c.kind == "objection"]

    # Two classes, two turns each: both are reported, alphabetical first.
    assert len(objections) == 2
    assert "clarity" in objections[0].text
    assert "2 of 5 turns" in objections[0].text
    assert "most often as \"confusing\"" in objections[0].text
    assert "price" in objections[1].text
    # Every citation points at a turn that really carries the cue.
    for claim in objections:
        assert claim.evidence
        for ev in claim.evidence:
            assert ev.quote
    assert {ev.ref.turn for ev in objections[0].evidence} == {2, 3}
    assert {ev.ref.turn for ev in objections[1].evidence} == {0, 1}


def test_no_objection_claim_when_no_cue_matches():
    turns = [
        turn(0, "a", "It looks pleasant and useful."),
        turn(1, "b", "A tidy design."),
    ]
    report = build(turns)
    assert [c for c in report.claims if c.kind == "objection"] == []


# --------------------------------------------------------------------------- #
# What landed
# --------------------------------------------------------------------------- #


def test_highlight_claim_names_the_detail_the_praise_mentions():
    turns = [
        turn(0, "a", "I love the heritage line, it is exactly what I want."),
        turn(1, "b", "I love the heritage line too."),
        turn(2, "c", "The heritage line is exactly what I want."),
        turn(3, "d", "Great price."),
        turn(4, "e", "Great, I like it."),
        turn(5, "f", "Smart design, appealing."),
    ]
    report = build(turns)
    highlights = [c for c in report.claims if c.kind == "highlight"]

    assert len(highlights) == 1
    assert "6 turns react positively" in highlights[0].text
    assert "\"heritage line\"" in highlights[0].text
    assert highlights[0].evidence
    assert any("cue-phrase list" in caveat for caveat in highlights[0].caveats)


def test_no_highlight_claim_from_a_single_positive_turn():
    turns = [turn(0, "a", "I love it."), turn(1, "b", "It exists.")]
    report = build(turns)
    assert [c for c in report.claims if c.kind == "highlight"] == []


# --------------------------------------------------------------------------- #
# Stated intent
# --------------------------------------------------------------------------- #


def test_intent_claims_report_both_directions_when_present():
    turns = [
        turn(0, "a", "Sign me up, I would buy this."),
        turn(1, "b", "I'd try it for sure."),
        turn(2, "c", "I'd pass on this one."),
        turn(3, "d", "No thanks, not interested."),
        turn(4, "e", "Interesting, tell me more."),
    ]
    report = build(turns)
    intents = [c for c in report.claims if c.kind == "intent"]

    assert len(intents) == 2
    assert "try or buy" in intents[0].text
    assert "2 of 5 turns" in intents[0].text
    assert "would pass" in intents[1].text
    for claim in intents:
        assert claim.evidence
        assert any("not a purchase" in caveat for caveat in claim.caveats)


def test_intent_claim_is_omitted_below_the_threshold():
    turns = [
        turn(0, "a", "I would buy this."),
        turn(1, "b", "Talking about the weather."),
        turn(2, "c", "Also the weather."),
    ]
    report = build(turns)
    assert [c for c in report.claims if c.kind == "intent"] == []


# --------------------------------------------------------------------------- #
# Segment contrast
# --------------------------------------------------------------------------- #


def test_contrast_names_the_segment_driving_a_signal():
    turns = [
        turn(0, "value", "too expensive"),
        turn(1, "value", "overpriced, cannot afford"),
        turn(2, "value", "not worth the price"),
        turn(3, "value", "expensive for what it is"),
        turn(4, "fan", "I would buy this now."),
        turn(5, "fan", "Sign me up."),
    ]
    report = build(turns)
    contrasts = [c for c in report.claims if c.kind == "contrast"]

    assert len(contrasts) == 1
    assert "The 'value' segment drives" in contrasts[0].text
    assert "4 of the 4 such turns" in contrasts[0].text
    assert {ev.ref.turn for ev in contrasts[0].evidence} == {0, 1, 2, 3}


def test_no_contrast_claim_when_a_signal_is_split_across_segments():
    turns = [
        turn(0, "value", "too expensive"),
        turn(1, "value", "not worth it"),
        turn(2, "premium", "too expensive"),
        turn(3, "premium", "overpriced"),
    ]
    report = build(turns)
    assert [c for c in report.claims if c.kind == "contrast"] == []


# --------------------------------------------------------------------------- #
# Recurring phrases
# --------------------------------------------------------------------------- #


def test_phrase_claims_exclude_background_vocabulary():
    turns = []
    for i in range(10):
        extra = " The caramel swirl is a nice touch." if i in (3, 5, 7) else ""
        turns.append(turn(i, "seg", f"Heritage is the whole story here.{extra}"))
    report = build(turns)
    phrases = [c for c in report.claims if c.kind == "phrase"]

    assert any("caramel swirl" in c.text for c in phrases)
    assert all("heritage" not in c.text.lower() for c in phrases)


# --------------------------------------------------------------------------- #
# Quotes, kinds and the Markdown export
# --------------------------------------------------------------------------- #


def test_every_built_quote_is_a_literal_substring_of_its_turn():
    turns = [
        turn(0, "value", "It is too expensive, and that is the whole story."),
        turn(1, "skeptic", "Confusing to set up."),
    ]
    trace = trace_of(turns)
    report = ReportBuilder().build(trace)
    checked = 0
    for claim in report.claims:
        for ev in claim.evidence:
            cited = trace.find_turn(ev.ref)
            assert cited is not None
            assert ev.quote is not None
            assert ev.quote in cited.content
            checked += 1
    assert checked, "expected at least one citation to check"


def test_a_quote_that_is_not_in_the_cited_turn_is_a_build_error():
    turns = [
        turn(0, "value", "It is too expensive, and that is the whole story."),
        turn(1, "skeptic", "Confusing to set up."),
    ]
    trace = trace_of(turns)
    builder = ReportBuilder()
    report = builder.build(trace)

    doctored = report.model_copy(deep=True)
    doctored.claims[0].evidence[0].quote = "words this turn never said"
    problems = builder.verify_traceability(doctored, trace)
    assert [p["problem"] for p in problems] == ["quote_not_in_turn"]
    assert problems[0]["claim_id"] == doctored.claims[0].claim_id


def test_claims_carry_a_family_and_subject_families_lead():
    turns = [
        turn(0, "value", "It is too expensive, honestly."),
        turn(1, "fan", "I love the caramel swirl."),
        turn(2, "value", "I would buy it anyway."),
    ]
    report = build(turns)
    kinds = [c.kind for c in report.claims]
    assert set(kinds) <= ALLOWED_KINDS
    assert "objection" in kinds
    # Subject findings are emitted before the mechanical families.
    assert kinds.index("objection") < kinds.index("volume")


def test_markdown_sections_findings_by_family():
    turns = [
        turn(0, "value", "It is too expensive, and I would pass on it."),
        turn(1, "value", "Overpriced for what it is, I would pass too."),
        turn(2, "fan", "I love the caramel swirl."),
    ]
    report = build(turns)
    markdown = ReportBuilder().to_markdown(report)

    assert "## Claims" in markdown
    assert "### Objections" in markdown
    assert "### Stated intent" in markdown
    assert "### How the panel behaved" in markdown
    assert "#### C1" in markdown
