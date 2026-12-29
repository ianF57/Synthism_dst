"""The message-board mode: boards, feeds, scores and stated stances.

Two promises are asserted here.

1. With ``platforms`` empty, the prompt is byte for byte the prompt this
   engine sent before boards existed. That is what lets the feature ship
   without re-baselining the single-timeline engine, and it is why the legacy
   prompt is written out in full below rather than spot-checked.
2. With boards on, every board assignment, visible score and stated stance is
   derived from the seed and the trace alone, so a report can recount each
   number from the saved run.
"""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from synthsim.engine.boards import PLATFORMS, resolve
from synthsim.engine.reference import BOARD_SPILL_RATE, ReferenceEngineAdapter
from synthsim.interfaces import LLMCallContext, LLMResponse, ModelInfo, RunContext
from synthsim.report import ReportBuilder
from synthsim.schemas import (
    AgentTurn,
    Persona,
    RunParameters,
    RunSpec,
    SeedItem,
    TokenUsage,
)
from synthsim.search import NullSearchAdapter

ALL_BOARDS = ["forum", "microblog", "professional", "visual"]


class BoardStub:
    """A deterministic provider that reads the prompt it is given.

    It answers a post the board has already upvoted with a positive stance and
    a post with no visible upvotes with a negative one. That is deliberate: the
    report's sway claim is supposed to measure exactly this relationship, and a
    stub that ignored the prompt could not tell whether the score reached the
    model at all.
    """

    name = "stub"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def describe(self) -> ModelInfo:
        return ModelInfo(provider=self.name, model="stub-1", digest="stubdigest")

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        self.prompts.append(prompt)
        seed = int(params.extra.get("seed", 0))
        roll = seed % 4
        action = "post" if roll == 0 else "like" if roll == 1 else "reply"
        match = re.search(r"visible score is ([+-]\d+)", prompt)
        stance = 2 if (match and int(match.group(1)) >= 1) else -1
        text = (
            f"ACTION: {action}\n"
            f"TEXT: turn {len(self.prompts)} on the board.\n"
            f"STANCE: {stance}"
        )
        usage = TokenUsage(
            provider=self.name,
            model="stub-1",
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=max(1, len(text) // 4),
            total_tokens=max(2, (len(prompt) + len(text)) // 4),
            latency_ms=1.0,
        )
        return LLMResponse(text=text, usage=usage)


def persona(index: int) -> Persona:
    return Persona(
        persona_id=f"agent{index:02d}",
        segment=["value_shopper", "skeptic", "enthusiast"][index % 3],
        display_name=f"Agent {index}",
        attributes={"seniority": "mid"},
        stance_prior=0.5,
        verbosity=0.5,
    )


def build(seed: int = 7, personas: int = 12, rounds: int = 4, platforms=None, stub=None):
    people = [persona(i) for i in range(personas)]
    spec = RunSpec(
        seed=seed,
        persona_count=personas,
        rounds=rounds,
        parameters=RunParameters(platforms=platforms or []),
    )
    provider = stub or BoardStub()
    ctx = RunContext(
        run_id="run_boards",
        seed=seed,
        personas=people,
        seed_items=spec.seed_items,
        llm=provider,
        search=NullSearchAdapter(),
        parameters=spec.parameters,
    )
    trace = ReferenceEngineAdapter(commit="testcommit").run(spec, ctx)
    return trace, provider


# --------------------------------------------------------------------------- #
# The single-timeline prompt, frozen
# --------------------------------------------------------------------------- #


def test_legacy_prompt_is_byte_for_byte_the_prompt_without_boards():
    """Boards off must not have changed one character of the legacy prompt.

    The expected string is the template as it stood before boards existed. If
    someone edits the shared prompt assembly, this fails before any run does.
    """
    engine = ReferenceEngineAdapter(commit="testcommit")
    p = persona(0)
    feed = [
        AgentTurn(
            round=0,
            turn=0,
            agent_id="agent01",
            persona_id="agent01",
            segment="skeptic",
            action="post",
            content="First take",
        ),
        AgentTurn(
            round=0,
            turn=1,
            agent_id="agent02",
            persona_id="agent02",
            segment="fan",
            action="post",
            content="Second take",
        ),
    ]
    ctx = RunContext(
        run_id="run_boards",
        seed=7,
        personas=[p],
        seed_items=[
            SeedItem(
                id="s1",
                kind="text",
                text="A limited-run sparkling yerba mate.",
                label="brief",
            )
        ],
        llm=BoardStub(),
        search=NullSearchAdapter(),
        parameters=RunParameters(),
    )

    prompt = engine._build_prompt(p, ctx, feed, feed[0], 0, 1)

    expected = (
        "You are participating in a product-research panel. You are a synthetic\n"
        "participant, not a real person. Stay in character.\n"
        "\n"
        "YOUR PROFILE\n"
        "  segment: value_shopper\n"
        "  seniority=mid\n"
        "\n"
        "MATERIAL UNDER DISCUSSION\n"
        "- brief: A limited-run sparkling yerba mate.\n"
        "\n"
        "RECENT FEED (most recent last)\n"
        '  [0.0] skeptic: "First take"\n'
        '  [0.1] fan: "Second take"\n'
        "\n"
        "YOUR TASK\n"
        'You are reacting to skeptic (turn 0.0): "First take"\n'
        "\n"
        "Respond in EXACTLY this two-line format and nothing else:\n"
        "ACTION: one of post, reply, like, dislike, ignore\n"
        "TEXT: one or two sentences in character\n"
        "\n"
        "Round 0, turn 1."
    )
    assert prompt == expected


def test_board_prompt_carries_the_norms_the_scores_and_the_stance_line():
    engine = ReferenceEngineAdapter(commit="testcommit")
    p = persona(0)
    feed = [
        AgentTurn(
            round=0,
            turn=0,
            agent_id="agent01",
            persona_id="agent01",
            segment="skeptic",
            action="post",
            content="First take",
        ),
        AgentTurn(
            round=0,
            turn=1,
            agent_id="agent02",
            persona_id="agent02",
            segment="fan",
            action="post",
            content="Second take",
        ),
    ]
    ctx = RunContext(
        run_id="run_boards",
        seed=7,
        personas=[p],
        seed_items=[],
        llm=BoardStub(),
        search=NullSearchAdapter(),
        parameters=RunParameters(),
    )

    prompt = engine._build_prompt(
        p,
        ctx,
        feed,
        feed[0],
        0,
        1,
        board=PLATFORMS["microblog"],
        board_feed=feed,
        scores={feed[0].ref.key(): 2},
    )

    assert "\nBOARD\n" in prompt
    assert "You are posting to Microblog. What this board rewards:" in prompt
    for norm in PLATFORMS["microblog"].norms:
        assert norm in prompt
    assert '  [0.0] skeptic (+2, 0 replies, 0 reposts): "First take"' in prompt
    assert '  [0.1] fan (+0, 0 replies, 0 reposts): "Second take"' in prompt
    assert "its visible score is +2" in prompt
    assert "STANCE: an integer from -2" in prompt
    # And the legacy format lead is not also present.
    assert "this two-line format" not in prompt


def test_board_prompt_recalls_only_the_agent_s_own_history():
    """Individual memory: the agent sees what it said, not another's notes."""
    engine = ReferenceEngineAdapter(commit="testcommit")
    p = persona(0)
    own = AgentTurn(
        round=0,
        turn=0,
        agent_id="agent00",
        persona_id="agent00",
        segment="value_shopper",
        action="post",
        content="I would pay for this if the price held.",
        platform="microblog",
        stance=1,
    )
    other = AgentTurn(
        round=0,
        turn=1,
        agent_id="agent01",
        persona_id="agent01",
        segment="skeptic",
        action="post",
        content="The price is the problem for me.",
        platform="microblog",
        stance=-1,
    )
    ctx = RunContext(
        run_id="run_boards",
        seed=7,
        personas=[p],
        seed_items=[],
        llm=BoardStub(),
        search=NullSearchAdapter(),
        parameters=RunParameters(),
    )

    prompt = engine._build_prompt(
        p,
        ctx,
        [own, other],
        other,
        0,
        2,
        board=PLATFORMS["microblog"],
        board_feed=[own, other],
        scores={own.ref.key(): 3},
        comment_counts={own.ref.key(): 2},
        share_counts={own.ref.key(): 1},
    )

    assert "\nYOUR HISTORY\n" in prompt
    history = prompt.split("YOUR HISTORY", 1)[1].split(
        "MATERIAL UNDER DISCUSSION", 1
    )[0]
    assert "I would pay for this if the price held." in history
    assert "The price is the problem for me." not in history
    assert "r0/t0 post on Microblog, stance +1" in history
    assert "now +3, 2 replies, 1 reposts" in history


# --------------------------------------------------------------------------- #
# Assignment, determinism and the legacy path
# --------------------------------------------------------------------------- #


def test_with_boards_off_nothing_board_shaped_is_written():
    trace, stub = build(platforms=None)
    turns = list(trace.iter_turns())
    assert turns
    assert all(t.platform is None for t in turns)
    assert all(t.social_proof is None for t in turns)
    assert all(t.stance is None for t in turns)
    for prompt in stub.prompts:
        # The instruction block, not the feed: feed text quotes whatever earlier
        # turns wrote, and a stub that volunteers a STANCE line would appear
        # there. What must not appear is board framing the engine added.
        assert "\nBOARD\n" not in prompt
        assert "What this board rewards" not in prompt
        assert "STANCE: an integer" not in prompt
        assert "Respond in EXACTLY this two-line format and nothing else:" in prompt


def test_board_assignment_is_deterministic_and_stays_inside_the_request():
    first, _ = build(seed=11, platforms=["forum", "microblog"])
    second, _ = build(seed=11, platforms=["forum", "microblog"])
    a = [(t.agent_id, t.round, t.turn, t.platform) for t in first.iter_turns()]
    b = [(t.agent_id, t.round, t.turn, t.platform) for t in second.iter_turns()]
    assert a == b
    assert {t.platform for t in first.iter_turns()} <= {"forum", "microblog"}

    # A different seed is allowed to route differently; it is not required to,
    # but the assignment must still be a total one.
    other, _ = build(seed=12, platforms=["forum", "microblog"])
    assert all(t.platform in ("forum", "microblog") for t in other.iter_turns())


def test_all_four_boards_are_used_and_a_single_board_is_not_spilled_away_from():
    trace, _ = build(seed=5, personas=24, rounds=6, platforms=ALL_BOARDS)
    used = {t.platform for t in trace.iter_turns()}
    assert used == set(ALL_BOARDS)

    one, _ = build(seed=5, personas=24, rounds=6, platforms=["forum"])
    assert {t.platform for t in one.iter_turns()} == {"forum"}


def test_most_turns_stay_on_the_home_board():
    """The spill is small; a board keeps its faces.

    The home board is a per-agent property the engine does not record on the
    turn, so it is recovered here as each agent's modal board. With a spill
    rate of ``BOARD_SPILL_RATE`` the mode is the home board for every agent in
    a run this size, and the observed spill share stays near the rate.
    """
    personas, rounds = 24, 8
    trace, _ = build(seed=3, personas=personas, rounds=rounds, platforms=ALL_BOARDS)
    turns = list(trace.iter_turns())

    by_agent: dict[str, dict[str, int]] = {}
    for turn in turns:
        by_agent.setdefault(turn.agent_id, {}).setdefault(turn.platform, 0)
        by_agent[turn.agent_id][turn.platform] += 1

    home = {agent: max(counts.items(), key=lambda kv: kv[1])[0] for agent, counts in by_agent.items()}
    off_home = sum(1 for turn in turns if turn.platform != home[turn.agent_id])
    assert off_home / len(turns) < 3 * BOARD_SPILL_RATE


def test_every_turn_states_a_stance_and_it_is_in_range():
    trace, _ = build(seed=9, personas=12, rounds=4, platforms=ALL_BOARDS)
    turns = list(trace.iter_turns())
    assert all(t.stance is not None for t in turns)
    assert all(-2 <= t.stance <= 2 for t in turns)
    # The structured line is not part of what the agent "said" on the board.
    assert all("STANCE" not in t.content for t in turns)


# --------------------------------------------------------------------------- #
# The visible score
# --------------------------------------------------------------------------- #


def test_visible_score_is_the_targets_likes_minus_dislikes_at_that_moment():
    """Recount every score from the trace; a score that cannot be recounted is
    a number the report would be repeating on faith."""
    trace, _ = build(seed=21, personas=16, rounds=6, platforms=ALL_BOARDS)
    running: dict[str, int] = {}
    checked = 0
    for turn in trace.iter_turns():
        if turn.social_proof is None:
            assert not turn.references
            continue
        target = turn.references[0]
        assert turn.social_proof == running.get(target.key(), 0), (
            f"{turn.ref.key()} claims the target's score was {turn.social_proof}, "
            f"but the trace has {running.get(target.key(), 0)}"
        )
        checked += 1
        if turn.action == "like":
            running[target.key()] = running.get(target.key(), 0) + 1
        elif turn.action == "dislike":
            running[target.key()] = running.get(target.key(), 0) - 1
    assert checked >= 8, "expected the stub to produce reactions to score"


def test_the_board_feed_is_the_board_and_the_target_comes_from_it():
    trace, _ = build(seed=31, personas=12, rounds=5, platforms=ALL_BOARDS)
    public = {(t.round, t.turn): t for t in trace.iter_turns()}
    for turn in trace.iter_turns():
        for ref in turn.references:
            target = public[(ref.round, ref.turn)]
            assert target.platform == turn.platform
            assert target.agent_id != turn.agent_id


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ACTION: post\nTEXT: hi", None),
        ("ACTION: post\nTEXT: hi\nSTANCE: 2", 2),
        ("ACTION: post\nTEXT: hi\nSTANCE: +1", 1),
        ("ACTION: post\nTEXT: hi\nSTANCE: -2", -2),
        # Clamped, not dropped: the model plainly stated a direction.
        ("ACTION: post\nTEXT: hi\nSTANCE: 3", 2),
        ("ACTION: post\nTEXT: hi\nSTANCE: -5", -2),
        # Markdown flourishes do not cost the statement.
        ("**ACTION:** post\n**STANCE:** 1\n**TEXT:** hi", 1),
    ],
)
def test_stance_parsing(text, expected):
    assert ReferenceEngineAdapter._parse_stance(text) == expected


def test_an_unknown_platform_is_refused_rather_than_dropped():
    with pytest.raises(ValidationError):
        RunParameters(platforms=["myspace"])
    with pytest.raises(ValueError):
        resolve(["myspace"])


def test_known_platforms_resolve_in_the_order_asked_for():
    profiles = resolve(["visual", "forum"])
    assert [p.key for p in profiles] == ["visual", "forum"]
    assert {p.key for p in profiles} <= set(PLATFORMS)


# --------------------------------------------------------------------------- #
# The seam: an engine run with boards produces board claims in the report
# --------------------------------------------------------------------------- #


def test_a_board_run_reports_how_the_boards_went():
    trace, _ = build(seed=41, personas=20, rounds=8, platforms=ALL_BOARDS)
    report = ReportBuilder().build(trace)
    social = [c for c in report.claims if c.kind == "social"]
    assert social, "expected board claims from a board run"
    for claim in social:
        assert claim.evidence, "every board claim must cite a turn"

    markdown = ReportBuilder().to_markdown(report)
    assert "### How the boards went" in markdown


def test_a_plain_run_reports_no_board_claims():
    trace, _ = build(seed=41, personas=10, rounds=4)
    report = ReportBuilder().build(trace)
    assert [c for c in report.claims if c.kind == "social"] == []
    assert "### How the boards went" not in ReportBuilder().to_markdown(report)


# --------------------------------------------------------------------------- #
# Named platforms, comments and shares
# --------------------------------------------------------------------------- #


def test_the_named_platforms_resolve_and_keep_the_legacy_keys():
    from synthsim.engine.boards import PRIMARY_PLATFORMS

    assert PRIMARY_PLATFORMS == (
        "linkedin",
        "x",
        "instagram",
        "tiktok",
        "youtube",
        "reddit",
        "facebook",
    )
    profiles = resolve(list(PRIMARY_PLATFORMS))
    assert [p.key for p in profiles] == list(PRIMARY_PLATFORMS)
    # The legacy profiles remain valid so stored runs and old clients resolve.
    assert resolve(["forum"])[0].feed_mode == "recency"


def test_a_named_platform_prompt_offers_only_its_own_actions():
    engine = ReferenceEngineAdapter(commit="testcommit")
    p = persona(0)
    ctx = RunContext(
        run_id="run_boards",
        seed=7,
        personas=[p],
        seed_items=[],
        llm=BoardStub(),
        search=NullSearchAdapter(),
        parameters=RunParameters(),
    )

    x_prompt = engine._build_prompt(
        p, ctx, [], None, 0, 0, board=PLATFORMS["x"], board_feed=[]
    )
    assert "ACTION: one of post, reply, repost, quote, like, dislike, ignore" in x_prompt
    assert "This board shows: likes, replies and reposts." in x_prompt
    assert "A reply is a comment" in x_prompt

    linkedin_prompt = engine._build_prompt(
        p, ctx, [], None, 0, 0, board=PLATFORMS["linkedin"], board_feed=[]
    )
    assert "ACTION: one of post, reply, repost, quote, like, ignore" in linkedin_prompt
    # LinkedIn has no dislike action, so the prompt must not offer one.
    assert "ACTION: one of post, reply, repost, quote, like, dislike" not in linkedin_prompt


def test_an_engagement_feed_is_ranked_by_score_then_comments_then_recency():
    engine = ReferenceEngineAdapter(commit="testcommit")
    turns = [
        AgentTurn(
            round=0,
            turn=index,
            agent_id=f"agent{index}",
            persona_id=f"agent{index}",
            segment="skeptic",
            action="post",
            content=f"turn {index}",
            platform="x",
            depth=0,
        )
        for index in range(3)
    ]
    scores = {turns[0].ref.key(): 5, turns[1].ref.key(): -1, turns[2].ref.key(): 2}
    window = engine._window_for_board(
        turns,
        "x",
        profile=PLATFORMS["x"],
        scores=scores,
        comment_counts={},
        share_counts={},
    )
    assert [t.turn for t in window] == [0, 2, 1]

    # A legacy recency profile keeps the old order regardless of score.
    forum_turns = [turn.model_copy(update={"platform": "forum"}) for turn in turns]
    recency = engine._window_for_board(
        forum_turns,
        "forum",
        profile=PLATFORMS["forum"],
        scores=scores,
        comment_counts={},
        share_counts={},
    )
    assert [t.turn for t in recency] == [0, 1, 2]


class CountingStub(BoardStub):
    """Answers with the action the test asks for, so counts are deterministic."""

    def __init__(self, action: str) -> None:
        super().__init__()
        self.action = action

    def complete(self, prompt, params, ctx):  # type: ignore[override]
        self.prompts.append(prompt)
        text = (
            f"ACTION: {self.action}\n"
            f"TEXT: turn {len(self.prompts)}.\n"
            f"STANCE: 1"
        )
        from synthsim.schemas import TokenUsage

        usage = TokenUsage(
            provider=self.name,
            model="stub-1",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            latency_ms=0.1,
        )
        from synthsim.interfaces import LLMResponse

        return LLMResponse(text=text, usage=usage)


def test_comments_increment_comment_counts_and_depth():
    """A reply is a comment: it increments the target's comment count and depth."""
    trace, _ = build(
        seed=17,
        personas=12,
        rounds=3,
        platforms=["linkedin"],
        stub=CountingStub("reply"),
    )
    turns = list(trace.iter_turns())
    assert any(t.action == "reply" for t in turns)
    # Every turn was given a target or started a post; a reply never appears
    # without a reference. Depth is 1 for a comment on a top-level post.
    for turn in turns:
        if turn.action == "reply":
            assert turn.references
            assert turn.depth >= 1
            assert turn.social_proof_comments is not None


def test_reposts_and_quotes_increment_share_counts():
    trace, _ = build(
        seed=19,
        personas=12,
        rounds=3,
        platforms=["x"],
        stub=CountingStub("repost"),
    )
    turns = list(trace.iter_turns())
    assert any(t.action == "repost" for t in turns)
    for turn in turns:
        if turn.action == "repost":
            assert turn.references
            assert turn.social_proof_shares is not None
