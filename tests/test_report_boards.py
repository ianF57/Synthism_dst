"""Board claims: how the boards went, and what moved the panel on them.

Every number in a board claim is a count or a mean over the trace, so every
number here is recomputed by hand from small, fully-specified traces: which
board was busy, how many agents changed a stated stance, where the stances
ended, and how reactions to upvoted posts compared with reactions to posts
with no visible upvotes. The thresholds are part of the contract too — a claim
below the sample floor is not emitted rather than emitted weakly.
"""

from __future__ import annotations

from synthsim.report import ReportBuilder
from synthsim.schemas import (
    AgentTurn,
    EngineInfo,
    Round,
    Trace,
    TurnRef,
)


def at(
    round_index: int,
    n: int,
    agent: str,
    *,
    platform: str | None = "forum",
    stance: int | None = None,
    social_proof: int | None = None,
    action: str = "post",
    content: str | None = None,
    segment: str = "value_shopper",
    references: list[TurnRef] | None = None,
    depth: int = 0,
    social_proof_comments: int | None = None,
    social_proof_shares: int | None = None,
    peer_stance_mean: float | None = None,
    peer_stance_n: int | None = None,
) -> AgentTurn:
    return AgentTurn(
        round=round_index,
        turn=n,
        agent_id=agent,
        persona_id=agent,
        segment=segment,
        action=action,
        content=content or f"turn {round_index}.{n} by {agent}",
        platform=platform,
        social_proof=social_proof,
        social_proof_comments=social_proof_comments,
        social_proof_shares=social_proof_shares,
        peer_stance_mean=peer_stance_mean,
        peer_stance_n=peer_stance_n,
        depth=depth,
        stance=stance,
        references=references or [],
    )


def trace_of(turns: list[AgentTurn]) -> Trace:
    rounds: dict[int, list[AgentTurn]] = {}
    for turn in turns:
        rounds.setdefault(turn.round, []).append(turn)
    return Trace(
        run_id="run_boards",
        engine=EngineInfo(name="reference"),
        seed=1,
        persona_count=len({t.agent_id for t in turns}),
        rounds=[Round(index=index, turns=rounds[index]) for index in sorted(rounds)],
    )


def social(trace: Trace):
    return [c for c in ReportBuilder().build(trace).claims if c.kind == "social"]


def test_a_run_without_boards_has_no_board_claims():
    turns = [at(0, i, f"a{i}", platform=None) for i in range(6)]
    trace = trace_of(turns)
    assert social(trace) == []
    assert "### How the boards went" not in ReportBuilder().to_markdown(
        ReportBuilder().build(trace)
    )


def test_a_single_board_is_named_and_counted():
    turns = [at(0, i, f"a{i % 5}") for i in range(10)]
    claims = social(trace_of(turns))
    assert claims[0].text == (
        "All 10 turns were posted to the Community forum board, from 5 agent(s)."
    )
    assert "n=10 turns, all with the same board." in claims[0].confidence_basis
    # The per-board action count follows as its own claim.
    activity = [c for c in claims if c.text.startswith("On Community forum")][0]
    assert "10 turns" in activity.text
    assert "10 post(s)" in activity.text


def test_the_busiest_board_leads_and_the_breakdown_lists_every_board():
    turns = (
        [at(0, i, f"a{i}") for i in range(5)]
        + [at(0, 5 + i, f"b{i}", platform="microblog") for i in range(3)]
        + [at(0, 8 + i, f"c{i}", platform="professional") for i in range(2)]
        + [at(0, 10, "d0", platform="visual")]
    )
    claims = social(trace_of(turns))
    assert claims[0].text == (
        "The Community forum board carried the most turns (5 of 11, 45%) from 5 agent(s)."
    )
    assert claims[1].text == (
        "Turns per board: Community forum 5, Microblog 3, Professional network 2, "
        "Visual feed 1."
    )
    # One citation per board, so the breakdown can be checked board by board.
    assert {e.ref.agent_id for e in claims[1].evidence} == {"a0", "b0", "c0", "d0"}


def test_stance_movement_counts_agents_not_turns():
    # Six agents, each with a first and a last stated stance. Two moved up, one
    # moved down, three did not move — and the claim must say exactly that even
    # though there are twelve stance-bearing turns.
    turns = []
    for index, (first, last) in enumerate([(0, 2), (0, 1), (1, 0), (-1, -1), (2, 2), (0, 0)]):
        agent = f"a{index}"
        turns.append(at(0, index, agent, stance=first))
        turns.append(at(1, index, agent, stance=last))
    claims = social(trace_of(turns))
    movement = [c for c in claims if "moved it by the end" in c.text][0]
    assert movement.text == (
        "3 of the 6 agents that stated a stance moved it by the end (2 up, 1 down)."
    )
    # The citations are the movers' last turns — the moment the change is visible.
    assert {e.ref.agent_id for e in movement.evidence} == {"a0", "a1", "a2"}
    assert {e.ref.round for e in movement.evidence} == {1}


def test_no_movement_claim_when_nobody_moved():
    turns = []
    for index in range(5):
        agent = f"a{index}"
        turns.append(at(0, index, agent, stance=1))
        turns.append(at(1, index, agent, stance=1))
    claims = social(trace_of(turns))
    assert all("moved it by the end" not in c.text for c in claims)
    # The ending is still stated: nobody moving is a finding, not silence.
    assert any(c.text.startswith("At the end, 5 of the 5 agents") for c in claims)


def test_the_final_stance_claim_counts_positions_and_states_the_mean():
    last = [2, 1, 0, -1, -2, 2]
    turns = []
    for index, value in enumerate(last):
        agent = f"a{index}"
        turns.append(at(0, index, agent, stance=value))
        turns.append(at(1, index, agent, stance=value))
    claims = social(trace_of(turns))
    final = [c for c in claims if c.text.startswith("At the end")][0]
    assert final.text == (
        "At the end, 3 of the 6 agents whose last turn stated a stance were "
        "positive, 2 negative and 1 neutral (mean +0.3)."
    )


def test_the_sway_claim_needs_both_groups_above_the_floor():
    short = [at(0, i, f"a{i}", stance=2, social_proof=2) for i in range(4)]
    short += [at(0, 4 + i, f"b{i}", stance=-1, social_proof=0) for i in range(4)]
    texts = [c.text for c in social(trace_of(short))]
    assert all("mean stated stance" not in text for text in texts)

    long = [at(0, i, f"a{i}", stance=2, social_proof=2) for i in range(6)]
    long += [at(0, 6 + i, f"b{i}", stance=-1, social_proof=0) for i in range(6)]
    sway = [c for c in social(trace_of(long)) if "mean stated stance" in c.text][0]
    assert sway.text == (
        "Reactions to posts the board had already upvoted (visible score of +1 or "
        "more) carried a mean stated stance of +2.0 (n=6); reactions to posts with "
        "no visible upvotes averaged -1.0 (n=6)."
    )
    assert sway.confidence == "low"
    assert any("not interest from a real audience" in caveat for caveat in sway.caveats)


def test_board_findings_sit_with_the_subject_families_and_are_cited():
    turns = [
        at(0, 0, "a0", stance=1, content="This is too expensive for me."),
        *[at(0, 1 + i, f"a{i % 5}") for i in range(10)],
    ]
    trace = trace_of(turns)
    builder = ReportBuilder()
    report = builder.build(trace)
    kinds = [c.kind for c in report.claims]
    assert "social" in kinds
    # Subject order: the boards are reported alongside objections, before the
    # mechanical families.
    assert kinds.index("objection") < kinds.index("social") < kinds.index("volume")

    markdown = builder.to_markdown(report)
    assert "### How the boards went" in markdown
    assert "#### C" in markdown

    # And every quote is a literal slice of the turn it cites.
    assert builder.verify_traceability(report, trace) == []


# --------------------------------------------------------------------------- #
# Named platforms, comments and shares (2026-10-19)
# --------------------------------------------------------------------------- #


def test_named_boards_get_structured_counts_and_a_table():
    post_a = at(0, 0, "a", platform="linkedin", action="post", stance=1)
    post_b = at(0, 1, "b", platform="linkedin", action="post", stance=0)
    comment = at(
        0,
        2,
        "c",
        platform="linkedin",
        action="reply",
        stance=2,
        references=[post_a.ref],
        depth=1,
        social_proof_comments=0,
        social_proof=1,
    )
    comment_b = at(
        0,
        3,
        "d",
        platform="linkedin",
        action="reply",
        stance=-1,
        references=[post_b.ref],
        depth=1,
        social_proof_comments=0,
        social_proof=0,
    )
    quote = at(
        0,
        4,
        "e",
        platform="linkedin",
        action="quote",
        stance=1,
        references=[post_a.ref],
        depth=0,
        social_proof_comments=1,
        social_proof_shares=0,
    )
    x_post = at(0, 5, "f", platform="x", action="post", stance=-1)
    report = ReportBuilder().build(
        trace_of([post_a, post_b, comment, comment_b, quote, x_post])
    )

    by_platform = {board.platform: board for board in report.boards}
    linkedin = by_platform["linkedin"]
    assert linkedin.display_name == "LinkedIn"
    assert linkedin.feed_mode == "engagement"
    assert (linkedin.posts, linkedin.comments, linkedin.shares) == (2, 2, 1)
    assert linkedin.max_depth == 1
    assert linkedin.turns == 5
    assert by_platform["x"].display_name == "X"

    social_claims = [c for c in report.claims if c.kind == "social"]
    assert social_claims
    assert all(c.evidence for c in social_claims)
    assert any(c.text.startswith("On LinkedIn,") for c in social_claims)
    # 2 LinkedIn posts and 1 X post at depth 0, plus a quote at depth 0. The
    # quote is not a post, so it must not inflate the top-level count: without
    # the action filter this would say 4.
    assert any("3 top-level posts drew 2 comments" in c.text for c in social_claims)

    markdown = ReportBuilder().to_markdown(report)
    assert "### How the boards went" in markdown
    assert "| Board | Feed |" in markdown
    assert "| LinkedIn | engagement |" in markdown


def test_comments_and_shares_are_compared_as_separate_signals():
    # Enough observations on both sides for the claims' sample floor.
    turns = []
    for index in range(12):
        target = at(index, index, f"p{index}", platform="x", action="post", stance=0)
        turns.append(target)
        turns.append(
            at(
                index,
                index + 100,
                f"r{index}",
                platform="x",
                action="reply",
                stance=1,
                references=[target.ref],
                depth=1,
                social_proof_comments=1 if index % 2 == 0 else 0,
                social_proof_shares=1 if index % 2 == 0 else 0,
                social_proof=0,
            )
        )
    social_claims = social(trace_of(turns))
    texts = "\n".join(c.text for c in social_claims)
    assert "posts that already had comments" in texts
    assert "posts that had already been shared" in texts
