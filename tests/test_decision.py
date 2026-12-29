"""The panel's decision: one vote per agent, a fixed rule, visible dissent."""

from __future__ import annotations

from synthsim.decision import build_decision
from synthsim.schemas import (
    AgentTurn,
    EngineInfo,
    Report,
    Round,
    TokenTotals,
    Trace,
)


def _report(trace: Trace) -> Report:
    return Report(
        run_id=trace.run_id,
        engine=trace.engine,
        persona_count=trace.persona_count,
        round_count=len(trace.rounds),
        seed=trace.seed,
        token_totals=TokenTotals(),
        claims=[],
    )


def _trace(
    finals: list[int],
    *,
    firsts: list[int] | None = None,
    segments: list[str] | None = None,
    platforms: list[str | None] | None = None,
) -> Trace:
    """One post per agent in the last round, optionally a first-round post."""
    persona_count = len(finals)
    segments = segments or ["value_shopper"] * persona_count
    platforms = platforms or [None] * persona_count
    rounds: list[Round] = []
    if firsts is not None:
        rounds.append(
            Round(
                index=0,
                turns=[
                    AgentTurn(
                        round=0,
                        turn=index,
                        agent_id=f"agent{index:02d}",
                        persona_id=f"agent{index:02d}",
                        segment=segments[index],
                        action="post",
                        content=f"First take {index}",
                        platform=platforms[index],
                        stance=firsts[index],
                    )
                    for index in range(persona_count)
                ],
            )
        )
    last = len(rounds)
    rounds.append(
        Round(
            index=last,
            turns=[
                AgentTurn(
                    round=last,
                    turn=index,
                    agent_id=f"agent{index:02d}",
                    persona_id=f"agent{index:02d}",
                    segment=segments[index],
                    action="post",
                    content=(
                        f"Final take {index}: "
                        + ("I would buy this." if finals[index] > 0 else "I would not buy this.")
                    ),
                    platform=platforms[index],
                    stance=finals[index],
                )
                for index in range(persona_count)
            ],
        )
    )
    return Trace(
        run_id="run_decision",
        engine=EngineInfo(name="reference", commit="test"),
        seed=1,
        persona_count=persona_count,
        rounds=rounds,
    )


def test_a_negative_panel_gets_a_do_not_proceed_verdict():
    trace = _trace([-2] * 49 + [2])
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "do_not_proceed"
    assert decision.negative == 49
    assert decision.positive == 1
    assert decision.agreement == "strong"
    assert decision.confidence == "high"
    assert "49 of 50" in decision.headline
    assert decision.dissent_share < 0.05
    assert decision.caveats, "a verdict must carry its caveats"


def test_a_tiny_panel_cannot_carry_a_directional_verdict():
    trace = _trace([2, 2, 2])
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "test_further"
    assert "decision floor" in decision.headline
    assert any("decision floor" in caveat for caveat in decision.caveats)


def test_a_positive_panel_proceeds():
    trace = _trace([2] * 38 + [-2] * 12)
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "proceed"
    assert decision.positive == 38
    assert decision.agreement == "strong"


def test_a_positive_plurality_below_sixty_percent_proceeds_with_changes():
    trace = _trace([2] * 29 + [-2] * 21)
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "proceed_with_changes"
    assert decision.agreement == "divided"
    assert decision.confidence in ("low", "medium")


def test_a_tied_panel_is_told_to_test_further_not_that_there_is_no_answer():
    trace = _trace([2] * 45 + [-2] * 45 + [0] * 10)
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "test_further"
    assert "Do not ship yet" in decision.headline
    assert "no clear consensus" not in decision.headline.lower()
    assert decision.action


def test_a_negative_plurality_below_seventy_percent_tests_further():
    trace = _trace([-2] * 28 + [2] * 22)
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "test_further"
    assert decision.negative > decision.positive
    assert "split 22 to 28" in decision.headline


def test_a_sixty_five_percent_negative_lead_is_not_a_supermajority():
    # The mean is -0.3, above the -0.5 decisive mean, so only the 70% share
    # test applies and 65% does not clear it.
    trace = _trace([-1] * 65 + [1] * 35)
    decision = build_decision(trace, _report(trace))

    assert decision.verdict == "test_further"
    assert decision.negative > decision.positive


def test_polarization_is_separate_from_the_verdict():
    extremes = _trace([-2] * 30 + [2] * 20)
    polarized = build_decision(extremes, _report(extremes))
    assert 90 <= polarized.polarization <= 100

    middle = _trace([0] * 50)
    calm = build_decision(middle, _report(middle))
    assert calm.polarization == 0


def test_movement_and_trend_are_counted_from_the_same_agents():
    trace = _trace(
        [-2] * 50,
        firsts=[2] * 30 + [-2] * 20,
    )
    decision = build_decision(trace, _report(trace))

    assert decision.trend == "worsening"
    assert decision.first_mean > decision.last_mean
    moved = {cluster.key: cluster.agents for cluster in decision.movement}
    assert moved["moved_negative"] == 30
    assert moved["stayed_negative"] == 20


def test_clusters_are_segment_and_side_not_anonymous_turns():
    trace = _trace(
        [-2] * 6 + [2] * 4,
        segments=["skeptic"] * 6 + ["fan"] * 4,
    )
    decision = build_decision(trace, _report(trace))

    keys = {cluster.key: cluster.agents for cluster in decision.clusters}
    assert keys["skeptic:negative"] == 6
    assert keys["fan:positive"] == 4
    assert all(cluster.share == 0.6 or cluster.share == 0.4 for cluster in decision.clusters)


def test_board_rows_carry_the_split_and_the_top_post():
    trace = _trace(
        [-2, -2, 2, 2],
        platforms=["linkedin", "linkedin", "x", "x"],
    )
    decision = build_decision(trace, _report(trace))

    boards = {board.platform: board for board in decision.boards}
    assert boards["linkedin"].negative == 2
    assert boards["x"].positive == 2
    assert boards["linkedin"].top_post_quote
    assert boards["linkedin"].top_segment == "value_shopper"


def test_no_stated_stances_falls_back_to_lexicon_and_says_so():
    trace = _trace([0, 0])  # stance 0 is stated, so use a trace with none
    for round_ in trace.rounds:
        for turn in round_.turns:
            turn.stance = None
    decision = build_decision(trace, _report(trace))

    assert decision.method.endswith("lexicon_fallback")
    assert any("lexicon" in caveat.lower() for caveat in decision.caveats)
    assert decision.verdict in {"proceed", "do_not_proceed", "test_further"}
