"""Board and social-dynamics metrics on small, fully specified traces."""

from __future__ import annotations

import pytest

from synthsim.evaluation import dynamics
from synthsim.schemas import AgentTurn, EngineInfo, Round, Trace, TurnRef


def at(
    round_index: int,
    index: int,
    agent: str,
    *,
    platform: str | None = "x",
    action: str = "post",
    stance: int | None = None,
    references: list[TurnRef] | None = None,
    depth: int = 0,
    peer_stance_mean: float | None = None,
) -> AgentTurn:
    return AgentTurn(
        round=round_index,
        turn=index,
        agent_id=agent,
        persona_id=agent,
        segment="value_shopper",
        action=action,
        content=f"turn {round_index}.{index}",
        platform=platform,
        stance=stance,
        references=references or [],
        depth=depth,
        peer_stance_mean=peer_stance_mean,
    )


def trace_of(turns: list[AgentTurn]) -> Trace:
    rounds: dict[int, list[AgentTurn]] = {}
    for item in turns:
        rounds.setdefault(item.round, []).append(item)
    return Trace(
        run_id="run_dyn",
        engine=EngineInfo(name="reference"),
        seed=1,
        persona_count=len({item.agent_id for item in turns}),
        rounds=[Round(index=index, turns=rows) for index, rows in sorted(rounds.items())],
    )


def test_board_metrics_counts_actions_and_engagement():
    first = at(0, 0, "a0", stance=1)
    second = at(
        0,
        1,
        "a1",
        action="reply",
        stance=2,
        references=[first.ref],
        depth=1,
    )
    third = at(
        0,
        2,
        "a2",
        action="like",
        references=[second.ref],
    )
    fourth = at(0, 3, "a3", stance=-1)
    other = at(0, 4, "a4", platform="reddit", stance=0)
    result = dynamics.board_metrics(trace_of([first, second, third, fourth, other]))
    assert result["boards"]["x"]["turns"] == 4
    assert result["boards"]["x"]["posts"] == 2
    assert result["boards"]["x"]["comments"] == 1
    assert result["boards"]["x"]["likes"] == 1
    assert result["boards"]["reddit"]["turns"] == 1
    assert result["turns"] == 5


def test_cascade_depth_and_reaction_counts():
    first = at(0, 0, "a0")
    second = at(0, 1, "a1", action="reply", references=[first.ref], depth=1)
    third = at(0, 2, "a2", action="reply", references=[second.ref], depth=2)
    result = dynamics.cascade_metrics(trace_of([first, second, third]))
    assert result["reactions"] == 2
    assert result["max_depth"] == 2
    assert result["reaction_share"] == pytest.approx(2 / 3)


def test_stance_diversity_and_polarization_are_bounded():
    turns = [
        at(0, 0, "a0", stance=-2),
        at(0, 1, "a1", stance=2),
        at(0, 2, "a2", stance=0),
    ]
    result = dynamics.stance_diversity(trace_of(turns))
    assert result["n"] == 3
    assert result["entropy_bits"] is not None
    assert 0 <= result["polarization"] <= 100


def test_herding_slope_detects_a_positive_association():
    turns = [
        at(0, 0, "a0", stance=0, peer_stance_mean=-2.0),
        at(0, 1, "a1", stance=1, peer_stance_mean=-1.0),
        at(0, 2, "a2", stance=2, peer_stance_mean=0.0),
        at(0, 3, "a3", stance=2, peer_stance_mean=1.0),
    ]
    result = dynamics.herding_slope(trace_of(turns))
    assert result["n"] == 4
    assert result["slope"] == pytest.approx(0.7)
    assert result["r2"] > 0.85


def test_board_separation_compares_between_with_within_noise():
    turns = []
    # Each board's first and second half differ, so the within-board noise is
    # measurable rather than a degenerate zero.
    for index in range(8):
        stance = 2 if index < 4 else 1
        turns.append(at(0, index, f"x{index}", platform="x", stance=stance))
    for index in range(8, 16):
        stance = -1 if index < 12 else 0
        turns.append(at(0, index, f"r{index}", platform="reddit", stance=stance))
    result = dynamics.board_separation(trace_of(turns))
    assert result["boards"] == 2
    assert result["stance"]["between_mean_tv"] is not None
    assert result["separation_ratio"] is not None


def test_interaction_ablation_reports_deltas():
    interactive = trace_of(
        [
            at(0, 0, "a0", stance=1),
            at(0, 1, "a1", action="reply", references=[TurnRef(round=0, turn=0, agent_id="a0")], depth=1, stance=2),
        ]
    )
    independent = trace_of(
        [
            at(0, 0, "a0", stance=0),
            at(0, 1, "a1", stance=0),
        ]
    )
    result = dynamics.interaction_ablation(interactive, independent)
    assert set(result["deltas"]) >= {"max_depth", "reaction_share", "stance_entropy"}
    assert result["deltas"]["max_depth"] == 1
