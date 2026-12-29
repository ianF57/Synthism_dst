"""Social dynamics: do the message boards behave like more than a prompt?

The board layer is a *prompt-and-trace* model of seven platforms. This module
measures what the trace actually contains: routing, engagement inequality,
thread depth, stance diversity, herding and separation between boards.

Two comparisons make the numbers meaningful:

* **between boards vs within-board repeat noise.** If the boards differ no more
  than a board differs from itself, the platform layer is decorative.
* **interaction vs no-interaction.** If the same macro pattern appears when
  agents cannot read each other, it came from the prompt, not from the social
  mechanism.

Everything here is descriptive. A plausible engagement distribution is not
evidence that a real platform would behave this way.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

from ..schemas import AgentTurn, Trace
from . import stats


BOARD_CAVEAT = (
    "These are counts and distributions over a synthetic trace. They are not a "
    "measurement of a real platform, and a resemblance to one is not evidence "
    "that the simulation reproduces it."
)


def _turns(trace: Trace) -> list[AgentTurn]:
    return list(trace.iter_turns())


def _reaction_counts(turns: Sequence[AgentTurn]) -> tuple[Counter, Counter, Counter]:
    likes: Counter = Counter()
    comments: Counter = Counter()
    shares: Counter = Counter()
    for turn in turns:
        for ref in turn.references:
            key = ref.key()
            if turn.action == "like":
                likes[key] += 1
            elif turn.action == "dislike":
                likes[key] -= 1
            elif turn.action == "reply":
                comments[key] += 1
            elif turn.action in ("repost", "quote"):
                shares[key] += 1
    return likes, comments, shares


def _polarization(stances: Sequence[int]) -> float:
    """Koudenburg, Kiers and Kashima's index, 0 to 100.

    Kept here as a local implementation so an evaluation can be run without
    importing a report-stage private helper. The formula is the one documented
    in ``docs/decision.md``.
    """
    n = len(stances)
    if n < 2:
        return 0.0
    counts = [0, 0, 0, 0, 0]
    for stance in stances:
        counts[max(0, min(4, int(stance) + 2))] += 1
    pairs = n * (n - 1)
    f2b = (2 * counts[1] * counts[3] / pairs) * 100.0
    f3 = (2 * (counts[0] * counts[3] + counts[1] * counts[4]) / pairs) * 100.0
    f4 = (2 * counts[0] * counts[4] / pairs) * 100.0
    return min(100.0, 1.07 * f2b + 1.35 * f3 + 1.98 * f4)


def _entropy(counts: Iterable[int]) -> float | None:
    return stats.entropy(counts)


def _board_turns(trace: Trace) -> dict[str, list[AgentTurn]]:
    boards: dict[str, list[AgentTurn]] = defaultdict(list)
    for turn in trace.iter_turns():
        if turn.platform:
            boards[turn.platform].append(turn)
    return dict(boards)


def board_metrics(trace: Trace) -> dict[str, Any]:
    """Per-board activity, engagement and stance summaries."""
    boards = _board_turns(trace)
    if not boards:
        return {
            "boards": {},
            "turns": 0,
            "caveat": BOARD_CAVEAT,
            "note": "the run had no message boards",
        }

    all_turns = _turns(trace)
    likes, comments, shares = _reaction_counts(all_turns)

    per_board: dict[str, Any] = {}
    for platform, turns in sorted(boards.items()):
        actions = Counter(turn.action for turn in turns)
        stances = [turn.stance for turn in turns if turn.stance is not None]
        engagement = [
            max(0, likes.get(turn.ref.key(), 0))
            + comments.get(turn.ref.key(), 0)
            + shares.get(turn.ref.key(), 0)
            for turn in turns
        ]
        depths = [turn.depth for turn in turns]
        first_round = min((turn.round for turn in turns), default=None)
        last_round = max((turn.round for turn in turns), default=None)
        first = [
            turn.stance
            for turn in turns
            if turn.round == first_round and turn.stance is not None
        ]
        last = [
            turn.stance
            for turn in turns
            if turn.round == last_round and turn.stance is not None
        ]
        per_board[platform] = {
            "turns": len(turns),
            "agents": len({turn.agent_id for turn in turns}),
            "posts": actions.get("post", 0),
            "comments": actions.get("reply", 0),
            "shares": actions.get("repost", 0) + actions.get("quote", 0),
            "likes": actions.get("like", 0),
            "dislikes": actions.get("dislike", 0),
            "ignores": actions.get("ignore", 0),
            "other_actions": sum(
                count
                for action, count in actions.items()
                if action not in {"post", "reply", "repost", "quote", "like", "dislike", "ignore"}
            ),
            "engagement_total": sum(engagement),
            "engagement_gini": stats.gini(engagement),
            "engagement_max": max(engagement) if engagement else 0,
            "engagement_top_share": (
                max(engagement) / sum(engagement) if engagement and sum(engagement) else None
            ),
            "max_depth": max(depths) if depths else 0,
            "mean_depth": stats.mean(depths),
            "stance_n": len(stances),
            "stance_mean": stats.mean(stances),
            "stance_sd": stats.sample_sd(stances),
            "stance_entropy": _entropy(
                Counter(int(stance) for stance in stances).values()
            ),
            "stance_effective_categories": stats.effective_number(
                Counter(int(stance) for stance in stances).values()
            ),
            "polarization": _polarization(stances) if stances else None,
            "first_round_mean_stance": stats.mean(first),
            "last_round_mean_stance": stats.mean(last),
            "stance_delta": (
                (stats.mean(last) - stats.mean(first))
                if first and last
                else None
            ),
        }

    return {
        "boards": per_board,
        "turns": sum(item["turns"] for item in per_board.values()),
        "caveat": BOARD_CAVEAT,
    }


def engagement_inequality(trace: Trace) -> dict[str, Any]:
    """Gini and top-share of total reactions, pooled across boards."""
    turns = _turns(trace)
    likes, comments, shares = _reaction_counts(turns)
    engagement = [
        max(0, likes.get(turn.ref.key(), 0))
        + comments.get(turn.ref.key(), 0)
        + shares.get(turn.ref.key(), 0)
        for turn in turns
    ]
    total = sum(engagement)
    return {
        "turns": len(turns),
        "total_engagement": total,
        "gini": stats.gini(engagement),
        "top_1_share": (
            sum(sorted(engagement, reverse=True)[: max(1, len(engagement) // 100)])
            / total
            if total
            else None
        ),
        "caveat": BOARD_CAVEAT,
    }


def cascade_metrics(trace: Trace) -> dict[str, Any]:
    """Thread depth and reaction-tree summaries."""
    turns = _turns(trace)
    if not turns:
        return {
            "turns": 0,
            "reactions": 0,
            "max_depth": 0,
            "mean_depth": None,
            "caveat": BOARD_CAVEAT,
        }
    depths = [turn.depth for turn in turns]
    reactions = sum(1 for turn in turns if turn.references)
    # Build the child graph so the "size" of a thread can be counted, not only
    # its depth. A turn key is unique within a trace.
    children: dict[str, list[str]] = defaultdict(list)
    for turn in turns:
        for ref in turn.references:
            children[ref.key()].append(turn.ref.key())

    def subtree_size(key: str) -> int:
        total = 0
        stack = list(children.get(key, []))
        seen: set[str] = set()
        while stack:
            child = stack.pop()
            if child in seen:
                continue
            seen.add(child)
            total += 1
            stack.extend(children.get(child, []))
        return total

    sizes = [subtree_size(turn.ref.key()) for turn in turns]
    return {
        "turns": len(turns),
        "reactions": reactions,
        "reaction_share": reactions / len(turns),
        "max_depth": max(depths) if depths else 0,
        "mean_depth": stats.mean(depths),
        "depth_entropy": _entropy(Counter(depths).values()),
        "max_thread_size": max(sizes) if sizes else 0,
        "mean_thread_size": stats.mean(sizes),
        "caveat": BOARD_CAVEAT,
    }


def stance_diversity(trace: Trace) -> dict[str, Any]:
    """Entropy and effective categories of stated stances."""
    stances = [turn.stance for turn in trace.iter_turns() if turn.stance is not None]
    if not stances:
        return {
            "n": 0,
            "entropy_bits": None,
            "effective_categories": None,
            "polarization": None,
            "caveat": BOARD_CAVEAT,
        }
    counts = Counter(int(stance) for stance in stances)
    return {
        "n": len(stances),
        "counts": {str(key): value for key, value in sorted(counts.items())},
        "entropy_bits": stats.entropy(counts.values()),
        "effective_categories": stats.effective_number(counts.values()),
        "polarization": _polarization(stances),
        "sd": stats.sample_sd(stances),
        "caveat": BOARD_CAVEAT,
    }


def herding_slope(trace: Trace) -> dict[str, Any]:
    """OLS slope of an agent's stance on the board mood it last saw.

    A positive slope means agents lean toward the mood they observed. This is an
    association in the trace, not a causal effect: the mood and the turn are
    both products of the same routing rule.
    """
    pairs = [
        (turn.peer_stance_mean, float(turn.stance))
        for turn in trace.iter_turns()
        if turn.peer_stance_mean is not None and turn.stance is not None
    ]
    if len(pairs) < 2:
        return {
            "n": len(pairs),
            "slope": None,
            "intercept": None,
            "r2": None,
            "caveat": BOARD_CAVEAT,
        }
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    mean_x = stats.mean(xs)
    mean_y = stats.mean(ys)
    assert mean_x is not None and mean_y is not None
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return {
            "n": len(pairs),
            "slope": None,
            "intercept": None,
            "r2": None,
            "caveat": BOARD_CAVEAT,
            "reason": "the board mood did not vary",
        }
    slope = sum((x - mean_x) * (y - mean_y) for x, y in pairs) / denominator
    intercept = mean_y - slope * mean_x
    predicted = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, predicted))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    return {
        "n": len(pairs),
        "slope": slope,
        "intercept": intercept,
        "r2": (1 - ss_res / ss_tot) if ss_tot > 0 else None,
        "caveat": BOARD_CAVEAT,
    }


def _normalised_counts(values: Sequence[object], categories: Sequence[object]) -> list[float]:
    counts = Counter(values)
    total = len(values)
    if total == 0:
        return []
    return [counts.get(category, 0) / total for category in categories]


def _split_half_distance(turns: Sequence[AgentTurn], categories: Sequence[object]) -> float | None:
    """Within-board noise: distance between the first and second half."""
    if len(turns) < 4:
        return None
    midpoint = len(turns) // 2
    left = _normalised_counts([turn.stance for turn in turns[:midpoint] if turn.stance is not None], categories)
    right = _normalised_counts([turn.stance for turn in turns[midpoint:] if turn.stance is not None], categories)
    return stats.total_variation_distance(left, right)


def board_separation(trace: Trace) -> dict[str, Any]:
    """Between-board distance compared with within-board split-half noise.

    Stance and action distributions are compared separately. ``separation_ratio``
    is between-board mean distance / within-board mean distance. A ratio near or
    below 1 means the boards are not distinguishable beyond their own sampling
    variation.
    """
    boards = _board_turns(trace)
    if len(boards) < 2:
        return {
            "boards": len(boards),
            "stance": None,
            "action": None,
            "separation_ratio": None,
            "caveat": BOARD_CAVEAT,
            "note": "at least two boards are needed for a separation test",
        }

    stance_categories = [-2, -1, 0, 1, 2]
    action_categories = ["post", "reply", "repost", "quote", "like", "dislike", "ignore"]
    stance_vectors = {
        platform: _normalised_counts(
            [turn.stance for turn in turns if turn.stance is not None],
            stance_categories,
        )
        for platform, turns in boards.items()
    }
    action_vectors = {
        platform: _normalised_counts([turn.action for turn in turns], action_categories)
        for platform, turns in boards.items()
    }

    def between(vectors: dict[str, list[float]]) -> float | None:
        names = sorted(vectors)
        distances = []
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                distance = stats.total_variation_distance(vectors[left], vectors[right])
                if distance is not None:
                    distances.append(distance)
        return stats.mean(distances)

    def within() -> float | None:
        distances = []
        for turns in boards.values():
            distance = _split_half_distance(turns, stance_categories)
            if distance is not None:
                distances.append(distance)
        return stats.mean(distances)

    between_stance = between(stance_vectors)
    within_stance = within()
    ratio = (
        between_stance / within_stance
        if between_stance is not None and within_stance is not None and within_stance > 0
        else None
    )
    return {
        "boards": len(boards),
        "stance": {
            "between_mean_tv": between_stance,
            "within_mean_tv": within_stance,
            "separation_ratio": ratio,
        },
        "action": {
            "between_mean_tv": between(action_vectors),
        },
        "separation_ratio": ratio,
        "reason": (
            None
            if ratio is not None
            else "the within-board split-half distance is zero or unmeasured, so the ratio is undefined"
        ),
        "caveat": BOARD_CAVEAT,
    }


def interaction_ablation(
    with_interaction: Trace, without_interaction: Trace
) -> dict[str, Any]:
    """Compare board metrics when agents can and cannot read each other.

    The caller is responsible for producing the no-interaction trace (for
    example, a run whose feed is empty). This function only reports the
    differences; it does not decide whether they are desirable.
    """
    def summary(trace: Trace) -> dict[str, Any]:
        board = board_metrics(trace)
        cascade = cascade_metrics(trace)
        diversity = stance_diversity(trace)
        herding = herding_slope(trace)
        return {
            "engagement_gini": engagement_inequality(trace)["gini"],
            "max_depth": cascade["max_depth"],
            "reaction_share": cascade["reaction_share"],
            "stance_entropy": diversity["entropy_bits"],
            "polarization": diversity["polarization"],
            "herding_slope": herding["slope"],
            "boards": len(board["boards"]),
        }

    with_metrics = summary(with_interaction)
    without_metrics = summary(without_interaction)
    deltas = {
        key: (
            with_metrics[key] - without_metrics[key]
            if isinstance(with_metrics[key], (int, float))
            and isinstance(without_metrics[key], (int, float))
            else None
        )
        for key in with_metrics
    }
    return {
        "with_interaction": with_metrics,
        "without_interaction": without_metrics,
        "deltas": deltas,
        "caveat": BOARD_CAVEAT,
    }


def social_report(trace: Trace) -> dict[str, Any]:
    """One call for all board metrics, suitable for an evaluation record."""
    return {
        "boards": board_metrics(trace),
        "engagement": engagement_inequality(trace),
        "cascades": cascade_metrics(trace),
        "stance_diversity": stance_diversity(trace),
        "herding": herding_slope(trace),
        "board_separation": board_separation(trace),
        "caveat": BOARD_CAVEAT,
    }
