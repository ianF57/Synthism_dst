"""The panel's decision.

The product's first screen has one job: say what the panel decided. The
generated overview was doing that job, and it kept answering "no clear
consensus", because it was asked to summarise **claims** and to avoid
manufacturing agreement. That is the right instinct for a summary and the wrong
shape for a decision. A panel where 49 of 50 agents end negative has decided
something, even though it has not agreed on a paragraph.

So the decision is computed here, before and independently of any model:

* **One vote per agent**, not one per turn. An agent that speaks five times is
  still one participant. The vote is its **last stated stance**, because the
  last position is the one it would carry into a purchase or a launch decision.
* **A fixed rule** maps the final distribution to one of four verdicts. The rule
  is stated in :data:`RULE` and pinned by tests. A split panel still gets a
  verdict: "do not ship yet, and test this group" is a decision.
* **Agreement is reported beside the verdict**, never instead of it. "Divided"
  is a property of the panel, not an excuse to refuse to decide.
* **Dissent is visible.** The losing side's share, its representative turns and
  the segment split are part of the object, not a footnote.

This is still a synthetic panel. The verdict is a decision about generated
stances, not a prediction about real people. Every caveat says so.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Literal

from .schemas import (
    AgentTurn,
    Claim,
    Confidence,
    Decision,
    DecisionBoard,
    DecisionCluster,
    DecisionDriver,
    Evidence,
    Report,
    Trace,
)

#: Bumped when the rule or its inputs change, so a stored report can tell which
#: decision produced its verdict.
DECISION_VERSION = "stance-final-v3"

#: The rule, in words, so a reader can check the code against it.
RULE = (
    "One vote per agent, using its last stated stance. Below 10 stated "
    "positions the decision is to test further. Otherwise: a negative "
    "supermajority at 70% or mean stance at or below -0.5 means do not proceed "
    "as written. A positive supermajority at 70% or mean at or above +0.5 means "
    "proceed. A positive plurality below 70% means proceed with changes. A "
    "negative plurality below 70%, an exact tie, or no stated stances means "
    "test further. Confidence combines sample size, the margin between the "
    "sides and cohesion."
)

#: Below this many stated positions the confidence is capped.
SAMPLE_FLOOR = 30
#: Below this many stated positions the rule refuses a directional verdict.
#: A three-person panel that happens to be unanimous has not decided anything a
#: launch team should act on; "test further" is the decision.
MIN_DECISION_N = 10
STRONG_AGREEMENT = 0.75
LEAN_AGREEMENT = 0.60
#: The supermajority a decisive verdict needs. 70% is the most common cutoff
#: in the Delphi consensus literature (70% n=87, 75% n=49, 80% n=67, mean 73.1%
#: across 287 studies), but it is an empirical convention, not a validated
#: threshold for synthetic agents. It is a fixed parameter, not a hidden one.
DECISIVE_SHARE = 0.70
DECISIVE_MEAN = 0.5
TREND_THRESHOLD = 0.25


def _bucket(stance: float) -> Literal["positive", "negative", "neutral"]:
    if stance > 0:
        return "positive"
    if stance < 0:
        return "negative"
    return "neutral"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _polarization(stances: list[float]) -> float:
    """Koudenburg, Kiers and Kashima's opinion polarization index, 0 to 100.

    Maps the five stance categories (-2..+2) to the five points of the original
    scale and counts unordered pairs that differ by 2 across the midpoint, by
    3, and by 4. ``P = 1.07*f2b + 1.35*f3 + 1.98*f4``. The weights were fitted
    to expert ratings; the index is a diagnostic, not a decision input.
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
    return round(min(100.0, 1.07 * f2b + 1.35 * f3 + 1.98 * f4), 2)


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def _final_turns(trace: Trace) -> dict[str, AgentTurn]:
    """Each agent's last turn that stated a stance."""
    final: dict[str, AgentTurn] = {}
    for turn in trace.iter_turns():
        if turn.stance is not None:
            final[turn.agent_id] = turn
    return final


def _first_turns(trace: Trace) -> dict[str, AgentTurn]:
    first: dict[str, AgentTurn] = {}
    for turn in trace.iter_turns():
        if turn.stance is not None and turn.agent_id not in first:
            first[turn.agent_id] = turn
    return first


def _lexicon_votes(trace: Trace) -> dict[str, float]:
    """Fallback for runs without stated stances.

    Uses the product's own polarity function on each agent's last turn. The
    result is weaker than a stated stance and is labelled as such.
    """
    from .report import polarity

    last: dict[str, AgentTurn] = {}
    for turn in trace.iter_turns():
        last[turn.agent_id] = turn
    votes: dict[str, float] = {}
    for agent_id, turn in last.items():
        score = polarity(turn.content or "")
        votes[agent_id] = 2.0 if score > 0.05 else -2.0 if score < -0.05 else 0.0
    return votes


def _confidence(
    n: int, positive: int, negative: int
) -> tuple[float, Confidence]:
    if n <= 0:
        return (0.0, "low")
    sample = min(1.0, n / SAMPLE_FLOOR)
    margin = abs(positive - negative) / n
    dissent = min(positive, negative) / n
    cohesion = 1.0 - min(1.0, 2.0 * dissent)
    score = 0.30 * sample + 0.35 * margin + 0.35 * cohesion
    if score >= 0.70:
        return (round(score, 4), "high")
    if score >= 0.45:
        return (round(score, 4), "medium")
    return (round(score, 4), "low")


def _representative(turns: list[AgentTurn], limit: int = 3) -> tuple[str | None, list[Evidence]]:
    if not turns:
        return (None, [])
    # Prefer a turn with actual text; a like with no text is not a voice.
    voice = next((t for t in turns if (t.content or "").strip()), turns[0])
    evidence = [
        Evidence(ref=t.ref, quote=(t.content or "")[:200])
        for t in turns[:limit]
        if (t.content or "").strip()
    ]
    return ((voice.content or "")[:220] or None, evidence)


def _clusters(
    final: dict[str, AgentTurn], trace: Trace
) -> list[DecisionCluster]:
    """Agents grouped by segment and final side."""
    groups: dict[tuple[str, str], list[AgentTurn]] = defaultdict(list)
    for turn in final.values():
        groups[(turn.segment, _bucket(float(turn.stance or 0)))].append(turn)

    clusters: list[DecisionCluster] = []
    total = max(1, len(final))
    for (segment, side), turns in sorted(
        groups.items(), key=lambda item: (-len(item[1]), item[0][0], item[0][1])
    )[:6]:
        representative, evidence = _representative(turns)
        clusters.append(
            DecisionCluster(
                key=f"{segment}:{side}",
                label=f"{segment} · {side}",
                agents=len(turns),
                share=round(len(turns) / total, 4),
                mean_stance=round(_mean(float(t.stance or 0) for t in turns) or 0.0, 3),
                representative=representative,
                evidence=evidence,
            )
        )
    return clusters


def _movement(trace: Trace) -> list[DecisionCluster]:
    """Agents grouped by how their position moved from first to last."""
    first = _first_turns(trace)
    final = _final_turns(trace)
    groups: dict[str, list[AgentTurn]] = defaultdict(list)
    for agent_id, last in final.items():
        first_turn = first.get(agent_id)
        if first_turn is None:
            continue
        delta = float(last.stance or 0) - float(first_turn.stance or 0)
        if delta > 0:
            key, label = "moved_positive", "Moved toward the product"
        elif delta < 0:
            key, label = "moved_negative", "Moved against the product"
        else:
            key, label = (
                f"stayed_{_bucket(float(last.stance or 0))}",
                f"Stayed {_bucket(float(last.stance or 0))}",
            )
        groups[key].append(last)

    total = max(1, len(final))
    out: list[DecisionCluster] = []
    for key, turns in sorted(groups.items(), key=lambda item: -len(item[1])):
        representative, evidence = _representative(turns)
        out.append(
            DecisionCluster(
                key=key,
                label=label,
                agents=len(turns),
                share=round(len(turns) / total, 4),
                mean_stance=round(
                    _mean(float(t.stance or 0) for t in turns) or 0.0, 3
                ),
                representative=representative,
                evidence=evidence,
            )
        )
    return out


def _board_rows(trace: Trace) -> list[DecisionBoard]:
    """Per-board stance split and the top post, counted from the trace."""
    turns = list(trace.iter_turns())
    scores: Counter[str] = Counter()
    comments: Counter[str] = Counter()
    shares: Counter[str] = Counter()
    for turn in turns:
        for ref in turn.references:
            key = ref.key()
            if turn.action == "like":
                scores[key] += 1
            elif turn.action == "dislike":
                scores[key] -= 1
            elif turn.action == "reply":
                comments[key] += 1
            elif turn.action in ("repost", "quote"):
                shares[key] += 1

    by_platform: dict[str, list[AgentTurn]] = defaultdict(list)
    for turn in turns:
        if turn.platform:
            by_platform[turn.platform].append(turn)

    rows: list[DecisionBoard] = []
    for platform, members in sorted(
        by_platform.items(), key=lambda item: -len(item[1])
    ):
        # A board may contain several turns per agent; the last is the vote.
        final = {
            agent: max(
                (t for t in members if t.agent_id == agent and t.stance is not None),
                key=lambda t: (t.round, t.turn),
            )
            for agent in {t.agent_id for t in members}
            if any(t.agent_id == agent and t.stance is not None for t in members)
        }
        counts = Counter(_bucket(float(t.stance or 0)) for t in final.values())
        unstated = len({t.agent_id for t in members}) - len(final)
        dominant = None
        if final:
            dominant = max(counts, key=lambda key: counts[key])
        posts = [t for t in members if t.action == "post" and (t.content or "").strip()]
        top = max(posts, key=lambda t: (scores[t.ref.key()], t.round, t.turn)) if posts else None
        segments = Counter(t.segment for t in members)
        rows.append(
            DecisionBoard(
                platform=platform,
                display_name=platform.replace("_", " ").title(),
                positive=counts["positive"],
                negative=counts["negative"],
                neutral=counts["neutral"],
                unstated=max(0, unstated),
                dominant_stance=dominant,  # type: ignore[arg-type]
                top_post_quote=(top.content or "")[:220] if top else None,
                top_post_score=scores[top.ref.key()] if top else None,
                top_segment=segments.most_common(1)[0][0] if segments else None,
                evidence=[Evidence(ref=top.ref, quote=(top.content or "")[:200])] if top else [],
            )
        )
    return rows


def _drivers(report: Report, final: dict[str, AgentTurn], trace: Trace) -> list[DecisionDriver]:
    """The few claims that best explain the verdict."""
    priority = {"objection": 0, "highlight": 1, "contrast": 2, "intent": 3}
    claims = sorted(
        (claim for claim in report.claims if claim.kind in priority),
        key=lambda c: (
            priority[c.kind],
            {"high": 0, "medium": 1, "low": 2}.get(c.confidence, 3),
            -len(c.evidence),
        ),
    )
    labels = {
        "objection": "Main objection",
        "highlight": "What landed",
        "contrast": "Where it splits",
        "intent": "Stated intent",
    }
    out: list[DecisionDriver] = []
    seen_kinds: set[str] = set()
    for claim in claims:
        if claim.kind in seen_kinds:
            continue
        seen_kinds.add(claim.kind)
        if len(out) >= 3:
            break
        out.append(
            DecisionDriver(
                label=labels.get(claim.kind, "Finding"),
                text=claim.text,
                evidence=[
                    Evidence(ref=ev.ref, quote=ev.quote) for ev in claim.evidence[:3]
                ],
                claim_id=claim.claim_id,
            )
        )
    if out:
        return out

    # No subject claims: use the strongest voices on each side.
    ordered = sorted(
        final.values(), key=lambda t: float(t.stance or 0)
    )
    for label, turns in (
        ("Against", ordered[:1]),
        ("For", ordered[-1:]),
    ):
        if not turns:
            continue
        representative, evidence = _representative(turns)
        out.append(
            DecisionDriver(
                label=label,
                text=representative or "No text was produced.",
                evidence=evidence,
            )
        )
    return out


def build_decision(trace: Trace, report: Report) -> Decision:
    """Compute the panel's verdict from the trace.

    The function is deterministic and needs no model. It is called when the
    report is built, and can be called again for a report that predates the
    decision field.
    """
    final = _final_turns(trace)
    basis = "stated_stance"
    if not final:
        votes = _lexicon_votes(trace)
        basis = "lexicon_fallback"
        # Use lightweight stand-ins; only the stance and text are read below.
        final = {
            agent_id: last_turn.model_copy(
                update={"stance": int(score), "content": last_turn.content}
            )
            for agent_id, score in votes.items()
            for last_turn in [
                max(
                    (t for t in trace.iter_turns() if t.agent_id == agent_id),
                    key=lambda t: (t.round, t.turn),
                )
            ]
        }

    agents = {turn.agent_id for turn in trace.iter_turns()}
    n_agents = len(agents)
    n = len(final)
    stances = [float(t.stance or 0) for t in final.values()]
    positive = sum(1 for stance in stances if stance > 0)
    negative = sum(1 for stance in stances if stance < 0)
    neutral = sum(1 for stance in stances if stance == 0)
    unstated = max(0, n_agents - n)
    mean = _mean(stances)
    median = _median(stances)
    negative_share = negative / n if n else 0.0
    positive_share = positive / n if n else 0.0

    first = _first_turns(trace)
    first_values = [float(t.stance or 0) for t in first.values()]
    first_mean = _mean(first_values)
    last_mean = mean
    trend: Literal["improving", "worsening", "stable", "unknown"]
    trend_delta: float | None = None
    if first_mean is not None and last_mean is not None and len(first_values) > 0:
        trend_delta = last_mean - first_mean
        if trend_delta >= TREND_THRESHOLD:
            trend = "improving"
        elif trend_delta <= -TREND_THRESHOLD:
            trend = "worsening"
        else:
            trend = "stable"
    else:
        trend = "unknown"

    agreement: Literal["strong", "lean", "divided", "none"]
    if n == 0:
        agreement = "none"
    elif max(positive, negative) / n >= STRONG_AGREEMENT:
        agreement = "strong"
    elif max(positive, negative) / n >= LEAN_AGREEMENT:
        agreement = "lean"
    else:
        agreement = "divided"

    if n == 0:
        verdict = "test_further"
        headline = "Test further. The panel did not state enough positions to decide."
        action = "Run a larger panel, or ask this one for a stated position, before deciding."
    elif n < MIN_DECISION_N:
        verdict = "test_further"
        headline = (
            f"Test further. Only {n} agents stated a position, below the "
            f"{MIN_DECISION_N}-agent decision floor."
        )
        action = "Run a larger panel before treating this as a launch decision."
    elif negative > positive and (
        negative_share >= DECISIVE_SHARE or (mean is not None and mean <= -DECISIVE_MEAN)
    ):
        verdict = "do_not_proceed"
        headline = (
            f"Do not ship this as written. {negative} of {n} agents ended against it."
        )
        action = "Rework the main objection and run the panel again."
    elif positive > negative and (
        positive_share >= DECISIVE_SHARE or (mean is not None and mean >= DECISIVE_MEAN)
    ):
        verdict = "proceed"
        headline = (
            f"Proceed. {positive} of {n} agents ended in favour."
        )
        action = "Proceed, and keep the main dissent in the launch plan."
    elif positive > negative:
        verdict = "proceed_with_changes"
        headline = (
            f"Proceed, but change one thing first. {positive} of {n} agents were "
            f"in favour and {negative} against."
        )
        action = "Keep the product and change the main objection before launch."
    else:
        verdict = "test_further"
        headline = (
            f"Do not ship yet. The panel split {positive} to {negative}; "
            "test the deciding group first."
        )
        action = "Run a larger or segment-specific panel on the group that decides this."

    score, confidence = _confidence(n, positive, negative)
    dissent_share = (min(positive, negative) / n) if n else 0.0
    drivers = _drivers(report, final, trace)
    clusters = _clusters(final, trace)
    movement = _movement(trace)

    # Evidence for the decision itself: the most negative and most positive
    # final voices, plus the largest cluster's representative.
    ordered = sorted(final.values(), key=lambda t: float(t.stance or 0))
    decisions_evidence: list[Evidence] = []
    for turn in ([ordered[0]] if ordered else []) + ([ordered[-1]] if len(ordered) > 1 else []):
        if (turn.content or "").strip():
            decisions_evidence.append(
                Evidence(ref=turn.ref, quote=(turn.content or "")[:200])
            )
    for cluster in clusters[:1]:
        decisions_evidence.extend(cluster.evidence[:1])

    caveats = [
        "This is the synthetic panel's decision, not a prediction about real people. "
        "It is a fixed rule applied to generated stances.",
        "One vote per agent, using the last stance it stated. Unstated agents are "
        "counted in the panel size but do not vote.",
        f"Rule: {RULE}",
    ]
    if n and n < MIN_DECISION_N:
        caveats.append(
            f"Only {n} agents stated a position, below the {MIN_DECISION_N}-agent "
            "decision floor, so the verdict is to test further rather than to "
            "proceed or reject."
        )
    elif n and n < SAMPLE_FLOOR:
        caveats.append(
            f"Only {n} agents stated a position, below the {SAMPLE_FLOOR}-agent "
            "confidence floor. The verdict stands, but the confidence is limited."
        )
    if agreement in ("divided", "lean"):
        caveats.append(
            f"The panel is {agreement}, not unanimous. The verdict is the rule's "
            "decision; the dissent is shown beside it."
        )
    if basis == "lexicon_fallback":
        caveats.append(
            "No agent stated a stance. The vote uses the product's lexicon polarity "
            "on each agent's last turn, which is weaker than a stated position."
        )
    if trend == "unknown":
        caveats.append("Only one round carried stated positions, so no trend is claimed.")
    if unstated:
        caveats.append(
            f"{unstated} of {n_agents} agents never stated a position and are not in "
            "the vote."
        )

    return Decision(
        method=f"{DECISION_VERSION}:{basis}",
        verdict=verdict,
        headline=headline,
        action=action,
        confidence=confidence,
        confidence_score=score,
        agreement=agreement,
        trend=trend,
        n_stated=n,
        n_agents=n_agents,
        positive=positive,
        negative=negative,
        neutral=neutral,
        unstated=unstated,
        mean_stance=round(mean, 3) if mean is not None else None,
        median_stance=round(median, 3) if median is not None else None,
        polarization=_polarization(stances),
        first_mean=round(first_mean, 3) if first_mean is not None else None,
        last_mean=round(last_mean, 3) if last_mean is not None else None,
        trend_delta=round(trend_delta, 3) if trend_delta is not None else None,
        dissent_share=round(dissent_share, 4),
        drivers=drivers,
        clusters=clusters,
        movement=movement,
        boards=_board_rows(trace),
        evidence=decisions_evidence,
        caveats=caveats,
    )
