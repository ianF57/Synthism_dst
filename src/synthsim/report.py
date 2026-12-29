"""ReportBuilder — JSON and Markdown, every claim cited to a round and agent turn.

Two invariants are enforced here and tested in ``tests/test_report.py``:

1. **No uncited claim.** ``Claim.evidence`` has ``min_length=1`` in the schema,
   and :meth:`ReportBuilder.build` refuses to emit a claim it cannot ground.
2. **No dangling citation.** :meth:`verify_traceability` resolves every
   ``TurnRef`` against the trace; a report citing a turn that does not exist is
   a build failure, not a warning.

Every report carries ``synthetic_not_validated: true``. That field is not
configurable — the schema validator rejects a report that tries to clear it.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Iterable

from . import config as config_module
from .decision import build_decision
from .engine.boards import PLATFORMS
from .schemas import (
    BoardSummary,
    Claim,
    Decision,
    EngineInfo,
    Evidence,
    Overview,
    Report,
    TokenTotals,
    Trace,
    TurnRef,
)
from .tokenize import content_tokens, recurring_phrases

log = logging.getLogger(__name__)

#: Deliberately small, transparent polarity lexicon. A lexicon (not a model)
#: is used so that every sentiment figure in a report is reproducible by hand.
POSITIVE = frozenset(
    """good great love like liked likes useful helpful value worth buy bought
    recommend recommended impressive solid reliable easy fast cheap affordable
    works better best happy pleased excited""".split()
)
NEGATIVE = frozenset(
    """bad poor hate dislike disliked useless unhelpful expensive costly slow
    broken confusing unreliable buggy waste avoid avoid overpriced disappointed
    problem problems issue issues fails failed worse worst annoying""".split()
)

CAVEATS = [
    "Synthetic output. These are generated agent responses, not statements by "
    "real people, and are not a measurement of any real population.",
    "A first diagnostic audit of the generator has been performed "
    "(docs/bias_audit.md). It describes properties of this output and is not a "
    "finding that the output is free of bias: no fairness metric is computed, no "
    "real-world outcome data is loaded or compared against, and no decision is "
    "made about any person. Nothing here has been shown to predict anything.",
    "Personas are derived from broad category definitions only, at a fixed "
    "seed; changing the seed changes the population.",
]

MAX_EVIDENCE_PER_CLAIM = 6

#: A phrase used by this share of turns or more is treated as background
#: vocabulary: it is what the brief itself pushed, and everybody echoing it is
#: not a finding about the panel. Below the cut, the phrase is eligible to be
#: reported as recurring (see :func:`synthsim.tokenize.recurring_phrases`).
BACKGROUND_SHARE = 0.7

MAX_OBJECTION_CLAIMS = 3
MAX_PHRASE_CLAIMS = 3

#: Fixed cue phrases for the subject findings. Lexical by design, not a model:
#: every figure a report states has to be recomputable by hand from the trace,
#: and a phrase list can be checked by reading it. The cost is that a turn
#: which objects indirectly is missed and a turn that mentions a cue in passing
#: is counted. Every claim built from these carries :data:`CUES_CAVEAT`.
PRICE_CUES = (
    "too expensive",
    "overpriced",
    "expensive",
    "price is high",
    "price point is high",
    "costs too much",
    "cost too much",
    "can't afford",
    "cannot afford",
    "hard to justify",
    "not worth",
)
CLARITY_CUES = (
    "confusing",
    "unclear",
    "don't understand",
    "do not understand",
    "not sure what",
    "hard to tell",
    "can't tell what",
    "what does it actually",
)
TRUST_CUES = (
    "skeptical",
    "sceptical",
    "not convinced",
    "don't trust",
    "do not trust",
    "sounds too good",
    "too good to be true",
    "gimmick",
    "hard to believe",
)
FIT_CUES = (
    "not for me",
    "not my kind",
    "doesn't fit",
    "does not fit",
    "wrong audience",
    "not what i need",
    "no use for",
    "not relevant",
)
EFFORT_CUES = (
    "takes too long",
    "too complicated",
    "too complex",
    "hassle",
    "too much effort",
    "steep learning",
)
PRIVACY_CUES = (
    "worried about privacy",
    "privacy concern",
    "privacy concerns",
    "share my data",
    "who sees my data",
    "track my data",
    "data collection",
)

#: ``(category, cues)``, in the order a claim is labelled. A turn can match
#: more than one category; that is stated in the claim's basis rather than
#: hidden by picking a winner.
OBJECTION_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("price", PRICE_CUES),
    ("clarity", CLARITY_CUES),
    ("trust", TRUST_CUES),
    ("fit", FIT_CUES),
    ("effort", EFFORT_CUES),
    ("privacy", PRIVACY_CUES),
)

HIGHLIGHT_CUES = (
    "i like",
    "i love",
    "love the",
    "love how",
    "really like",
    "great",
    "smart",
    "clever",
    "impressive",
    "appealing",
    "works for me",
    "stand out",
    "standout",
    "my favourite",
    "my favorite",
    "exactly what",
)
POSITIVE_INTENT_CUES = (
    "i'd try",
    "i would try",
    "i'd buy",
    "i would buy",
    "i'll buy",
    "i will buy",
    "sign me up",
    "would subscribe",
    "i'd subscribe",
    "would pay",
    "happy to pay",
    "worth paying",
    "i'm in",
    "count me in",
    "definitely try",
    "definitely buy",
)
NEGATIVE_INTENT_CUES = (
    "i'd pass",
    "i would pass",
    "wouldn't buy",
    "would not buy",
    "won't buy",
    "will not buy",
    "not going to buy",
    "i'll skip",
    "no thanks",
    "not interested",
    "count me out",
)

CUES_CAVEAT = (
    "Matched with a fixed cue-phrase list, not by reading the sentence: an "
    "indirect mention is missed and a passing mention is counted. Open a "
    "citation to read the turn."
)
INTENT_CAVEAT = (
    "This is a sentence an agent wrote in character. It is not a purchase, "
    "and nothing about it has been validated against real behaviour."
)

#: What a board-activity claim is and is not. The routing is the engine's.
BOARD_ROUTING_CAVEAT = (
    "Board assignment is structural and deterministic: each agent has a home "
    "board, and a small share of turns spills to another. These counts describe "
    "this panel's routing, not the reach of a real platform."
)

#: What a stance claim is and is not. Every number in it comes from the trace.
SOCIAL_CAVEAT = (
    "Stance is a number the agent wrote in character. A visible score is the "
    "likes minus dislikes already recorded in this trace, not interest from a "
    "real audience, and reaction targets are chosen deterministically rather "
    "than sampled at random."
)

#: What an action-count claim is and is not.
BOARD_ACTIVITY_CAVEAT = (
    "These are actions the synthetic agents took in this trace, counted from "
    "the turn records. They are not platform metrics: nothing here measures "
    "reach, impressions or a real audience."
)

#: What an influence claim is and is not. The comparison is observational.
BOARD_INFLUENCE_CAVEAT = (
    "This compares stated stances with a peer signal recorded at the moment "
    "each turn was written. It is an association inside this trace, not a "
    "causal effect: the engine chooses reaction targets and board routes "
    "deterministically, and a real platform would differ. It does not show "
    "that the board changed anyone's mind."
)

#: A stance comparison needs both sides populated before it is worth stating.
SOCIAL_MIN_GROUP = 5

#: Fewer agents than this with a stated stance is an anecdote, not a panel.
SOCIAL_STANCE_MIN_AGENTS = 4

#: Markdown sections, in reading order. ``(title, kinds)``.
CLAIM_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Objections", ("objection",)),
    ("What landed", ("highlight",)),
    ("Stated intent", ("intent",)),
    ("How the boards went", ("social",)),
    ("Segment contrasts", ("contrast",)),
    ("Recurring phrases", ("phrase",)),
    ("How the panel behaved", ("volume", "action", "stance", "structure")),
)
_SECTIONED_KINDS = frozenset(kind for _, kinds in CLAIM_SECTIONS for kind in kinds)


def polarity(text: str) -> float:
    """Lexicon polarity in [-1, 1] for a single turn."""
    toks = content_tokens(text, drop_stopwords=False)
    pos = len(toks & POSITIVE)
    neg = len(toks & NEGATIVE)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def overview_statements(overview: Overview | None) -> list[tuple[str, Any]]:
    """Every citable statement in an overview, labelled by where it sits.

    The label is what lets a caller report *which* statement failed the citation
    check (and therefore gets dropped) instead of only that something did. It is
    stable and human-readable: ``overview.consensus``, ``overview.themes[2]``,
    ``overview.recommendations[0]``.
    """
    if overview is None:
        return []
    found: list[tuple[str, Any]] = []
    if overview.consensus is not None:
        found.append(("overview.consensus", overview.consensus))
    if overview.feeling is not None:
        found.append(("overview.feeling", overview.feeling))
    for index, theme in enumerate(overview.themes):
        found.append((f"overview.themes[{index}]", theme))
    for index, recommendation in enumerate(overview.recommendations):
        found.append((f"overview.recommendations[{index}]", recommendation))
    for index, step in enumerate(overview.next_steps):
        found.append((f"overview.next_steps[{index}]", step))
    return found


class ReportBuilder:
    """Turns a :class:`Trace` into a cited :class:`Report`."""

    def __init__(self, settings: config_module.Settings | None = None) -> None:
        self.settings = settings or config_module.get_settings()

    # ------------------------------------------------------------------ build
    def build(
        self,
        trace: Trace,
        token_totals: TokenTotals | None = None,
        cost_usd: float | None = None,
    ) -> Report:
        totals = token_totals or trace.usage_totals()
        claims: list[Claim] = []
        counter = iter(range(1, 10_000))

        # Subject findings first: what the panel objected to, what it liked,
        # what it said it would do, and where those split by segment. A reader
        # acting on the report acts on these. The mechanical families below
        # describe how the panel behaved while saying it.
        claims.extend(self._objection_claims(trace, counter))
        claims.extend(self._highlight_claims(trace, counter))
        claims.extend(self._intent_claims(trace, counter))
        claims.extend(self._social_claims(trace, counter))
        claims.extend(self._contrast_claims(trace, counter))
        claims.extend(self._phrase_claims(trace, counter))
        claims.extend(self._volume_claims(trace, counter))
        claims.extend(self._action_claims(trace, counter))
        claims.extend(self._stance_claims(trace, counter))
        claims.extend(self._structure_claims(trace, counter))

        report = Report(
            run_id=trace.run_id,
            generated_at=datetime.now(timezone.utc),
            synthetic_not_validated=True,
            engine=trace.engine,
            persona_count=trace.persona_count,
            round_count=len(trace.rounds),
            seed=trace.seed,
            token_totals=totals,
            cost_usd=cost_usd,
            claims=claims,
            boards=self._board_summaries(trace),
            caveats=list(CAVEATS) + list(trace.warnings),
        )
        # The decision is computed from the trace, not written by a model. It
        # is attached after construction because it cites the report's claims.
        report.decision = build_decision(trace, report)

        missing = self.verify_traceability(report, trace)
        if missing:
            raise ValueError(
                f"report cites {len(missing)} turn(s) absent from the trace: "
                f"{missing[:5]}"
            )
        return report

    # ----------------------------------------------------------------- claims
    def _claim(
        self,
        counter: Iterable[int],
        text: str,
        turns: list,
        confidence: str,
        basis: str,
        caveats: list[str] | None = None,
        kind: str = "generic",
    ) -> Claim:
        evidence = [
            Evidence(ref=t.ref, quote=(t.content or "")[:200])
            for t in turns[:MAX_EVIDENCE_PER_CLAIM]
        ]
        if not evidence:  # defensive: the schema would reject this anyway
            raise ValueError(f"refusing to emit uncited claim: {text!r}")
        return Claim(
            claim_id=f"C{next(iter(counter))}",
            kind=kind,  # type: ignore[arg-type]
            text=text,
            confidence=confidence,  # type: ignore[arg-type]
            confidence_basis=basis,
            evidence=evidence,
            caveats=caveats or [],
        )

    # -------------------------------------------------------- subject claims
    @staticmethod
    def _cue_hits(text: str, cues: tuple[str, ...]) -> list[str]:
        """The cue phrases in ``cues`` that occur in ``text`` (case-folded)."""
        lowered = (text or "").lower()
        return [cue for cue in cues if cue in lowered]

    @classmethod
    def _top_cue(cls, turns: list, cues: tuple[str, ...]) -> str:
        """The cue phrase seen in the most matched turns (ties: alphabetical)."""
        counts: dict[str, int] = {}
        for turn in turns:
            for cue in cls._cue_hits(turn.content, cues):
                counts[cue] = counts.get(cue, 0) + 1
        if not counts:
            return cues[0]
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    def _objection_claims(self, trace: Trace, counter) -> list[Claim]:
        """What the panel pushed back on, grouped by objection class.

        This is the family a product team can act on: "price" objections are a
        thing to change or communicate about, while "reply was the most
        frequent action" is not.
        """
        turns = list(trace.iter_turns())
        if not turns:
            return []
        by_category: dict[str, list] = {}
        for turn in turns:
            for category, cues in OBJECTION_CUES:
                if self._cue_hits(turn.content, cues):
                    by_category.setdefault(category, []).append(turn)
        ranked = sorted(by_category.items(), key=lambda kv: (-len(kv[1]), kv[0]))

        cue_table = dict(OBJECTION_CUES)
        claims = []
        for index, (category, matched) in enumerate(ranked[:MAX_OBJECTION_CLAIMS]):
            top_cue = self._top_cue(matched, cue_table[category])
            share = len(matched) / len(turns)
            opener = (
                f"The most common objection is about {category}"
                if index == 0
                else f"An objection about {category} also appears"
            )
            claims.append(
                self._claim(
                    counter,
                    f"{opener}: {len(matched)} of {len(turns)} turns "
                    f"({share:.0%}) carry it, most often as \"{top_cue}\".",
                    matched,
                    "high"
                    if len(matched) >= 8
                    else "medium"
                    if len(matched) >= 4
                    else "low",
                    f"n={len(matched)} turns matched the fixed {category} cue "
                    f"list; a turn can match more than one category.",
                    caveats=[CUES_CAVEAT],
                    kind="objection",
                )
            )
        return claims

    def _highlight_claims(self, trace: Trace, counter) -> list[Claim]:
        """What landed: the detail most often named by the turn's praise."""
        turns = list(trace.iter_turns())
        positive = [t for t in turns if self._cue_hits(t.content, HIGHLIGHT_CUES)]
        if len(positive) < 2:
            return []
        found = recurring_phrases(
            [(t.agent_id, t.content or "") for t in positive],
            min_turns=2,
            min_agents=2,
            max_share=BACKGROUND_SHARE,
            limit=1,
        )
        if found:
            phrase, indexes = found[0]
            named = [positive[i] for i in indexes]
            text = (
                f"{len(positive)} turns react positively to the material; the "
                f"detail most often named in them is \"{phrase}\" "
                f"({len(named)} turns)."
            )
            basis = (
                f"n={len(positive)} turns matched the fixed positive-cue list; "
                f"\"{phrase}\" is the most recurring phrase among them "
                f"(n={len(named)} turns)."
            )
            evidence = named
        else:
            text = (
                f"{len(positive)} turns carry an explicit positive reaction "
                f"(such as \"i like\" or \"great\")."
            )
            basis = f"n={len(positive)} turns matched the fixed positive-cue list."
            evidence = positive
        return [
            self._claim(
                counter,
                text,
                evidence,
                "medium" if len(positive) >= 5 else "low",
                basis,
                caveats=[CUES_CAVEAT],
                kind="highlight",
            )
        ]

    def _intent_claims(self, trace: Trace, counter) -> list[Claim]:
        """What the panel said it would do, in its own stated words."""
        turns = list(trace.iter_turns())
        if not turns:
            return []
        claims = []
        for cues, label in (
            (POSITIVE_INTENT_CUES, "state an intent to try or buy"),
            (NEGATIVE_INTENT_CUES, "say they would pass"),
        ):
            matched = [t for t in turns if self._cue_hits(t.content, cues)]
            if len(matched) < 2:
                continue
            top_cue = self._top_cue(matched, cues)
            share = len(matched) / len(turns)
            claims.append(
                self._claim(
                    counter,
                    f"{len(matched)} of {len(turns)} turns ({share:.0%}) {label}, "
                    f"most often as \"{top_cue}\".",
                    matched,
                    "medium" if len(matched) >= 5 else "low",
                    f"n={len(matched)} turns matched the fixed intent cue list.",
                    caveats=[INTENT_CAVEAT],
                    kind="intent",
                )
            )
        return claims

    def _board_summaries(self, trace: Trace) -> list[BoardSummary]:
        """Per-board counts and influence comparisons, derived from the trace.

        Every value here is a count or a mean over ``AgentTurn`` records. The
        influence fields compare stances of turns that saw different peer
        signals; they are associations in the trace, not causal effects.
        """
        by_platform: dict[str, list] = {}
        for turn in trace.iter_turns():
            if turn.platform:
                by_platform.setdefault(turn.platform, []).append(turn)

        summaries: list[BoardSummary] = []
        for platform, turns in by_platform.items():
            profile = PLATFORMS.get(platform)
            display_name = profile.display_name if profile else platform
            feed_mode = profile.feed_mode if profile else "recency"

            def count(*actions: str) -> int:
                return sum(1 for t in turns if t.action in actions)

            stance_turns = [t for t in turns if t.stance is not None]
            by_round: dict[int, list] = {}
            for turn in stance_turns:
                by_round.setdefault(turn.round, []).append(turn)
            first_round = by_round[min(by_round)] if by_round else []
            final_round = by_round[max(by_round)] if by_round else []
            first_mean = (
                sum(t.stance for t in first_round) / len(first_round)
                if first_round
                else None
            )
            final_mean = (
                sum(t.stance for t in final_round) / len(final_round)
                if final_round
                else None
            )

            reactive = [
                t for t in turns if t.stance is not None and t.social_proof is not None
            ]
            upvoted = [t for t in reactive if t.social_proof >= 1]
            unscored = [t for t in reactive if t.social_proof <= 0]

            per_agent: dict[str, list] = {}
            for turn in turns:
                per_agent.setdefault(turn.agent_id, []).append(turn)
            movers = moved_with = moved_against = moved_without = 0
            for agent_turns in per_agent.values():
                stated = [t for t in agent_turns if t.stance is not None]
                if len(stated) < 2:
                    continue
                first, last = stated[0], stated[-1]
                if first.stance == last.stance:
                    continue
                movers += 1
                direction = (last.stance > first.stance) - (last.stance < first.stance)
                mood = last.peer_stance_mean
                if mood is None or abs(mood) < 1e-9:
                    moved_without += 1
                elif (mood > 0) == (direction > 0):
                    moved_with += 1
                else:
                    moved_against += 1

            canonical = {
                "post",
                "reply",
                "repost",
                "quote",
                "like",
                "dislike",
                "ignore",
            }
            summaries.append(
                BoardSummary(
                    platform=platform,
                    display_name=display_name,
                    feed_mode=feed_mode,  # type: ignore[arg-type]
                    turns=len(turns),
                    agents=len({t.agent_id for t in turns}),
                    posts=count("post"),
                    comments=count("reply"),
                    shares=count("repost", "quote"),
                    likes=count("like"),
                    dislikes=count("dislike"),
                    ignores=count("ignore"),
                    other_actions=sum(1 for t in turns if t.action not in canonical),
                    max_depth=max((t.depth for t in turns), default=0),
                    mean_depth=(
                        sum(t.depth for t in turns) / len(turns) if turns else 0.0
                    ),
                    first_round_mean_stance=first_mean,
                    final_round_mean_stance=final_mean,
                    stance_delta=(
                        final_mean - first_mean
                        if first_mean is not None and final_mean is not None
                        else None
                    ),
                    stance_agents=len({t.agent_id for t in stance_turns}),
                    upvoted_reaction_stance_mean=(
                        sum(t.stance for t in upvoted) / len(upvoted)
                        if upvoted
                        else None
                    ),
                    upvoted_reaction_n=len(upvoted),
                    unscored_reaction_stance_mean=(
                        sum(t.stance for t in unscored) / len(unscored)
                        if unscored
                        else None
                    ),
                    unscored_reaction_n=len(unscored),
                    movers=movers,
                    moved_with_board_mood=moved_with,
                    moved_against_board_mood=moved_against,
                    moved_without_board_mood=moved_without,
                )
            )
        return sorted(summaries, key=lambda s: (-s.turns, s.platform))

    def _social_claims(self, trace: Trace, counter) -> list[Claim]:
        """How the boards went, and what moved the panel on them.

        Only runs with message boards carry ``platform`` on their turns; a run
        without boards gets no claims here, not empty ones. Everything is a
        count or a mean over the trace — the routing, the stated stances, and
        the visible score each reaction answered — so every number can be
        recomputed from the saved trace by hand.
        """
        board_turns = [t for t in trace.iter_turns() if t.platform]
        if not board_turns:
            return []

        def name(key: str) -> str:
            profile = PLATFORMS.get(key)
            return profile.display_name if profile else key

        by_platform: dict[str, list] = {}
        for turn in board_turns:
            by_platform.setdefault(turn.platform, []).append(turn)
        total = len(board_turns)
        ordered = sorted(by_platform.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        top_key, top_turns = ordered[0]
        top_agents = len({t.agent_id for t in top_turns})

        claims: list[Claim] = []
        if len(by_platform) == 1:
            claims.append(
                self._claim(
                    counter,
                    f"All {total} turns were posted to the {name(top_key)} board, "
                    f"from {top_agents} agent(s).",
                    top_turns,
                    "high" if total >= 10 else "low",
                    f"n={total} turns, all with the same board.",
                    caveats=[BOARD_ROUTING_CAVEAT],
                    kind="social",
                )
            )
        else:
            claims.append(
                self._claim(
                    counter,
                    f"The {name(top_key)} board carried the most turns "
                    f"({len(top_turns)} of {total}, {len(top_turns) / total:.0%}) "
                    f"from {top_agents} agent(s).",
                    top_turns,
                    "high" if total >= 10 else "low",
                    f"n={total} turns with a board; {len(top_turns)} on this board.",
                    caveats=[BOARD_ROUTING_CAVEAT],
                    kind="social",
                )
            )
            if len(by_platform) >= 3:
                breakdown = ", ".join(
                    f"{name(key)} {len(turns)}" for key, turns in ordered
                )
                # One turn per board, so the citation set is the breakdown.
                representatives = [turns[0] for _, turns in ordered]
                claims.append(
                    self._claim(
                        counter,
                        f"Turns per board: {breakdown}.",
                        representatives,
                        "high",
                        f"n={total} turns across {len(by_platform)} boards.",
                        caveats=[BOARD_ROUTING_CAVEAT],
                        kind="social",
                    )
                )

        # Stated stances: first and last word from each agent, in trace order.
        first_last: dict[str, tuple] = {}
        for turn in board_turns:
            if turn.stance is None:
                continue
            first, _ = first_last.get(turn.agent_id, (turn, turn))
            first_last[turn.agent_id] = (first, turn)

        if len(first_last) >= SOCIAL_STANCE_MIN_AGENTS:
            movers = [
                (first, last)
                for first, last in first_last.values()
                if first.stance != last.stance
            ]
            up = sum(1 for first, last in movers if last.stance > first.stance)
            down = sum(1 for first, last in movers if last.stance < first.stance)
            if movers:
                claims.append(
                    self._claim(
                        counter,
                        f"{len(movers)} of the {len(first_last)} agents that stated a "
                        f"stance moved it by the end ({up} up, {down} down).",
                        [last for _, last in movers],
                        "medium",
                        f"n={len(first_last)} agents with a stated stance; the first "
                        f"and last stated value compared.",
                        caveats=[SOCIAL_CAVEAT],
                        kind="social",
                    )
                )

            finals = [last for _, last in first_last.values()]
            mean = sum(t.stance for t in finals) / len(finals)
            positive = sum(1 for t in finals if t.stance > 0)
            negative = sum(1 for t in finals if t.stance < 0)
            neutral = len(finals) - positive - negative
            claims.append(
                self._claim(
                    counter,
                    f"At the end, {positive} of the {len(finals)} agents whose last "
                    f"turn stated a stance were positive, {negative} negative and "
                    f"{neutral} neutral (mean {mean:+.1f}).",
                    finals,
                    "medium" if len(finals) >= 10 else "low",
                    f"n={len(finals)} agents; the last stated stance of each.",
                    caveats=[SOCIAL_CAVEAT],
                    kind="social",
                )
            )

        # Reactions, split by the score the reacting agent could see.
        reactive = [t for t in board_turns if t.stance is not None and t.social_proof is not None]
        upvoted = [t for t in reactive if t.social_proof >= 1]
        unscored = [t for t in reactive if t.social_proof <= 0]
        if len(upvoted) >= SOCIAL_MIN_GROUP and len(unscored) >= SOCIAL_MIN_GROUP:
            mean_up = sum(t.stance for t in upvoted) / len(upvoted)
            mean_rest = sum(t.stance for t in unscored) / len(unscored)
            claims.append(
                self._claim(
                    counter,
                    f"Reactions to posts the board had already upvoted (visible "
                    f"score of +1 or more) carried a mean stated stance of "
                    f"{mean_up:+.1f} (n={len(upvoted)}); reactions to posts with no "
                    f"visible upvotes averaged {mean_rest:+.1f} (n={len(unscored)}).",
                    upvoted[:3] + unscored[:3],
                    "medium" if min(len(upvoted), len(unscored)) >= 10 else "low",
                    f"n={len(upvoted)} reactions to upvoted posts and "
                    f"{len(unscored)} to posts without upvotes; means of the stated "
                    f"stances, not per-agent counts.",
                    caveats=[SOCIAL_CAVEAT],
                    kind="social",
                )
            )

        # What each board did, action by action. The named boards make
        # comments, shares and reactions distinguishable, so the report says
        # which of them the panel actually used instead of calling every turn
        # a "post".
        summaries = self._board_summaries(trace)
        for summary in summaries[:4]:
            members = by_platform[summary.platform]
            profile = PLATFORMS.get(summary.platform)
            parts = [f"{summary.posts} post(s)", f"{summary.comments} comment(s)"]
            if summary.shares:
                label = (
                    profile.share_label
                    if profile is not None and profile.share_label
                    else "shares"
                )
                parts.append(f"{summary.shares} {label}")
            reactions = summary.likes + summary.dislikes
            if reactions:
                parts.append(f"{reactions} reaction(s)")
            if summary.ignores:
                parts.append(f"{summary.ignores} ignored")
            evidence = []
            for action in ("post", "reply", "repost", "quote", "like", "dislike", "ignore"):
                found = next((t for t in members if t.action == action), None)
                if found is not None:
                    evidence.append(found)
            claims.append(
                self._claim(
                    counter,
                    f"On {summary.display_name}, {summary.agents} agent(s) produced "
                    f"{summary.turns} turns: {', '.join(parts)}.",
                    evidence or members[:1],
                    "high" if summary.turns >= 10 else "low",
                    f"n={summary.turns} turns on this board; counts by recorded action.",
                    caveats=[BOARD_ACTIVITY_CAVEAT],
                    kind="social",
                )
            )

        # Thread shape: how much of the board was conversation rather than
        # broadcasting, and how deep the replies went. A top-level *post* is an
        # action `post` at depth 0. Reactions and shares inherit their target's
        # depth, so counting every depth-0 turn would have counted them as
        # posts, and the busiest "post" could have been a comment.
        top_level = [t for t in board_turns if t.action == "post" and t.depth == 0]
        top_level_keys = {t.ref.key() for t in top_level}
        comments = [t for t in board_turns if t.action == "reply"]
        if len(top_level) >= 1 and len(comments) >= 2:
            by_key = {t.ref.key(): t for t in board_turns}
            counts: dict[str, int] = {}
            for turn in comments:
                if turn.references:
                    key = turn.references[0].key()
                    if key in top_level_keys:
                        counts[key] = counts.get(key, 0) + 1
            if counts:
                busiest_key, busiest_n = sorted(
                    counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[0]
                busiest = by_key.get(busiest_key)
                cited = [
                    t
                    for t in comments
                    if t.references and t.references[0].key() == busiest_key
                ][:3]
                evidence = ([busiest] if busiest is not None else []) + cited
                claims.append(
                    self._claim(
                        counter,
                        f"{len(top_level)} top-level posts drew {len(comments)} "
                        f"comments; the busiest post drew {busiest_n} and threads "
                        f"reached depth {max(t.depth for t in board_turns)}.",
                        evidence or comments[:1],
                        "medium" if len(comments) >= 5 else "low",
                        f"n={len(comments)} comments across {len(counts)} "
                        f"commented-on turns; depth is the recorded nested-comment "
                        f"depth.",
                        caveats=[BOARD_ACTIVITY_CAVEAT],
                        kind="social",
                    )
                )

        # Board mood: the mean stated stance at the first and last round that
        # carried one, per board. A board that did not move is not reported as
        # moving; a board below the agent floor is an anecdote and is skipped.
        for summary in summaries[:3]:
            if (
                summary.stance_agents < SOCIAL_STANCE_MIN_AGENTS
                or summary.first_round_mean_stance is None
                or summary.final_round_mean_stance is None
                or summary.stance_delta is None
                or abs(summary.stance_delta) < 0.1
            ):
                continue
            members = by_platform[summary.platform]
            stance_members = [t for t in members if t.stance is not None]
            rounds = sorted({t.round for t in stance_members})
            first_round = [t for t in stance_members if t.round == rounds[0]]
            final_round = [t for t in stance_members if t.round == rounds[-1]]
            direction = "up" if summary.stance_delta > 0 else "down"
            claims.append(
                self._claim(
                    counter,
                    f"On {summary.display_name}, the mean stated stance moved "
                    f"{direction} from {summary.first_round_mean_stance:+.1f} in "
                    f"round {rounds[0]} to {summary.final_round_mean_stance:+.1f} "
                    f"in round {rounds[-1]} (n={summary.stance_agents} agents).",
                    first_round[:3] + final_round[:3],
                    "medium" if summary.stance_agents >= 10 else "low",
                    f"n={summary.stance_agents} agents with a stated stance on "
                    f"this board; means of the first and last rounds that carried "
                    f"one.",
                    caveats=[SOCIAL_CAVEAT],
                    kind="social",
                )
            )

        # Influence: did agents move with the mood they had just read? This is
        # the claim a reader will take as "the boards changed the verdict", so
        # it is stated as an association and carries the caveat that says so.
        per_agent: dict[str, list] = {}
        for turn in board_turns:
            per_agent.setdefault(turn.agent_id, []).append(turn)
        with_mood: list = []
        against_mood: list = []
        without_mood: list = []
        for agent_turns in per_agent.values():
            stated = [t for t in agent_turns if t.stance is not None]
            if len(stated) < 2:
                continue
            first, last = stated[0], stated[-1]
            if first.stance == last.stance:
                continue
            direction = (last.stance > first.stance) - (last.stance < first.stance)
            mood = last.peer_stance_mean
            if mood is None or abs(mood) < 1e-9:
                without_mood.append(last)
            elif (mood > 0) == (direction > 0):
                with_mood.append(last)
            else:
                against_mood.append(last)
        movers = len(with_mood) + len(against_mood) + len(without_mood)
        if movers >= SOCIAL_STANCE_MIN_AGENTS:
            claims.append(
                self._claim(
                    counter,
                    f"Of the {movers} agents whose stated stance moved, "
                    f"{len(with_mood)} moved in the direction of the board mood "
                    f"they last saw, {len(against_mood)} moved against it, and "
                    f"{len(without_mood)} moved where no mood was recorded.",
                    with_mood[:3] + against_mood[:3] + without_mood[:1],
                    "medium" if movers >= 10 else "low",
                    f"n={movers} agents with at least two stated stances that "
                    f"differ; movement direction compared with the mean peer "
                    f"stance on the last turn.",
                    caveats=[BOARD_INFLUENCE_CAVEAT],
                    kind="social",
                )
            )

        # Comments and shares as separate peer signals from the score. A busy
        # thread is not the same cue as a high score, and the named boards make
        # them distinguishable.
        comment_reactive = [
            t
            for t in board_turns
            if t.stance is not None and t.social_proof_comments is not None
        ]
        commented = [t for t in comment_reactive if t.social_proof_comments >= 1]
        uncommented = [t for t in comment_reactive if t.social_proof_comments == 0]
        if len(commented) >= SOCIAL_MIN_GROUP and len(uncommented) >= SOCIAL_MIN_GROUP:
            mean_commented = sum(t.stance for t in commented) / len(commented)
            mean_uncommented = sum(t.stance for t in uncommented) / len(uncommented)
            claims.append(
                self._claim(
                    counter,
                    f"Reactions to posts that already had comments carried a mean "
                    f"stated stance of {mean_commented:+.1f} (n={len(commented)}); "
                    f"reactions to posts with no comments averaged "
                    f"{mean_uncommented:+.1f} (n={len(uncommented)}).",
                    commented[:3] + uncommented[:3],
                    "medium" if min(len(commented), len(uncommented)) >= 10 else "low",
                    f"n={len(commented)} reactions to commented posts and "
                    f"{len(uncommented)} to uncommented posts; means of the stated "
                    f"stances, not per-agent counts.",
                    caveats=[BOARD_INFLUENCE_CAVEAT],
                    kind="social",
                )
            )

        share_reactive = [
            t
            for t in board_turns
            if t.stance is not None and t.social_proof_shares is not None
        ]
        shared = [t for t in share_reactive if t.social_proof_shares >= 1]
        unshared = [t for t in share_reactive if t.social_proof_shares == 0]
        if len(shared) >= SOCIAL_MIN_GROUP and len(unshared) >= SOCIAL_MIN_GROUP:
            mean_shared = sum(t.stance for t in shared) / len(shared)
            mean_unshared = sum(t.stance for t in unshared) / len(unshared)
            claims.append(
                self._claim(
                    counter,
                    f"Reactions to posts that had already been shared carried a mean "
                    f"stated stance of {mean_shared:+.1f} (n={len(shared)}); "
                    f"reactions to unshared posts averaged {mean_unshared:+.1f} "
                    f"(n={len(unshared)}).",
                    shared[:3] + unshared[:3],
                    "medium" if min(len(shared), len(unshared)) >= 10 else "low",
                    f"n={len(shared)} reactions to shared posts and "
                    f"{len(unshared)} to unshared posts; means of the stated "
                    f"stances, not per-agent counts.",
                    caveats=[BOARD_INFLUENCE_CAVEAT],
                    kind="social",
                )
            )

        return claims

    def _contrast_claims(self, trace: Trace, counter) -> list[Claim]:
        """Where a signal sits within the panel, when one segment dominates it.

        The claim is only emitted when a segment holds at least half of the
        cue-matched turns, so the absence of the claim is information too:
        a signal spread evenly across segments is not reported as anyone's.
        """
        turns = list(trace.iter_turns())
        if len(turns) < 4:
            return []
        sources = (
            ("raise a price objection", PRICE_CUES),
            ("state an intent to try or buy", POSITIVE_INTENT_CUES),
        )
        claims = []
        for label, cues in sources:
            matched = [t for t in turns if self._cue_hits(t.content, cues)]
            if len(matched) < 4:
                continue
            by_segment: dict[str, list] = {}
            for turn in matched:
                by_segment.setdefault(turn.segment, []).append(turn)
            top_segment, concentrated = sorted(
                by_segment.items(), key=lambda kv: (-len(kv[1]), kv[0])
            )[0]
            share = len(concentrated) / len(matched)
            if len(concentrated) < 3 or share <= 0.5:
                # A signal at exactly half the turns is split, not driven: one
                # segment tie-broken alphabetically would claim a contrast that
                # is not there.
                continue
            claims.append(
                self._claim(
                    counter,
                    f"The '{top_segment}' segment drives the turns that {label}: "
                    f"{len(concentrated)} of the {len(matched)} such turns "
                    f"({share:.0%}) come from this segment.",
                    concentrated,
                    "medium",
                    f"n={len(concentrated)} of {len(matched)} cue-matched turns; "
                    f"the largest segment share across {len(by_segment)} segments.",
                    caveats=[CUES_CAVEAT],
                    kind="contrast",
                )
            )
        return claims[:2]

    def _volume_claims(self, trace: Trace, counter) -> list[Claim]:
        by_segment: dict[str, list] = {}
        for t in trace.iter_turns():
            by_segment.setdefault(t.segment, []).append(t)
        if not by_segment:
            return []

        ordered = sorted(by_segment.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        top_segment, top_turns = ordered[0]
        total = sum(len(v) for v in by_segment.values())
        share = len(top_turns) / total if total else 0.0

        claims = [
            self._claim(
                counter,
                f"The '{top_segment}' segment produced the most turns "
                f"({len(top_turns)} of {total}, {share:.0%}).",
                top_turns,
                "high" if len(top_turns) >= 5 else "low",
                f"n={len(top_turns)} turns attributable to this segment.",
                kind="volume",
            )
        ]

        silent = [seg for seg, turns in by_segment.items() if len(turns) <= 1]
        if silent:
            representative = [by_segment[s][0] for s in sorted(silent) if by_segment[s]]
            claims.append(
                self._claim(
                    counter,
                    f"{len(silent)} segment(s) contributed at most one turn: "
                    f"{', '.join(sorted(silent))}.",
                    representative,
                    "medium",
                    f"n={len(silent)} segments below the one-turn threshold.",
                    kind="volume",
                )
            )
        return claims

    def _action_claims(self, trace: Trace, counter) -> list[Claim]:
        by_action: dict[str, list] = {}
        for t in trace.iter_turns():
            by_action.setdefault(t.action, []).append(t)
        if not by_action:
            return []

        total = sum(len(v) for v in by_action.values())
        ordered = sorted(by_action.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        top_action, top_turns = ordered[0]

        claims = [
            self._claim(
                counter,
                f"'{top_action}' was the most frequent action "
                f"({len(top_turns)} of {total} turns, {len(top_turns) / total:.0%}).",
                top_turns,
                "high" if total >= 10 else "low",
                f"n={total} turns classified; {len(top_turns)} carried this action.",
                kind="action",
            )
        ]

        raw = by_action.get("raw", [])
        if raw:
            claims.append(
                self._claim(
                    counter,
                    f"{len(raw)} turn(s) produced output the engine could not "
                    f"parse into a known action.",
                    raw,
                    "high",
                    f"n={len(raw)} unparsed turns; a known engine-adapter gap.",
                    caveats=[
                        "Unparsed output usually indicates the model did not follow "
                        "the requested format. Treat the affected turns as unreliable."
                    ],
                    kind="action",
                )
            )
        return claims

    def _stance_claims(self, trace: Trace, counter) -> list[Claim]:
        by_segment: dict[str, list] = {}
        for t in trace.iter_turns():
            by_segment.setdefault(t.segment, []).append(t)
        if not by_segment:
            return []

        scored = []
        for seg, turns in by_segment.items():
            polarities = [polarity(t.content) for t in turns]
            scored.append((seg, sum(polarities) / len(polarities), turns, polarities))
        scored.sort(key=lambda x: (x[1], x[0]))

        most_negative = scored[0]
        most_positive = scored[-1]

        def pick(turns, polarities, want_negative: bool) -> list:
            pairs = list(zip(turns, polarities))
            pairs.sort(key=lambda tp: tp[1], reverse=not want_negative)
            return [t for t, p in pairs if (p < 0 if want_negative else p > 0)] or turns

        claims = [
            self._claim(
                counter,
                f"The most negative lean came from '{most_negative[0]}' "
                f"(mean polarity {most_negative[1]:+.2f}).",
                pick(most_negative[2], most_negative[3], True),
                "medium" if len(most_negative[2]) >= 5 else "low",
                f"mean over n={len(most_negative[2])} turns using a fixed lexicon.",
                caveats=[
                    "Lexicon polarity counts words, it does not understand meaning. "
                    "Negation and sarcasm are not modelled."
                ],
                kind="stance",
            ),
            self._claim(
                counter,
                f"The most positive lean came from '{most_positive[0]}' "
                f"(mean polarity {most_positive[1]:+.2f}).",
                pick(most_positive[2], most_positive[3], False),
                "medium" if len(most_positive[2]) >= 5 else "low",
                f"mean over n={len(most_positive[2])} turns using a fixed lexicon.",
                caveats=["Same lexicon limitation as above."],
                kind="stance",
            ),
        ]
        return claims

    def _phrase_claims(self, trace: Trace, counter) -> list[Claim]:
        """Wording that recurs across turns, without the brief's own vocabulary.

        This replaces counting raw tokens, which ranked the words the seed
        material itself repeats (the example that prompted the change: the
        term "heritage" recurring across 225 of 250 turns) and called them
        themes. A phrase here has cleared the background-vocabulary cut in
        :func:`synthsim.tokenize.recurring_phrases`, so it is something the
        panel brought, not something the brief pushed.
        """
        turns = list(trace.iter_turns())
        if not turns:
            return []
        found = recurring_phrases(
            [(t.agent_id, t.content or "") for t in turns],
            min_turns=3,
            min_agents=2,
            max_share=BACKGROUND_SHARE,
            limit=MAX_PHRASE_CLAIMS,
        )
        claims = []
        for phrase, indexes in found:
            matched = [turns[i] for i in indexes]
            agents = len({t.agent_id for t in matched})
            share = len(matched) / len(turns)
            claims.append(
                self._claim(
                    counter,
                    f"The phrase \"{phrase}\" recurs across {len(matched)} turns "
                    f"({share:.0%}) from {agents} agents.",
                    matched,
                    "medium" if len(matched) >= 5 else "low",
                    f"n={len(matched)} turns carry the phrase, below the "
                    f"{BACKGROUND_SHARE:.0%} cut that marks vocabulary the brief "
                    f"itself pushed.",
                    caveats=[
                        "Recurrence is not importance. Phrases used by almost "
                        "every turn are excluded as background vocabulary; the "
                        "rest is surface wording, not a topic reading."
                    ],
                    kind="phrase",
                )
            )
        return claims

    def _structure_claims(self, trace: Trace, counter) -> list[Claim]:
        reactions = [t for t in trace.iter_turns() if t.references]
        starters = [t for t in trace.iter_turns() if not t.references]
        total = len(reactions) + len(starters)
        if total == 0:
            return []

        claims = []
        if reactions:
            claims.append(
                self._claim(
                    counter,
                    f"{len(reactions)} of {total} turns ({len(reactions) / total:.0%}) "
                    f"reacted to an earlier turn rather than starting a new thread.",
                    reactions,
                    "high",
                    f"n={total} turns; reaction identified by a non-empty "
                    f"references list.",
                    kind="structure",
                )
            )
        if starters:
            claims.append(
                self._claim(
                    counter,
                    f"{len(starters)} turn(s) opened a new thread.",
                    starters,
                    "high",
                    f"n={len(starters)} turns with no outgoing reference.",
                    kind="structure",
                )
            )
        return claims

    # ------------------------------------------------------------ traceability
    @staticmethod
    def verify_traceability(report: Report, trace: Trace) -> list[dict[str, Any]]:
        """Return every citation that does not resolve.

        One checker for the whole report, claims and overview alike:

        * a claim's evidence must resolve to a real trace turn;
        * an overview statement's evidence must resolve to a real claim id and,
          through it, to a real turn. A ``ref`` the cited claim does not itself
          carry is rejected as well: naming a claim and then pointing at an
          unrelated turn is not an anchor.

        The overview builder runs this over a candidate before showing it, which
        is what makes "an unanchored statement is dropped" the same code path as
        "a dangling citation is a build error".
        """
        missing: list[dict[str, Any]] = []
        by_id = {c.claim_id: c for c in report.claims}

        for claim in report.claims:
            for ev in claim.evidence:
                turn = trace.find_turn(ev.ref)
                problem: str | None = None
                if turn is None:
                    problem = "unknown_turn"
                elif ev.quote and ev.quote not in (turn.content or ""):
                    # A quote is the part a reader checks against the trace, so
                    # it has to be findable in the turn it is attached to, word
                    # for word. Nothing repairs it: the checker reports it, and
                    # a claim carrying one is a build failure.
                    problem = "quote_not_in_turn"
                if problem is not None:
                    missing.append(
                        {
                            "where": f"claim:{claim.claim_id}",
                            "claim_id": claim.claim_id,
                            "ref": ev.ref.model_dump(),
                            "problem": problem,
                        }
                    )

        for where, statement in overview_statements(report.overview):
            for ev in statement.evidence:
                anchor = by_id.get(getattr(ev, "claim_id", ""))
                if anchor is None:
                    missing.append(
                        {
                            "where": where,
                            "claim_id": getattr(ev, "claim_id", ""),
                            "ref": ev.ref.model_dump(),
                            "problem": "unknown_claim",
                        }
                    )
                    continue
                if trace.find_turn(ev.ref) is None:
                    problem = "unknown_turn"
                elif not any(other.ref == ev.ref for other in anchor.evidence):
                    problem = "turn_not_in_claim"
                else:
                    turn = trace.find_turn(ev.ref)
                    quote = getattr(ev, "quote", None)
                    if quote and quote not in ((turn.content or "") if turn else ""):
                        # Same rule as a claim's quote: a quote that cannot be
                        # found in the cited turn drops the statement rather
                        # than being shown unverifiable.
                        problem = "quote_not_in_turn"
                    else:
                        continue
                missing.append(
                    {
                        "where": where,
                        "claim_id": anchor.claim_id,
                        "ref": ev.ref.model_dump(),
                        "problem": problem,
                    }
                )
        return missing

    # --------------------------------------------------------------- markdown
    @staticmethod
    def _boards_markdown(boards: list[BoardSummary]) -> list[str]:
        """The per-board table, in the same numbers the claims use."""
        lines = [
            "| Board | Feed | Turns | Agents | Posts | Comments | Shares | Reactions | Max depth | Stance first → last |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for board in boards:
            stance = (
                f"{board.first_round_mean_stance:+.1f} → "
                f"{board.final_round_mean_stance:+.1f}"
                if board.first_round_mean_stance is not None
                and board.final_round_mean_stance is not None
                else "not stated"
            )
            lines.append(
                f"| {board.display_name} | {board.feed_mode} | {board.turns} | "
                f"{board.agents} | {board.posts} | {board.comments} | "
                f"{board.shares} | {board.likes + board.dislikes} | "
                f"{board.max_depth} | {stance} |"
            )
        lines.append("")
        lines.append(
            "Every row summarises the cited board findings below; the counts "
            "are recomputable from those turns."
        )
        lines.append("")
        return lines

    def to_markdown(self, report: Report) -> str:
        """Render a report as Markdown. Citations appear inline as ``[r2/t7/id]``."""
        lines: list[str] = []
        add = lines.append

        add(f"# Synthetic simulation report — run `{report.run_id}`")
        add("")
        add(
            "> **SYNTHETIC, NOT VALIDATED.** This report describes generated agent "
            "behaviour. It is not a measurement of real people and has not been "
            "shown to predict anything."
        )
        add("")
        add("| Field | Value |")
        add("|---|---|")
        add(f"| Run id | `{report.run_id}` |")
        add(f"| Generated | {report.generated_at.isoformat()} |")
        add(f"| Engine | `{report.engine.name}` @ `{report.engine.commit or 'unpinned'}` |")
        add(f"| Seed | {report.seed} |")
        add(f"| Personas | {report.persona_count} |")
        add(f"| Rounds | {report.round_count} |")
        add(f"| LLM calls | {report.token_totals.calls} |")
        add(f"| Prompt tokens | {report.token_totals.prompt_tokens:,} |")
        add(f"| Completion tokens | {report.token_totals.completion_tokens:,} |")
        add(f"| Total tokens | {report.token_totals.total_tokens:,} |")
        add(
            f"| Cost (USD) | "
            f"{'not computed — price table unset' if report.cost_usd is None else f'{report.cost_usd:.6f}'} |"
        )
        add(f"| Synthetic, not validated | **{report.synthetic_not_validated}** |")
        add("")

        if report.decision is not None:
            lines.extend(self._decision_markdown(report.decision))

        if report.overview is not None:
            lines.extend(self._overview_markdown(report.overview))

        add("## Claims")
        add("")
        groups: list[tuple[str, list[Claim]]] = []
        for title, kinds in CLAIM_SECTIONS:
            members = [c for c in report.claims if c.kind in kinds]
            if members:
                groups.append((title, members))
        other = [c for c in report.claims if c.kind not in _SECTIONED_KINDS]
        if other:
            groups.append(("Other findings", other))

        for title, members in groups:
            add(f"### {title}")
            add("")
            if title == "How the boards went" and report.boards:
                lines.extend(self._boards_markdown(report.boards))
            for claim in members:
                add(f"#### {claim.claim_id} — {claim.text}")
                add("")
                add(f"- **Confidence:** {claim.confidence} ({claim.confidence_basis})")
                cites = ", ".join(
                    f"`[r{ev.ref.round}/t{ev.ref.turn}/{ev.ref.agent_id[:8]}]`"
                    for ev in claim.evidence
                )
                add(f"- **Evidence:** {cites}")
                for ev in claim.evidence[:2]:
                    if ev.quote:
                        # One line: a multi-line quote would break out of the
                        # blockquote marker. Same words, no decoration.
                        add(f'  - > {ev.quote.strip().replace(chr(10), " ")[:180]}')
                for caveat in claim.caveats:
                    add(f"- **Caveat:** {caveat}")
                add("")

        add("## Caveats")
        add("")
        for caveat in report.caveats:
            add(f"- {caveat}")
        add("")
        return "\n".join(lines)

    # --------------------------------------------------------------- decision
    @staticmethod
    def _decision_markdown(decision: Decision) -> list[str]:
        lines = [
            "## Panel decision",
            "",
            f"**{decision.headline}**",
            "",
            f"- **Verdict:** {decision.verdict.replace('_', ' ')}",
            f"- **Action:** {decision.action}",
            f"- **Confidence:** {decision.confidence} ({decision.confidence_score:.2f})",
            f"- **Agreement:** {decision.agreement}",
            f"- **Final positions:** {decision.positive} positive, "
            f"{decision.negative} negative, {decision.neutral} neutral, "
            f"{decision.unstated} unstated (n={decision.n_stated} of "
            f"{decision.n_agents})",
            f"- **Mean final stance:** {decision.mean_stance:+.2f}" if decision.mean_stance is not None else "- **Mean final stance:** not stated",
            f"- **Trend:** {decision.trend}",
            "",
        ]
        if decision.drivers:
            lines.extend(["### Why", ""])
            for driver in decision.drivers:
                lines.append(f"- **{driver.label}:** {driver.text}")
            lines.append("")
        if decision.boards:
            lines.extend(
                [
                    "### Boards",
                    "",
                    "| Board | Positive | Negative | Neutral | Unstated | Top post |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for board in decision.boards:
                quote = (board.top_post_quote or "").replace("|", "\\|")[:120]
                lines.append(
                    f"| {board.display_name} | {board.positive} | {board.negative} | "
                    f"{board.neutral} | {board.unstated} | {quote} |"
                )
            lines.append("")
        if decision.caveats:
            lines.extend(["> " + caveat for caveat in decision.caveats])
            lines.append("")
        return lines

    # --------------------------------------------------------------- overview
    @staticmethod
    def _overview_markdown(overview: Overview) -> list[str]:
        """The generated overview, above the findings.

        Every statement carries its citations inline in the same
        ``[r2/t7/agent]`` form the claims use, so the Markdown is checkable in
        the same way the JSON is.
        """
        lines: list[str] = []
        add = lines.append

        def cites(evidence: list[Evidence]) -> str:
            return ", ".join(
                f"`[{ev.claim_id} r{ev.ref.round}/t{ev.ref.turn}/{ev.ref.agent_id[:8]}]`"
                for ev in evidence
            )

        add("## Generated overview")
        add("")
        if overview.method == "deterministic_fallback":
            add(
                "> **Counted, not generated.** No model was reachable when this "
                "report was built, so this overview was derived by counting the "
                "report's own claims. It does not reason about them."
            )
        else:
            add(
                f"> **Generated** by `{overview.model_id or 'an unrecorded model'}` "
                "from the claims below. It is generated synthesis about generated "
                "agents, not a measurement and not a prediction."
            )
        add("")

        if overview.consensus is not None:
            c = overview.consensus
            add(f"### Consensus ({c.agreement})")
            add("")
            add(c.text)
            if c.evidence:
                add("")
                add(f"Evidence: {cites(c.evidence)}")
            add("")

        if overview.feeling is not None:
            f = overview.feeling
            add(f"### What people feel ({f.tone})")
            add("")
            add(f.text)
            if f.evidence:
                add("")
                add(f"Evidence: {cites(f.evidence)}")
            add("")

        if overview.themes:
            add("### Themes")
            add("")
            for theme in overview.themes:
                support = f" ({theme.support} supporting turns)" if theme.support else ""
                add(f"- {theme.text}{support}")
                if theme.evidence:
                    add(f"  - Evidence: {cites(theme.evidence)}")
            add("")

        if overview.recommendations:
            add("### Top recommendations")
            add("")
            for rec in overview.recommendations:
                add(f"{rec.rank}. {rec.text}")
                add(f"   - Why: {rec.rationale}")
                add(f"   - Confidence: {rec.confidence}")
                if rec.evidence:
                    add(f"   - Evidence: {cites(rec.evidence)}")
            add("")

        if overview.next_steps:
            add("### Next steps")
            add("")
            for step in overview.next_steps:
                add(f"- {step.text}")
                if step.evidence:
                    add(f"  - Evidence: {cites(step.evidence)}")
            add("")

        if overview.dropped:
            add(
                f"> {overview.dropped} generated statement(s) were discarded: their "
                "citations did not resolve to a claim and turn in this trace, or "
                "they said nothing about the product itself."
            )
            add("")

        for caveat in overview.caveats:
            add(f"- {caveat}")
        add("")
        return lines

    # ------------------------------------------------------------- validation
    @staticmethod
    def json_schema() -> dict[str, Any]:
        """The JSON Schema this builder's output must satisfy."""
        return Report.model_json_schema()

    def validate(self, report: Report | dict[str, Any]) -> list[str]:
        """Validate against the report JSON Schema. Returns a list of errors."""
        import jsonschema

        payload = report if isinstance(report, dict) else json.loads(report.model_dump_json())
        validator = jsonschema.Draft202012Validator(self.json_schema())
        return [
            f"{'/'.join(str(p) for p in err.absolute_path)}: {err.message}"
            for err in sorted(validator.iter_errors(payload), key=lambda e: e.path)
        ]
