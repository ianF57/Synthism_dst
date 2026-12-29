"""ReferenceEngineAdapter — a deterministic, dependency-free simulation engine.

Why this exists
---------------
Phase 0 adopted OASIS, but OASIS pins Python ``>=3.10,<3.12``, is hard-wired to
social-media substrates, and pulls a heavy dependency tree (docs/engine_selection.md
risks R1/R2/R4). This adapter implements the *same* ``EngineAdapter`` contract in
~200 lines with no third-party imports, so the backend can be exercised
end-to-end unattended regardless of whether the heavy engine is installed.

**It is not a substitute for OASIS and is never presented as one.** Every trace
records ``engine.name = "reference"`` and the commit hash, so provenance is
unambiguous. See docs/poc_results.md.

Determinism
-----------
Every *structural* decision — who speaks, in what order, who they reply to, and
the sampling seed handed to the LLM — is derived by HMAC from the run seed. The
only non-deterministic input is the model's own sampling; by passing a
per-turn seed through to the provider we make even that reproducible on a fixed
model build.

Message boards
--------------
With ``RunParameters.platforms`` set, every turn is posted to one board, the
feed a turn reads is its own board's, and the prompt carries that board's
norms (see ``boards.py``). The board assignment is deterministic like every
other structural decision: a per-agent home board, plus a small per-turn spill
rate so cross-board reading happens without turning every turn into a coin
flip. With the list empty none of this code runs: the prompt, the feed and the
trace are what they were before boards existed.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from typing import Any

from ..interfaces import LLMCallContext, LLMProvider, RunContext
from ..schemas import (
    AgentTurn,
    EngineInfo,
    Persona,
    Round,
    RunParameters,
    RunSpec,
    SourceSpan,
    Trace,
    TurnRef,
)
from ..tokenize import content_tokens, jaccard
from .boards import PLATFORMS, PlatformProfile, resolve as resolve_platforms

log = logging.getLogger(__name__)

#: The canonical action set. ``reply`` is a comment; ``repost`` shares without
#: a comment; ``quote`` shares with one. The vocabulary is shared across
#: boards, and each profile narrows it in the prompt (see ``boards.py``).
ACTION_VOCAB = ["post", "reply", "repost", "quote", "like", "dislike", "ignore"]

#: Words a model may use for an action the engine already has. Normalising
#: here means a model that writes ``COMMENT:`` or ``RETWEET:`` still produces
#: a usable turn, without inventing a second action with the same meaning.
ACTION_ALIASES = {
    "comment": "reply",
    "share": "repost",
    "retweet": "repost",
    "repost": "repost",
}

#: How many prior turns are shown to the model as "the feed".
FEED_WINDOW = 12

#: For engagement-ranked boards, how many candidate turns are considered
#: before the top ``feed_window`` are shown. Larger than the window so an
#: older post that earned attention can surface; bounded so the per-turn cost
#: stays proportional to the window rather than the whole feed.
RANKED_FEED_CANDIDATES = FEED_WINDOW * 4

#: How many of an agent's own earlier turns the board prompt recalls. A memory
#: stream is unbounded in the Generative Agents design; here it is bounded
#: because the prompt is paid for on every turn and the trace already holds the
#: full history. Five is enough to carry a position across a round or two
#: without turning the prompt into a transcript.
MEMORY_TURNS = 5

#: The share of turns that spill onto a board other than the agent's home board.
#: Membership is otherwise stable per agent, which is what makes a board feel
#: like a board; the spill is what makes cross-board reading real.
BOARD_SPILL_RATE = 0.10

#: Characters of each *extracted* source (a fetched page, a PDF, a video's
#: caption track, an upload) that reach the prompt. Larger than the 400 used for
#: a supplied brief because the point of gathering a source is to give the panel
#: something to react to, and because a single page's text is not a budget
#: problem at this scale; every source is capped by ``EXTRACT_MAX_CHARS`` long
#: before it gets here.
SEED_TEXT_CHARS = 600

_ACTION_RE = re.compile(r"^\s*ACTION\s*:\s*([A-Za-z_]+)", re.IGNORECASE | re.MULTILINE)
_TEXT_RE = re.compile(r"^\s*(?:TEXT|CONTENT)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE | re.DOTALL)
_STANCE_RE = re.compile(r"^\s*STANCE\s*:\s*([+-]?\d+)", re.IGNORECASE | re.MULTILINE)


class _Det:
    """Deterministic derivation helper. HMAC-SHA256 over (seed, *parts)."""

    def __init__(self, seed: int) -> None:
        self._key = str(int(seed)).encode()

    def h(self, *parts: Any) -> bytes:
        msg = "/".join(str(p) for p in parts).encode()
        return hmac.new(self._key, msg, hashlib.sha256).digest()

    def int(self, *parts: Any, mod: int) -> int:
        return int.from_bytes(self.h(*parts)[:8], "big") % mod

    def unit(self, *parts: Any) -> float:
        return int.from_bytes(self.h(*parts)[:4], "big") / 2**32

    def order(self, items: list[str], *parts: Any) -> list[str]:
        """Deterministic, seed-dependent permutation (total order, no RNG)."""
        return sorted(items, key=lambda x: self.h("ord", *parts, x))


class ReferenceEngineAdapter:
    """A minimal multi-agent social-timeline simulation."""

    name = "reference"

    def __init__(self, commit: str | None = None, feed_window: int = FEED_WINDOW) -> None:
        self.commit = commit
        self.feed_window = feed_window

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": self.name,
            "commit": self.commit,
            "dependencies": [],
            "note": "dependency-free reference engine",
        }

    # -------------------------------------------------------------------- run
    def run(self, spec: RunSpec, ctx: RunContext) -> Trace:
        det = _Det(ctx.seed)
        personas = list(ctx.personas)
        if not personas:
            raise ValueError("run requires at least one persona")

        trace = Trace(
            run_id=ctx.run_id,
            engine=EngineInfo(
                name=self.name,
                commit=self.commit,
                version="reference-1",
            ),
            seed=ctx.seed,
            persona_count=len(personas),
            warnings=[],
        )

        # The feed carries forward across rounds, so later rounds can react to
        # earlier ones — this is what makes the trace a social timeline rather
        # than 250 independent completions.
        feed: list[AgentTurn] = []
        global_turn = 0

        # Message boards, when the run asked for them. ``profiles`` is empty in
        # the single-timeline mode and nothing below changes any decision: the
        # prompt, the feed and the trace are then what they were before boards
        # existed.
        profiles = resolve_platforms(list(spec.parameters.platforms))
        profile_of = {p.key: p for p in profiles}
        platforms = [p.key for p in profiles]
        home_board: dict[str, str] = {}
        if platforms:
            for p in personas:
                home_board[p.persona_id] = platforms[
                    det.int("home-board", p.persona_id, mod=len(platforms))
                ]

        # What an agent can see beside a post when it decides to react, keyed
        # by ``TurnRef.key()``: the visible score (likes minus dislikes), the
        # number of comments, and the number of shares/reposts/quotes. All
        # three are derived from the trace rather than assigned, so the report
        # can recount every signal it shows.
        scores: dict[str, int] = {}
        comment_counts: dict[str, int] = {}
        share_counts: dict[str, int] = {}

        for round_index in range(spec.rounds):
            # Cancellation is checked at the top of each round *and* the top of
            # each turn, so a cancelled run stops within a turn rather than
            # finishing the simulation and having its result thrown away. The
            # partial trace is still returned and recorded: it is the honest
            # account of what was actually generated.
            if ctx.cancellation_requested():
                trace.warnings.append(
                    f"cancelled before round {round_index}; the trace is partial"
                )
                break

            order = det.order(
                [p.persona_id for p in personas], "round-order", round_index
            )
            by_id = {p.persona_id: p for p in personas}
            turns: list[AgentTurn] = []

            for turn_index, persona_id in enumerate(order):
                if turn_index and ctx.cancellation_requested():
                    trace.warnings.append(
                        f"cancelled during round {round_index} after {turn_index} turns; "
                        "the trace is partial"
                    )
                    break

                persona = by_id[persona_id]

                # This turn's board: the agent's home board, or a spill.
                platform = (
                    self._pick_board(
                        det,
                        home_board[persona.persona_id],
                        platforms,
                        round_index,
                        turn_index,
                        persona.persona_id,
                    )
                    if platforms
                    else None
                )

                # Deterministic reaction target: reply to a prior turn on this
                # board, or post fresh.
                profile = profile_of[platform] if platform is not None else None
                if platform is not None:
                    read_feed = self._window_for_board(
                        feed,
                        platform,
                        profile=profile,
                        scores=scores,
                        comment_counts=comment_counts,
                        share_counts=share_counts,
                    )
                    target_feed = self._window_for_board(
                        feed,
                        platform,
                        exclude_agent=persona.persona_id,
                        profile=profile,
                        scores=scores,
                        comment_counts=comment_counts,
                        share_counts=share_counts,
                    )
                else:
                    read_feed = None
                    target_feed = feed
                reply_to = self._pick_reply_target(det, target_feed, persona, round_index, turn_index)

                # The signals the agent could see beside the post it is
                # answering. Read before this turn's own action is applied.
                if platform is not None and reply_to is not None:
                    target_key = reply_to.ref.key()
                    social_proof = scores.get(target_key, 0)
                    social_proof_comments = comment_counts.get(target_key, 0)
                    social_proof_shares = (
                        share_counts.get(target_key, 0)
                        if profile is not None and profile.share_label
                        else None
                    )
                else:
                    social_proof = None
                    social_proof_comments = None
                    social_proof_shares = None

                # The board's mood: the stated stances among the posts this
                # agent could read. This is the peer signal the prompt states
                # in words, and it is recorded so the report can compare an
                # agent's movement with what it last saw.
                peer_stances = (
                    [t.stance for t in read_feed if t.stance is not None]
                    if platform is not None and read_feed is not None
                    else []
                )
                peer_stance_mean = (
                    sum(peer_stances) / len(peer_stances) if peer_stances else None
                )
                peer_stance_n = len(peer_stances) if platform is not None else None

                # Provenance for this turn. The manifest is filled by
                # ``_build_prompt`` as it assembles the prompt, so it describes
                # exactly what the model was shown rather than a second,
                # potentially divergent, reconstruction.
                manifest: dict[str, Any] = {}
                prompt = self._build_prompt(
                    persona,
                    ctx,
                    feed,
                    reply_to,
                    round_index,
                    turn_index,
                    board=profile,
                    board_feed=read_feed,
                    scores=scores,
                    comment_counts=comment_counts,
                    share_counts=share_counts,
                    peer_stance_mean=peer_stance_mean,
                    peer_stance_n=peer_stance_n,
                    manifest=manifest,
                )
                params = self._params_for_call(spec.parameters, det, round_index, turn_index, persona_id)

                call_ctx = LLMCallContext(
                    run_id=ctx.run_id,
                    round=round_index,
                    turn=turn_index,
                    agent_id=persona.persona_id,
                    purpose="agent_turn",
                )
                response = ctx.llm.complete(prompt, params, call_ctx)
                action, content = self._parse(response.text)
                action = self._canonical_action(action, profile)
                if action is None:
                    offered = ", ".join(profile.actions) if profile else "post, reply"
                    trace.warnings.append(
                        f"action not offered on {profile.display_name if profile else 'this board'} "
                        f"at r{round_index}/t{turn_index}/{persona.persona_id}; "
                        f"recorded as ignore (offered: {offered})"
                    )
                    action = "ignore"
                # An action that needs a target cannot be performed when the
                # turn was given none. This is a structural correction, not a
                # parse failure: the model answered a prompt that said it was
                # starting a new post.
                if reply_to is None and action in ("reply", "repost", "quote"):
                    action = "post"
                elif reply_to is None and action in ("like", "dislike"):
                    action = "ignore"

                if reply_to is None:
                    depth = 0
                elif action == "reply":
                    depth = reply_to.depth + 1
                else:
                    depth = reply_to.depth

                stance = None
                if platform is not None:
                    # ``_TEXT_RE`` is DOTALL, so a stated stance is captured as
                    # part of the text. It is structured output, not something
                    # the agent said on the board, so it is removed from the
                    # content that the feed and the report quote.
                    content = _STANCE_RE.sub("", content).strip()
                    stance = self._parse_stance(response.text)

                archetype_id = persona.derivation.get("archetype_id")
                archetype_version = persona.derivation.get("archetype_version")
                archetype_versions = (
                    {str(archetype_id): int(archetype_version)}
                    if archetype_id is not None and archetype_version is not None
                    else {}
                )
                turn = AgentTurn(
                    round=round_index,
                    turn=turn_index,
                    agent_id=persona.persona_id,
                    persona_id=persona.persona_id,
                    segment=persona.segment,
                    action=action,
                    content=content,
                    references=[reply_to.ref] if reply_to else [],
                    platform=platform,
                    social_proof=social_proof,
                    social_proof_comments=social_proof_comments,
                    social_proof_shares=social_proof_shares,
                    peer_stance_mean=peer_stance_mean,
                    peer_stance_n=peer_stance_n,
                    depth=depth,
                    stance=stance,
                    usage=response.usage,
                    # Context provenance. ``source_spans`` is hashed included
                    # text, not a second copy of the source.
                    source_ids=list(manifest.get("source_ids") or []),
                    source_spans=list(manifest.get("source_spans") or []),
                    archetype_versions=archetype_versions,
                    prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    context_tokens=max(1, len(prompt) // 4),
                    search_query=manifest.get("search_query"),
                    search_result_count=int(
                        manifest.get("search_result_count") or 0
                    ),
                )
                if platform is not None and turn.references:
                    for ref in turn.references:
                        key = ref.key()
                        if action == "like":
                            scores[key] = scores.get(key, 0) + 1
                        elif action == "dislike":
                            scores[key] = scores.get(key, 0) - 1
                        elif action == "reply":
                            comment_counts[key] = comment_counts.get(key, 0) + 1
                        elif action in ("repost", "quote"):
                            share_counts[key] = share_counts.get(key, 0) + 1
                if action == "raw":
                    trace.warnings.append(
                        f"unparsed agent output at r{round_index}/t{turn_index}/"
                        f"{persona.persona_id}"
                    )
                # Published the moment it exists, so a live viewer sees the turn
                # while the run is still going rather than after it finishes.
                # emit_turn swallows any failure: a viewer is not a participant.
                ctx.emit_turn(turn)
                turns.append(turn)

            trace.rounds.append(Round(index=round_index, turns=turns))
            feed.extend(turns)
            global_turn += len(turns)

            if ctx.cancellation_requested():
                trace.warnings.append(
                    f"cancelled after round {round_index}; the trace is partial"
                )
                break

        trace.finished_at = trace.finished_at or None
        return trace

    # ------------------------------------------------------------------ parts
    def _pick_reply_target(
        self,
        det: _Det,
        feed: list[AgentTurn],
        persona: Persona,
        round_index: int,
        turn_index: int,
    ) -> AgentTurn | None:
        """Deterministically choose a prior turn to react to, or ``None`` for a new post.

        The window is the last ``feed_window`` turns **not written by this
        persona**. That was previously built by materialising
        ``[t for t in feed if t.agent_id != persona]`` on every turn, which is
        O(all turns so far) per turn and therefore O(total turns squared) over
        a multi-round run. Measured at 800 personas x 30 rounds it was 99 s in
        the engine alone against 1.2 s at 100 x 30; the same 24,000 turns took
        1.6 s after this change. Walking the feed backwards and stopping after
        the first ``feed_window`` non-self turns is the same list, in the same
        order, and costs O(feed_window).
        """
        # ~60% of turns are reactions; the rest start new threads. Checked
        # first because it is independent of the feed and avoids the scan.
        if det.unit("react", round_index, turn_index, persona.persona_id) > 0.60:
            return None

        recent: list[AgentTurn] = []
        for prior in reversed(feed):
            if prior.agent_id == persona.persona_id:
                continue
            recent.append(prior)
            if len(recent) == self.feed_window:
                break
        if not recent:
            return None
        window = recent[::-1]
        idx = det.int("target", round_index, turn_index, persona.persona_id, mod=len(window))
        return window[idx]

    @staticmethod
    def _pick_board(
        det: _Det,
        home: str,
        platforms: list[str],
        round_index: int,
        turn_index: int,
        persona_id: str,
    ) -> str:
        """This turn's board: the agent's home board, or a spill onto another.

        Home membership is per agent and stable, so a board accumulates the
        same faces across rounds; the spill is per turn, so an agent sometimes
        posts and reads somewhere else without every turn being a coin flip
        over four boards.
        """
        others = [p for p in platforms if p != home]
        if others and det.unit("board-spill", round_index, turn_index, persona_id) < BOARD_SPILL_RATE:
            return others[det.int("board-spill-to", round_index, turn_index, persona_id, mod=len(others))]
        return home

    def _window_for_board(
        self,
        feed: list[AgentTurn],
        platform: str,
        exclude_agent: str | None = None,
        profile: PlatformProfile | None = None,
        scores: dict[str, int] | None = None,
        comment_counts: dict[str, int] | None = None,
        share_counts: dict[str, int] | None = None,
    ) -> list[AgentTurn]:
        """The turns on one board that this agent is shown.

        ``recency`` returns the last ``feed_window`` turns, oldest first.
        ``engagement`` considers the last ``RANKED_FEED_CANDIDATES`` turns and
        returns the ``feed_window`` with the highest visible engagement,
        highest first. The ranking is a plain, recorded rule — score, then
        comments, then shares, then recency — so a reader can recompute the
        order from the trace. It is not a model of a production recommender.

        Walking backwards and stopping after a bounded number of matches keeps
        this proportional to the window rather than to the whole feed. A board
        with almost no traffic is the one case that scans far: it has to, in
        order to find anything to read at all.
        """
        limit = (
            RANKED_FEED_CANDIDATES
            if profile is not None and profile.feed_mode == "engagement"
            else self.feed_window
        )
        recent: list[AgentTurn] = []
        for prior in reversed(feed):
            if prior.platform != platform:
                continue
            if exclude_agent is not None and prior.agent_id == exclude_agent:
                continue
            recent.append(prior)
            if len(recent) == limit:
                break

        if profile is None or profile.feed_mode != "engagement":
            return recent[::-1]

        known_scores = scores or {}
        known_comments = comment_counts or {}
        known_shares = share_counts or {}

        def rank(turn: AgentTurn) -> tuple[int, int, int, int, int]:
            key = turn.ref.key()
            return (
                known_scores.get(key, 0),
                known_comments.get(key, 0),
                known_shares.get(key, 0),
                turn.round,
                turn.turn,
            )

        return sorted(recent, key=rank, reverse=True)[: self.feed_window]

    @staticmethod
    def _canonical_action(
        action: str, profile: PlatformProfile | None
    ) -> str | None:
        """Normalise an action name and refuse one this board does not offer.

        ``None`` means "the board does not offer this". The caller records the
        turn as ``ignore`` and appends a warning, so a board never quietly
        performs an action it did not present. ``raw`` is left alone: it is a
        parse failure, not an action.
        """
        action = ACTION_ALIASES.get(action, action)
        if action not in ACTION_VOCAB:
            return action
        if profile is not None and action not in profile.actions:
            return None
        return action

    def _params_for_call(
        self,
        base: RunParameters,
        det: _Det,
        round_index: int,
        turn_index: int,
        persona_id: str,
    ) -> RunParameters:
        """Per-call parameters with a deterministic sampling seed.

        Passing an explicit seed to Ollama/OpenAI makes sampling reproducible on
        a fixed model build — that is what allows the same-seed similarity test
        in Phase 2 to be meaningful rather than noise.
        """
        seed = det.int("llm-seed", round_index, turn_index, persona_id, mod=2**31 - 1)
        extra = dict(base.extra)
        extra["seed"] = seed
        extra["ollama_options"] = {**(extra.get("ollama_options") or {}), "seed": seed}
        return base.model_copy(update={"extra": extra})

    def _seed_block(
        self, ctx: RunContext
    ) -> tuple[str, list[str], list[SourceSpan]]:
        """Build the MATERIAL block and the provenance that describes it.

        The prompt text is identical to the version that lived inline in
        ``_build_prompt``. It was extracted so the provenance and the prompt
        are produced by one pass: a second reconstruction of "what the model
        saw" would be a place for the two to drift.

        A source that contributes text gets a ``SourceSpan``. An unfetched URL
        contributes only the link, so it is named in ``source_ids`` but has no
        text span to support a claim.
        """
        seed_bits: list[str] = []
        source_ids: list[str] = []
        spans: list[SourceSpan] = []

        def span(item, text: str) -> None:
            source_ids.append(item.id)
            if not text:
                return
            spans.append(
                SourceSpan(
                    source_id=item.id,
                    kind=item.kind,
                    start=0,
                    end=len(text),
                    text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    chars=len(text),
                    url=item.url,
                )
            )

        for item in ctx.seed_items:
            if item.kind == "text":
                included = (item.text or "")[:400]
                seed_bits.append(f"- {item.label or 'brief'}: {included}")
                span(item, included)
            elif item.kind == "product_sheet":
                fields = ", ".join(
                    f"{k}: {v}" for k, v in sorted(item.structured.items())
                )
                included = fields[:400]
                seed_bits.append(f"- product sheet ({item.label}): {included}")
                span(item, included)
            elif item.kind in (
                "web_page",
                "pdf",
                "youtube",
                "document",
                "search_result",
            ):
                # Extracted material. The text is what was actually retrieved, so
                # the panel reads the source rather than a placeholder for it.
                # The origin is kept in the prompt so a turn is grounded in where
                # the material came from, not only in what it says.
                included = (item.text or "")[:SEED_TEXT_CHARS]
                origin = f" from {item.url}" if item.url else ""
                seed_bits.append(
                    f"- {item.kind.replace('_', ' ')} ({item.label or item.kind}{origin}): "
                    f"{included}"
                )
                span(item, included)
            elif item.kind == "url":
                # An unfetched reference. The model sees the link only, and the
                # prompt says so, because a model told it has "the page" will
                # describe one it has never read.
                seed_bits.append(
                    f"- reference link (not retrieved; do not assume its contents): {item.url}"
                )
                source_ids.append(item.id)

        seed_block = "\n".join(seed_bits) if seed_bits else "- (no seed material)"
        return seed_block, source_ids, spans

    def _build_prompt(
        self,
        persona: Persona,
        ctx: RunContext,
        feed: list[AgentTurn],
        reply_to: AgentTurn | None,
        round_index: int,
        turn_index: int,
        board: PlatformProfile | None = None,
        board_feed: list[AgentTurn] | None = None,
        scores: dict[str, int] | None = None,
        comment_counts: dict[str, int] | None = None,
        share_counts: dict[str, int] | None = None,
        peer_stance_mean: float | None = None,
        peer_stance_n: int | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> str:
        """The prompt for one turn.

        When ``manifest`` is supplied it is filled with the context provenance
        for this exact prompt: the source ids, the included spans and their
        hashes, the search query and result count. It is an out-parameter
        rather than a return value because every existing caller and test
        expects a string, and the prompt itself must remain byte-for-byte
        unchanged.

        ``board is None`` builds the single-timeline prompt, byte for byte the
        prompt this engine sent before boards existed. That equality is asserted
        in ``tests/test_engine_boards.py`` so the board feature cannot quietly
        change the legacy engine's behaviour.
        """
        traits = ", ".join(f"{k}={v}" for k, v in sorted(persona.attributes.items()))

        seed_block, source_ids, source_spans = self._seed_block(ctx)
        if manifest is not None:
            manifest["source_ids"] = source_ids
            manifest["source_spans"] = source_spans

        search_block = ""
        if ctx.search_mode != "off":
            search_query = self._search_query(persona, ctx)
            results = ctx.search.search(search_query, limit=3)
            if manifest is not None:
                manifest["search_query"] = search_query
                manifest["search_result_count"] = len(results)
                # A live search result is not a persisted seed item, so it is
                # named by position. Its snippet is the part that reached the
                # prompt; the URL is kept so it can be checked.
                manifest["search_spans"] = [
                    SourceSpan(
                        source_id=f"search:{index}",
                        kind="search_result",
                        start=0,
                        end=len(r.snippet[:160]),
                        text_sha256=hashlib.sha256(
                            (r.snippet or "")[:160].encode("utf-8")
                        ).hexdigest(),
                        chars=len(r.snippet[:160]),
                        url=r.url,
                    )
                    for index, r in enumerate(results)
                ]
                manifest["source_spans"] = [
                    *manifest["source_spans"],
                    *manifest["search_spans"],
                ]
                manifest["source_ids"] = [
                    *manifest["source_ids"],
                    *[f"search:{index}" for index in range(len(results))],
                ]
            if results:
                search_block = "\n" + "\n".join(
                    f"- {r.title}: {r.snippet[:160]}" for r in results
                )

        window = board_feed if board is not None else feed[-self.feed_window :]
        known_scores = scores or {}
        known_comments = comment_counts or {}
        known_shares = share_counts or {}

        def feed_line(turn: AgentTurn) -> str:
            if board is None:
                return f'  [{turn.round}.{turn.turn}] {turn.segment}: "{turn.content[:180]}"'
            key = turn.ref.key()
            score = known_scores.get(key, 0)
            metrics = f"{score:+d}"
            metrics += f", {known_comments.get(key, 0)} {board.comment_label}"
            if board.share_label:
                metrics += f", {known_shares.get(key, 0)} {board.share_label}"
            indent = "  " * min(turn.depth, 3)
            return (
                f'  {indent}[{turn.round}.{turn.turn}] {turn.segment} '
                f'({metrics}): "{turn.content[:180]}"'
            )

        feed_lines = [feed_line(t) for t in window]
        feed_block = "\n".join(feed_lines) if feed_lines else "  (the feed is empty)"
        feed_heading = (
            "RANKED FEED (most engaging first)"
            if board is not None and board.feed_mode == "engagement"
            else "RECENT FEED (most recent last)"
        )

        if reply_to is not None:
            if board is not None:
                score = known_scores.get(reply_to.ref.key(), 0)
                focus = (
                    f"You are reacting to {reply_to.segment} "
                    f"(turn {reply_to.round}.{reply_to.turn}) on {board.display_name}; "
                    f"its visible score is {score:+d}: "
                    f'"{reply_to.content[:220]}"'
                )
            else:
                focus = (
                    f'You are reacting to {reply_to.segment} (turn {reply_to.round}.{reply_to.turn}): '
                    f'"{reply_to.content[:220]}"'
                )
        else:
            focus = (
                f"You are starting a new post on {board.display_name}."
                if board is not None
                else "You are starting a new post."
            )

        board_head = ""
        mood_block = ""
        memory_block = ""
        format_lead = "this two-line format"
        format_lines = (
            "ACTION: one of post, reply, like, dislike, ignore\n"
            "TEXT: one or two sentences in character"
        )
        if board is not None:
            norms = "\n".join(f"  - {norm}" for norm in board.norms)
            shown = board.engagement
            if board.share_label:
                shown += f", {board.comment_label} and {board.share_label}"
            else:
                shown += f" and {board.comment_label}"
            board_head = (
                f"\nBOARD\n  You are posting to {board.display_name}."
                f" What this board rewards:\n{norms}\n"
                f"  This board shows: {shown}.\n"
            )
            if peer_stance_n:
                mood_block = (
                    f"\nBOARD MOOD\n  {peer_stance_n} of the posts you can read state a "
                    f"position; their mean stance is {peer_stance_mean:+.1f} on the same "
                    "-2..+2 scale. A positive mean means the board you are reading "
                    "currently leans towards the product; a negative mean leans against it.\n"
                )
            else:
                mood_block = (
                    "\nBOARD MOOD\n  None of the posts you can read states a position yet, "
                    "so there is no board mood to agree or disagree with.\n"
                )
            format_lead = "this format"
            format_lines = (
                f"ACTION: one of {', '.join(board.actions)}\n"
                "TEXT: one or two sentences in character\n"
                "STANCE: an integer from -2 (strongly against the product) "
                "to +2 (strongly for it), your own view"
            )
            if board.share_label:
                format_lines += (
                    "\nA reply is a comment on the post you were shown; a repost "
                    "shares it unchanged; a quote-post adds your own line."
                )
            memory_block = self._agent_memory_block(
                feed,
                persona,
                board,
                known_scores,
                known_comments,
                known_shares,
            )

        return f"""You are participating in a product-research panel. You are a synthetic
participant, not a real person. Stay in character.

YOUR PROFILE
  segment: {persona.segment}
  {traits}
{board_head}{mood_block}{memory_block}
MATERIAL UNDER DISCUSSION
{seed_block}{search_block}

{feed_heading}
{feed_block}

YOUR TASK
{focus}

Respond in EXACTLY {format_lead} and nothing else:
{format_lines}

Round {round_index}, turn {turn_index}."""

    @staticmethod
    def _agent_memory_block(
        feed: list[AgentTurn],
        persona: Persona,
        board: PlatformProfile,
        scores: dict[str, int],
        comment_counts: dict[str, int],
        share_counts: dict[str, int],
    ) -> str:
        """What this agent remembers saying, bounded to the last few turns.

        This is the one feature the framework research said was missing: the
        panel had no individual memory. Without it an agent could reverse a
        position it took two turns earlier without ever seeing that it had, and
        a reply could not build on its own earlier argument.

        The block is deterministic and trace-grounded. It contains only the
        agent's own turns (never another agent's private state), and the
        reaction counts are the same recorded numbers the feed shows. It is
        built only for board runs, so the single-timeline prompt stays byte for
        byte what it was.
        """
        own = [
            turn for turn in feed if turn.agent_id == persona.persona_id
        ][-MEMORY_TURNS:]
        if not own:
            return (
                "\nYOUR HISTORY\n  You have not posted on a board yet. This is "
                "your first turn.\n"
            )

        lines: list[str] = []
        for turn in own:
            profile = PLATFORMS.get(turn.platform) if turn.platform else None
            place = (
                profile.display_name
                if profile is not None
                else (turn.platform or "the timeline")
            )
            stance = (
                f", stance {turn.stance:+d}" if turn.stance is not None else ""
            )
            text = (turn.content or "").strip()
            quote = f': "{text[:140]}"' if text else ""
            key = turn.ref.key()
            reactions = f"{scores.get(key, 0):+d}"
            if turn.platform == board.key:
                reactions += (
                    f", {comment_counts.get(key, 0)} {board.comment_label}"
                )
                if board.share_label:
                    reactions += (
                        f", {share_counts.get(key, 0)} {board.share_label}"
                    )
            lines.append(
                f"  - r{turn.round}/t{turn.turn} {turn.action} on {place}"
                f"{stance}{quote} (now {reactions})"
            )

        return (
            "\nYOUR HISTORY\n"
            "  Your own earlier turns, most recent last. The counts are the "
            "reactions your posts have received since.\n"
            + "\n".join(lines)
            + "\n"
        )

    @staticmethod
    def _search_query(persona: Persona, ctx: RunContext) -> str:
        base = ctx.seed_items[0].label if ctx.seed_items else "product"
        return f"{base} {persona.segment}"

    @staticmethod
    def _normalize_formatting(text: str) -> str:
        """Strip light markdown so a decorated answer still parses.

        Models routinely emit ``**ACTION:** post`` or wrap the block in
        backticks despite being asked for two plain lines. Removing emphasis
        markers first means a formatting flourish does not cost us the turn.
        """
        out = text or ""
        for token in ("**", "__", "`", "###", "##", "#"):
            out = out.replace(token, "")
        return out

    @classmethod
    def _parse(cls, text: str) -> tuple[str, str]:
        """Parse ``ACTION:``/``TEXT:``. Falls back to ``raw`` rather than guessing."""
        cleaned = cls._normalize_formatting(text).strip()
        if not cleaned:
            return "raw", ""

        action_match = _ACTION_RE.search(cleaned)
        action = action_match.group(1).strip().lower() if action_match else None
        if action is not None:
            action = ACTION_ALIASES.get(action, action)
        if action not in ACTION_VOCAB:
            action = None

        text_match = _TEXT_RE.search(cleaned)
        if text_match:
            content = text_match.group(1).strip()
        else:
            # Drop any ACTION line that did parse, keep the remainder.
            content = _ACTION_RE.sub("", cleaned).strip()

        if action is None:
            return "raw", content or cleaned
        return action, content

    @classmethod
    def _parse_stance(cls, text: str) -> int | None:
        """The stated stance, clamped to [-2, 2]; ``None`` when not stated.

        Out-of-range numbers are clamped rather than dropped: a model that
        writes ``STANCE: 3`` has clearly stated a strong positive, and calling
        that unstated would throw the signal away. ``None`` stays ``None``: an
        absent line is an unstated view, not a neutral one.
        """
        match = _STANCE_RE.search(cls._normalize_formatting(text))
        if not match:
            return None
        value = int(match.group(1))
        return max(-2, min(2, value))


def content_similarity(a: str, b: str) -> float:
    """Token-level Jaccard similarity in [0, 1]. Deterministic, no embeddings."""
    return jaccard(content_tokens(a), content_tokens(b))
