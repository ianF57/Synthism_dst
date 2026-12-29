"""OverviewBuilder: the generated summary at the top of a report.

Why this file is careful
------------------------
The overview is the part of a report people read first, and it is written by a
model that has been asked to summarise a "consensus" and propose "next steps".
Left alone, that model will produce fluent, confident, uncited prose and invent
a consensus the trace does not contain, because the ask itself implies one. That
would quietly undo the one thing this product actually promises: every claim in
a report cites the round and agent turn it came from.

So the overview is built under three rules:

1. **Every statement is anchored to claim ids**, not to the model's own reading.
   The prompt carries the report's claims with their ids and the turns each one
   cites, and the model must cite them back.
2. **The anchoring is checked, and failures are dropped and counted.** A
   statement whose citations do not resolve is discarded, not shown, and not
   repaired by stripping the citation off it. ``Overview.dropped`` says how many
   went that way, because a summary that quietly discarded a third of its own
   output is misleading.
3. **It explains a decision; it does not make one.** The verdict is computed
   deterministically from the agents' final stances in
   :mod:`synthsim.decision`. The overview is given that verdict and asked to
   explain it, including the dissent. It may say the panel is divided, but it
   may not answer "no clear consensus" when the decision rule has already
   produced an action.

The call goes through the same :class:`~synthsim.ledger.AccountingLLMProvider`
as every agent turn, with ``purpose="overview"``, so it appears in
``GET /runs/{id}/cost`` and in the run's totals. A call that is not accounted
for is a call that is invisible on the bill.

**The deterministic fallback** exists for the case where no LLM is reachable
(the whole test suite runs without a network, and the POC must run offline). It
counts segments and lexicon polarity over the report's own claims and is stamped
``method="deterministic_fallback"`` so nobody can mistake it for the generated
one.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Iterable

from . import config as config_module
from .decision import build_decision
from .interfaces import LLMCallContext, LLMProvider
from .ledger import TokenLedger
from .report import BACKGROUND_SHARE, ReportBuilder, overview_statements, polarity
from .schemas import (
    MAX_RECOMMENDATIONS,
    AgentTurn,
    Claim,
    Consensus,
    Feeling,
    NextStep,
    Overview,
    OverviewEvidence,
    Recommendation,
    Report,
    RunParameters,
    Theme,
    Trace,
    TurnRef,
)
from .tokenize import recurring_phrases

log = logging.getLogger(__name__)

#: The ledger coordinate for the synthesis call. ``overview`` is not a persona id
#: (personas are 16 hex characters), so this row can never be mistaken for an
#: agent turn, and the coordinates exist only to give the row a place in the
#: ledger's (round, turn, agent) grain.
OVERVIEW_AGENT_ID = "overview"

#: Sampling parameters for the synthesis call. Low temperature: this is a
#: summarisation of given material, not a creative task.
#:
#: The token budget is deliberately generous. A reasoning model asked for a
#: JSON overview spends tokens thinking and writing, and a reply cut off
#: mid-object is unparseable, which loses the whole synthesis to the fallback.
#: It was 1600 at first, and a real run measured against a real model hit that
#: ceiling mid-JSON. Truncation is still handled (the counted overview runs),
#: but it should not be the common case.
OVERVIEW_TEMPERATURE = 0.2
OVERVIEW_MAX_TOKENS = 3200

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

FALLBACK_CAVEAT = (
    "Counted, not generated: no language model was reachable when this report "
    "was built, so this overview was derived by counting the report's own "
    "claims (segment volume and lexicon polarity). It restates and counts; it "
    "does not reason about them."
)

CAVEATS = [
    "This overview is generated synthesis about generated agents. It is not a "
    "measurement of real people and has not been shown to predict anything.",
    "Recommendations are derived from the cited turns only. They have not been "
    "tested, and no real-world outcome data was used to produce them.",
]

#: A recommendation that talks about the report rather than the product is not
#: a finding a launch team can act on. The example that prompted this guard,
#: from a real run: "Report the split between reactive and new-thread turns
#: alongside the action counts." A model asked to summarise a report will
#: produce recommendations about the report unless it is stopped, so anything
#: matching this is dropped and counted in ``Overview.dropped``.
#:
#: Deliberately narrow: it matches the simulation's own mechanics (turns,
#: counts, citations, polarity) and never bare words like "turn" or "cite",
#: which appear in ordinary product sentences.
_META_RECOMMENDATION_RE = re.compile(
    r"\b(?:"
    r"this report|the report|report the|the trace|"
    r"action counts?|agent[- ]turns?|turn[- ]level|per[- ]turn|"
    r"reactive turns?|new[- ]thread turns?|new threads?|"
    r"claim ids?|the claims\b|"
    r"polarity|token counts?|token frequency|thread structure"
    r")\b",
    re.IGNORECASE,
)


class OverviewBuilder:
    """Builds the :class:`~synthsim.schemas.Overview` for a report.

    Sits behind :class:`synthsim.interfaces.OverviewBuilderProtocol`. Called by
    :meth:`synthsim.service.RunService.execute` once the report's claims exist,
    because the overview has nothing to anchor to before then.
    """

    def __init__(self, settings: config_module.Settings | None = None) -> None:
        self.settings = settings or config_module.get_settings()

    # ------------------------------------------------------------------ build
    def build(
        self,
        trace: Trace,
        report: Report,
        *,
        provider: LLMProvider | None = None,
        ledger: TokenLedger | None = None,
    ) -> Overview:
        """Summarise ``report``, anchoring every statement to a claim.

        With a provider and a ledger, the model writes it and the call is
        accounted. Without one, or when the model's output cannot be used, the
        counted fallback runs. This method does not raise for a synthesis
        failure: a run somebody has paid for must not fail because the summary
        did.
        """
        if provider is not None:
            try:
                generated = self._from_model(trace, report, provider, ledger)
            except Exception:  # noqa: BLE001 - a summary must not fail a run
                log.exception(
                    "overview synthesis failed for run %s; falling back to the "
                    "counted overview",
                    trace.run_id,
                )
                generated = None
            if generated is not None:
                return generated
        return self.deterministic(trace, report)

    # -------------------------------------------------------------- from model
    def _from_model(
        self,
        trace: Trace,
        report: Report,
        provider: LLMProvider,
        ledger: TokenLedger | None,
    ) -> Overview | None:
        """One accounted call, then validation. ``None`` means "unusable"."""
        prompt = self._prompt(report)
        ctx = LLMCallContext(
            run_id=trace.run_id,
            round=0,
            turn=0,
            agent_id=OVERVIEW_AGENT_ID,
            purpose="overview",
        )
        params = RunParameters(
            temperature=OVERVIEW_TEMPERATURE,
            top_p=0.9,
            max_tokens=OVERVIEW_MAX_TOKENS,
        )
        response = provider.complete(prompt, params, ctx)

        payload = extract_json_object(response.text)
        if payload is None:
            log.warning(
                "overview model output for run %s was not a JSON object (%d chars); "
                "using the counted overview instead",
                trace.run_id,
                len(response.text or ""),
            )
            return None

        model_id = None
        try:
            model_id = provider.describe().model
        except Exception:  # noqa: BLE001 - describe is best-effort metadata
            model_id = None

        return self._assemble(payload, trace, report, model_id=model_id)

    def _assemble(
        self,
        payload: dict[str, Any],
        trace: Trace,
        report: Report,
        *,
        model_id: str | None,
    ) -> Overview:
        """Turn the model's JSON into an Overview, dropping what will not anchor.

        Statements are built first and checked afterwards, deliberately: the
        check is :meth:`ReportBuilder.verify_traceability`, the same checker that
        guards a claim's citations, so there is exactly one definition of "this
        citation resolves" in the codebase.
        """
        draft = Overview(
            method="llm",
            model_id=model_id,
            caveats=[
                CAVEATS[0],
                "Every statement below names the claims it rests on. Open a "
                "citation to read the turn behind it before acting on it.",
            ],
        )

        raw_consensus = payload.get("consensus")
        if isinstance(raw_consensus, dict) and _clean(raw_consensus.get("text")):
            draft.consensus = Consensus(
                text=_clean(raw_consensus["text"]),
                agreement=_agreement(raw_consensus.get("agreement")),
                evidence=self._evidence(raw_consensus.get("evidence"), report, trace),
            )

        raw_feeling = payload.get("feeling")
        if isinstance(raw_feeling, dict) and _clean(raw_feeling.get("text")):
            draft.feeling = Feeling(
                text=_clean(raw_feeling["text"]),
                tone=_tone(raw_feeling.get("tone")),
                evidence=self._evidence(raw_feeling.get("evidence"), report, trace),
            )

        for raw_theme in _dicts(payload.get("themes")):
            if not _clean(raw_theme.get("text")):
                continue
            evidence = self._evidence(raw_theme.get("evidence"), report, trace)
            draft.themes.append(
                Theme(
                    text=_clean(raw_theme["text"]),
                    support=_support(raw_theme.get("support"), evidence),
                    evidence=evidence,
                )
            )

        meta_dropped = 0
        for raw_rec in _dicts(payload.get("recommendations")):
            # At most five, ranked. A model that ignores the cap is trimmed
            # rather than trusted: the contract says five, so five it is.
            if len(draft.recommendations) >= MAX_RECOMMENDATIONS:
                break
            text = _clean(raw_rec.get("text"))
            if not text:
                continue
            rationale = _clean(raw_rec.get("rationale")) or "Not stated by the model."
            if _META_RECOMMENDATION_RE.search(text) or _META_RECOMMENDATION_RE.search(
                rationale
            ):
                # About the report, not the product. Dropped and counted: a
                # launch team cannot act on "report the split between ...".
                meta_dropped += 1
                continue
            draft.recommendations.append(
                Recommendation(
                    rank=len(draft.recommendations) + 1,
                    text=text,
                    rationale=rationale,
                    confidence=_confidence(raw_rec.get("confidence")),
                    evidence=self._evidence(raw_rec.get("evidence"), report, trace),
                )
            )

        for raw_step in _dicts(payload.get("next_steps")):
            if not _clean(raw_step.get("text")):
                continue
            draft.next_steps.append(
                NextStep(
                    text=_clean(raw_step["text"]),
                    evidence=self._evidence(raw_step.get("evidence"), report, trace),
                )
            )

        raw_caveats = payload.get("caveats")
        if isinstance(raw_caveats, list):
            draft.caveats.extend(
                _clean(item) for item in raw_caveats if _clean(item)
            )

        if not any(
            (
                draft.consensus,
                draft.feeling,
                draft.themes,
                draft.recommendations,
                draft.next_steps,
            )
        ):
            # The model answered with JSON that carried no statements we could
            # read. That is a synthesis failure, not a finding: the counted
            # overview is a better answer than an empty one.
            log.warning(
                "overview model output for run %s carried no usable statements",
                trace.run_id,
            )
            return None

        kept, dropped = self._drop_unanchored(draft, report, trace)
        kept.dropped = dropped + meta_dropped
        if dropped or meta_dropped:
            log.warning(
                "overview for run %s: %d statement(s) dropped for failing the "
                "citation check, %d for talking about the report rather than "
                "the product",
                trace.run_id,
                dropped,
                meta_dropped,
            )
        if not any(
            (
                kept.consensus,
                kept.feeling,
                kept.themes,
                kept.recommendations,
                kept.next_steps,
            )
        ):
            # Everything the model wrote failed the checks. That is a synthesis
            # failure, not a finding: the counted overview is a better answer
            # than an empty one.
            log.warning(
                "overview model output for run %s carried no statement that "
                "survived the checks; using the counted overview instead",
                trace.run_id,
            )
            return None
        return kept

    # ------------------------------------------------------- anchoring checks
    @staticmethod
    def _evidence(
        raw: Any, report: Report, trace: Trace
    ) -> list[OverviewEvidence]:
        """Read the model's citations, keeping every id so the check can see it.

        Nothing is filtered here on the basis of "does this claim exist": an
        unknown claim id must reach the checker so the statement that carries it
        is *dropped and counted*, which is the whole point. What is filtered is
        malformed input that is not a citation at all.
        """
        by_id = {c.claim_id: c for c in report.claims}
        out: list[OverviewEvidence] = []
        for item in raw if isinstance(raw, list) else []:
            claim_id: str | None = None
            ref_payload: Any = None
            if isinstance(item, dict):
                claim_id = item.get("claim_id")
                ref_payload = item.get("ref")
            elif isinstance(item, str):
                # A bare claim id is accepted: the turn is then taken from the
                # claim itself, which is what "anchored to a claim" means.
                claim_id = item
            if not isinstance(claim_id, str) or not claim_id.strip():
                continue
            claim_id = claim_id.strip()

            ref = _turn_ref(ref_payload)
            if ref is None:
                claim = by_id.get(claim_id)
                ref = claim.evidence[0].ref if claim and claim.evidence else None
            if ref is None:
                # No turn and no claim to take one from: keep the id with a
                # placeholder-free skip. The statement will fail the check
                # because it has no resolvable citation.
                continue
            out.append(OverviewEvidence(claim_id=claim_id, ref=ref, quote=None))
        return out

    def _drop_unanchored(
        self, draft: Overview, report: Report, trace: Trace
    ) -> tuple[Overview, int]:
        """Remove statements whose citations do not resolve, and count them.

        A statement with no citation at all is unanchored by definition, so it
        goes the same way as one citing a claim that does not exist.
        """
        broken = {
            entry["where"]
            for entry in ReportBuilder.verify_traceability(
                _probe(report, draft), trace
            )
            if entry["where"].startswith("overview.")
        }
        broken |= {
            where for where, statement in overview_statements(draft) if not statement.evidence
        }
        if not broken:
            return draft, 0

        dropped = 0
        kept = Overview(
            method=draft.method,
            model_id=draft.model_id,
            caveats=list(draft.caveats),
        )
        for where, statement in overview_statements(draft):
            if where in broken:
                dropped += 1
                continue
            _reattach(kept, where, statement)

        # Ranks are positions in the ranked list, so dropping one must not leave
        # a gap (a reader seeing "1, 3, 4" would reasonably ask what happened to
        # 2, and the answer would be "nothing").
        for index, rec in enumerate(kept.recommendations):
            rec.rank = index + 1
        return kept, dropped

    # ------------------------------------------------------------- the prompt
    def _prompt(self, report: Report) -> str:
        """The synthesis prompt.

        Carries the claims with their ids and the turns each cites, because the
        model cannot anchor to what it was not given. The rules are stated as
        rules, including the one that matters most: say there is no consensus
        when there is none.
        """
        lines: list[str] = []
        for claim in report.claims:
            # Full agent ids, not the truncated ones the Markdown uses for
            # readability. The model has to cite these back exactly, and a
            # truncated id can never resolve, so truncating here would guarantee
            # that every statement the model writes is dropped.
            turns = ", ".join(
                f"r{ev.ref.round}/t{ev.ref.turn}/{ev.ref.agent_id}"
                for ev in claim.evidence
            )
            lines.append(
                f"- {claim.claim_id} [{claim.kind}, {claim.confidence}] {claim.text} "
                f"(cites: {turns})"
            )
            for ev in claim.evidence[:2]:
                if not ev.quote:
                    continue
                # The agent's own words, flattened to one line and cut to a
                # prefix, so what is shown can be trusted to be findable in the
                # stored turn. Read them: the subject findings are only useful
                # with the sentence behind them.
                first_line = ev.quote.strip().splitlines()[0][:160] if ev.quote.strip() else ""
                if first_line:
                    lines.append(
                        f'    what r{ev.ref.round}/t{ev.ref.turn} said: "{first_line}"'
                    )
        claims_block = "\n".join(lines) if lines else "- (this report has no claims)"

        decision_block = "- (no decision was computed)"
        if report.decision is not None:
            d = report.decision
            decision_block = (
                f"  Verdict: {d.verdict}\n"
                f"  Headline: {d.headline}\n"
                f"  Action: {d.action}\n"
                f"  Final positions: {d.positive} positive, {d.negative} negative, "
                f"{d.neutral} neutral, {d.unstated} unstated (n={d.n_stated} of "
                f"{d.n_agents})\n"
                f"  Agreement: {d.agreement}; trend: {d.trend}; "
                f"confidence: {d.confidence}\n"
            )

        return f"""You are writing the overview that appears at the top of a
research report, for a product team that has to decide what to keep, change, or
test next before launch. The report describes a synthetic panel of generated
agents. It is not a measurement of real people, it is not validated, and nothing
in it predicts anything. Do not describe it as accurate, predictive or
validated. Write plain sentences. Do not use em dashes or en dashes.

THE PANEL'S DECISION (already computed from the agents' final stances; explain
it, do not change it, and do not answer that there is no decision):

{decision_block}

The report's claims, each with an id, its family and the turns it cites:

{claims_block}

Write an overview of THESE CLAIMS. Rules you must follow:

1. Every statement you write MUST name the claims it rests on, in its
   "evidence" list. Use claim ids exactly as they appear above. A statement
   whose citations do not resolve is deleted before anyone sees it, so an
   unanchored statement is wasted.
2. Each evidence entry is {{"claim_id": "<id>", "ref": {{"round": <int>,
   "turn": <int>, "agent_id": "<string>"}}}}. The ref must be one of the turns
   that claim cites, copied from the list above.
3. Explain the decision above. Never write "no clear consensus" as the answer
   and never refuse to decide: the verdict and action are already fixed by the
   rule. If the panel is divided, set "agreement" to "mixed" or "none", name the
   split and the main dissent, and say that the verdict is the rule's decision.
   Do not manufacture agreement, and do not describe a plurality as consensus.
4. "agreement" is one of "strong", "mixed", "none". "tone" is one of
   "positive", "negative", "mixed".
5. Give at most 5 recommendations, ranked from 1. Every recommendation MUST be
   an action about the product under test: something to keep, change,
   communicate, or test next. Never write a recommendation about this report or
   the simulation itself, such as one that mentions turns, counts, citations,
   claim families or how the findings are presented. Those are deleted before
   anyone sees them. Fewer is better than padded: an invented recommendation is
   worse than a missing one.
6. Start from the subject findings. Claims whose family is "objection",
   "highlight", "intent" or "contrast" are what a launch team can act on;
   "volume", "action", "structure" and "phrase" claims describe how the panel
   behaved and are context, not the subject of a recommendation.
7. Never invent a claim id, a turn, a quote, a number or a fact that is not in
   the claims above. You may not introduce evidence from outside this list.
8. Keep it short. One or two sentences per statement. A reply that is cut off
   before its closing brace cannot be read at all, so brevity is part of the
   format, not a style preference.

Reply with ONE JSON object and nothing else, in exactly this shape:

{{
  "consensus": {{"text": "...", "agreement": "strong|mixed|none",
                 "evidence": [{{"claim_id": "C1", "ref": {{"round": 0, "turn": 3, "agent_id": "abc"}}}}]}},
  "feeling": {{"text": "...", "tone": "positive|negative|mixed", "evidence": [...]}},
  "themes": [{{"text": "...", "support": 4, "evidence": [...]}}],
  "recommendations": [{{"rank": 1, "text": "...", "rationale": "...",
                        "confidence": "low|medium|high", "evidence": [...]}}],
  "next_steps": [{{"text": "...", "evidence": [...]}}],
  "caveats": ["..."]
}}

Omit any section the claims do not support. Never write a statement with an
empty evidence list."""

    # -------------------------------------------------------- counted fallback
    def deterministic(self, trace: Trace, report: Report) -> Overview:
        """Derive the overview by counting, with no model involved.

        Segment volume gives the consensus and the lexicon gives the tone; both
        are recomputable by hand from the trace, which is the point of having a
        fallback rather than a smaller model. Every statement is anchored to a
        claim of the report it summarises, so it passes the same citation check
        the generated one does.

        Stamped ``method="deterministic_fallback"`` and ``model_id=None``: a
        reader must be able to tell a counted summary from a generated one, and
        no model was involved in this one.
        """
        overview = Overview(
            method="deterministic_fallback",
            model_id=None,
            caveats=[FALLBACK_CAVEAT, CAVEATS[0]],
        )
        turns = list(trace.iter_turns())
        claims = list(report.claims)
        if not turns or not claims:
            overview.caveats.append(
                "There was nothing to summarise: this report carries no claims."
            )
            return overview

        # The decision is the verdict; the consensus section explains what the
        # panel landed on and what it disputed. It must never turn a divided
        # panel into "no answer": the decision rule has already answered.
        decision = report.decision or build_decision(trace, report)
        agreement = (
            "strong"
            if decision.agreement == "strong"
            else "mixed"
            if decision.agreement in ("lean", "divided")
            else "none"
        )
        text = (
            f"{decision.headline} The final split was {decision.positive} positive, "
            f"{decision.negative} negative and {decision.neutral} neutral, from "
            f"{decision.n_stated} agents who stated a position."
        )
        if decision.agreement in ("lean", "divided"):
            text += (
                " The panel did not agree unanimously; the verdict is the fixed "
                "decision rule applied to that split, and the dissent is shown above."
            )

        # Anchor the explanation to the side that carried the decision.
        final: dict[str, AgentTurn] = {}
        for turn in turns:
            if turn.stance is not None:
                final[turn.agent_id] = turn
        if decision.verdict == "do_not_proceed":
            supporting = [t for t in final.values() if (t.stance or 0) < 0]
        elif decision.verdict in ("proceed", "proceed_with_changes"):
            supporting = [t for t in final.values() if (t.stance or 0) > 0]
        else:
            supporting = list(final.values())
        evidence = self._anchors(report, supporting or turns)
        if evidence:
            overview.consensus = Consensus(text=text, agreement=agreement, evidence=evidence)

        # --- feeling: lexicon polarity over the turns -----------------------
        scored = [polarity(turn.content) for turn in turns]
        positive = [turn for turn, p in zip(turns, scored) if p > 0]
        negative = [turn for turn, p in zip(turns, scored) if p < 0]
        if len(positive) > len(negative):
            tone_turns, tone = positive, "positive"
        elif len(negative) > len(positive):
            tone_turns, tone = negative, "negative"
        else:
            tone_turns, tone = turns, "mixed"
        feeling_text = (
            f"Counted sentiment is {tone}: {len(positive)} of {len(turns)} turns carry "
            f"positive terms and {len(negative)} carry negative ones, read with a fixed "
            "word list rather than an understanding of meaning."
        )
        feeling_evidence = self._anchors(report, tone_turns or turns)
        if feeling_evidence:
            overview.feeling = Feeling(
                text=feeling_text, tone=tone, evidence=feeling_evidence
            )

        # --- themes: recurring phrases, as the report's own claims -----------
        # The same reader as the report's "phrase" family, background-vocabulary
        # cut included, so the counted overview never falls back to repeating
        # the words the brief itself pushes.
        found = recurring_phrases(
            [(turn.agent_id, turn.content or "") for turn in turns],
            min_turns=3,
            min_agents=2,
            max_share=BACKGROUND_SHARE,
            limit=3,
        )
        for phrase, indexes in found:
            phrase_turns = [turns[i] for i in indexes]
            theme_evidence = self._anchors(report, phrase_turns)
            if not theme_evidence:
                continue
            overview.themes.append(
                Theme(
                    text=(
                        f"The phrase \"{phrase}\" recurs across "
                        f"{len(phrase_turns)} turns."
                    ),
                    support=len(phrase_turns),
                    evidence=theme_evidence,
                )
            )

        # --- recommendations: the claims, ranked ---------------------------
        # A counted overview cannot reason, so it does not pretend to: it ranks
        # the report's own claims and reports the top few as the things to look
        # at first. Subject findings (an objection, what landed, stated intent)
        # rank above the mechanical families: they are the ones a product team
        # can act on, and this program has no model to weigh them by meaning.
        rank_order = {"high": 3, "medium": 2, "low": 1}
        kind_order = {
            "objection": 3,
            "highlight": 3,
            "intent": 2,
            "contrast": 2,
            "social": 2,
            "phrase": 1,
            "volume": 0,
            "action": 0,
            "stance": 0,
            "structure": 0,
            "generic": 0,
        }
        ordered_claims: Iterable[Claim] = sorted(
            claims,
            key=lambda c: (
                -kind_order.get(c.kind, 0),
                -rank_order.get(c.confidence, 0),
                -len(c.evidence),
                c.claim_id,
            ),
        )
        for claim in list(ordered_claims)[:MAX_RECOMMENDATIONS]:
            overview.recommendations.append(
                Recommendation(
                    rank=len(overview.recommendations) + 1,
                    text=f"Act on {claim.claim_id} first: {claim.text}",
                    rationale=(
                        f"Ranked from the report's claims by stated confidence "
                        f"({claim.confidence}) and support ({len(claim.evidence)} cited "
                        f"turn(s)): {claim.confidence_basis}"
                    ),
                    confidence=claim.confidence,  # type: ignore[arg-type]
                    evidence=self._claim_evidence(claim),
                )
            )

        # --- next steps: the caveats the report already attached to claims --
        for claim in claims:
            if len(overview.next_steps) >= 3:
                break
            if not claim.caveats:
                continue
            overview.next_steps.append(
                NextStep(
                    text=f"Before relying on {claim.claim_id}: {claim.caveats[0]}",
                    evidence=self._claim_evidence(claim),
                )
            )
        return overview

    # ---------------------------------------------------------------- anchors
    @staticmethod
    def _claim_evidence(claim: Claim) -> list[OverviewEvidence]:
        return [
            OverviewEvidence(claim_id=claim.claim_id, ref=ev.ref, quote=ev.quote)
            for ev in claim.evidence[:3]
        ]

    @staticmethod
    def _anchors(report: Report, turns: Iterable[AgentTurn]) -> list[OverviewEvidence]:
        """The claim that best covers ``turns``, plus the citations for them.

        The fallback has to anchor to a real claim like everything else. Rather
        than guessing from the claim's text, it picks the claim whose evidence
        overlaps the supporting turns most, and hands back that claim's own
        citations for those turns.
        """
        wanted = {turn.ref.key() for turn in turns}
        if not wanted:
            return []
        best: Claim | None = None
        best_hits = 0
        for claim in report.claims:
            hits = sum(1 for ev in claim.evidence if ev.ref.key() in wanted)
            if hits > best_hits:
                best, best_hits = claim, hits
        if best is None:
            return []
        return [
            OverviewEvidence(claim_id=best.claim_id, ref=ev.ref, quote=ev.quote)
            for ev in best.evidence
            if ev.ref.key() in wanted
        ][:3]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _probe(report: Report, overview: Overview) -> Report:
    """A shallow copy of ``report`` carrying ``overview``.

    Used to run the report's own citation checker over a candidate overview
    without touching the report that will be persisted.
    """
    probe = report.model_copy(deep=False)
    probe.overview = overview
    return probe


def _reattach(overview: Overview, where: str, statement: Any) -> None:
    """Put a surviving statement back at its place in a new Overview."""
    if where == "overview.consensus":
        overview.consensus = statement
    elif where == "overview.feeling":
        overview.feeling = statement
    elif where.startswith("overview.themes["):
        overview.themes.append(statement)
    elif where.startswith("overview.recommendations["):
        overview.recommendations.append(statement)
    elif where.startswith("overview.next_steps["):
        overview.next_steps.append(statement)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """The JSON object in a model's reply, or ``None``.

    Models wrap JSON in prose or in a fenced block despite being asked not to.
    Both are tolerated here; a reply that contains no object at all is treated
    as a synthesis failure so the counted overview can run instead.
    """
    if not text:
        return None
    candidates: list[str] = []
    for match in _JSON_BLOCK.finditer(text):
        candidates.append(match.group(1))
    stripped = text.strip()
    candidates.append(stripped)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _turn_ref(payload: Any) -> TurnRef | None:
    if not isinstance(payload, dict):
        return None
    try:
        return TurnRef(
            round=int(payload["round"]),
            turn=int(payload["turn"]),
            agent_id=str(payload["agent_id"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _clean(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _agreement(value: Any) -> str:
    return value if value in ("strong", "mixed", "none") else "mixed"  # type: ignore[return-value]


def _tone(value: Any) -> str:
    return value if value in ("positive", "negative", "mixed") else "mixed"  # type: ignore[return-value]


def _confidence(value: Any) -> str:
    return value if value in ("low", "medium", "high") else "low"  # type: ignore[return-value]


def _support(value: Any, evidence: list[OverviewEvidence]) -> int:
    """A theme's support count, capped by the citations that back it.

    The model supplies this number. It used to be accepted verbatim, so a theme
    with one cited turn could say "40 supporting turns" in the Markdown. A
    support figure larger than the evidence is not a detail to trust the model
    for; it is the one number in the overview path that was not recomputed from
    the trace.
    """
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return len(evidence)
    if parsed < 0:
        return len(evidence)
    return min(parsed, len(evidence))


__all__ = ["OverviewBuilder", "OVERVIEW_AGENT_ID", "extract_json_object"]
