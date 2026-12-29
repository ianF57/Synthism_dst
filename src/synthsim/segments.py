"""Audience categories suggested from the run's own prompt.

What this is
------------
The panel a run is built from used to be six hardcoded categories. This module
asks a model, once per concept, which broad audience categories *this* concept
should be tested against, and returns them for the customer to edit before the
run is created. The six remain the default and the fallback; they are never
removed.

Why it is cached
----------------
The same subject, trade and region asked twice is the same question, and paying a
model twice for it is the thing the knowledge cache exists to prevent. So the
answer goes through :class:`synthsim.knowledge.KnowledgeCache` under a normalised
key, exactly as the archetype synthesis does: ``"Cold brew for commuters"`` and
``"cold brew for commuters"`` resolve to one row, and the second call makes no
model call at all. A suggestion that came back from the cache says so
(``basis="cached"``), the way an archetype reports its basis.

The call is metered
-------------------
The suggestion is a real model call, so it is made through
:class:`synthsim.ledger.AccountingLLMProvider` with a ledger of its own. It is
not attached to a run (a run does not exist yet), so it does **not** appear on
any run's cost page: its measured tokens and its cost to us are returned in the
response and logged, which is what makes it accounted for rather than invisible.

Population-level categories only
---------------------------------
Personas come from broad categories only (never identifiable individuals or
narrow demographic slices). The prompt
asks for population-level categories and forbids naming people. The code does
not take the model's word for it: :func:`clean_categories` refuses a category
that carries an identifier the project already recognises, that is shaped like a
person's name, or that is a narrow demographic slice. The check is a heuristic
and is described as one below, not as a guarantee.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from . import config as config_module
from .archetypes import ARCHETYPE_MAX_TOKENS, ArchetypeLibrary, archetype_key
from .interfaces import LLMCallContext, LLMProvider
from .knowledge import KnowledgeCache, cache_key, find_identifiers, normalise
from .ledger import AccountingLLMProvider, TokenLedger
from .llm.factory import build_provider
from .models import KNOWLEDGE_CONTEXT_SYNTHESIS, KNOWLEDGE_SOURCE_LLM
from .overview import extract_json_object
from .persona import DEFAULT_SEGMENTS
from .schemas import RunParameters, SegmentSpec, TokenUsage

log = logging.getLogger(__name__)

#: The knowledge kind the suggestion is cached under. It is the *synthesis* kind,
#: not a kind of its own, and that is deliberate: the kind values are pinned by a
#: CHECK constraint on ``knowledge_entries``, so a new one would need a migration
#: on the deployment's database for a cache bucket that needs no new column.
#: ``CACHE_TOPIC`` is part of the cache key, so a suggestion can never collide with
#: an archetype synthesis, and its ``scope`` carries the topic, so a reader of the
#: table can tell the two apart.
CACHE_KIND = KNOWLEDGE_CONTEXT_SYNTHESIS
CACHE_TOPIC = "audience_categories"

#: Bumping this invalidates every cached suggestion at once, because it is part
#: of the key. A change to the prompt is then visible in the cache rather than
#: being an invisible difference between two answers to the same question.
AUDIENCE_PROMPT_VERSION = "audience-v1"

#: Warm but not wandering: a brainstorm of categories, not a description.
AUDIENCE_TEMPERATURE = 0.7

#: A reasoning model spends tokens before it answers, and a reply cut off
#: mid-object is unparseable. Generous for the same reason the archetype
#: budget is.
AUDIENCE_MAX_TOKENS = 900

#: The ledger coordinate. ``audience`` is not a persona id (those are 16 hex
#: characters) and not a run id, so the row can be told apart from both.
AUDIENCE_AGENT_ID = "audience"
AUDIENCE_PURPOSE = "audience_suggestion"

#: The range the customer is offered. Below four, the panel cannot disagree with
#: itself; above eight, one run cannot afford the archetypes for it.
MIN_CATEGORIES = 4
MAX_CATEGORIES = 8

MAX_NAME_CHARS = 80
MAX_DESCRIPTION_CHARS = 240
MIN_WEIGHT = 0.1
MAX_WEIGHT = 5.0

BASIS_GENERATED = "generated"
BASIS_CACHED = "cached"
BASIS_FALLBACK = "fallback"

SOURCE_MODEL = "model"
SOURCE_DEFAULT = "default"

#: Why the fallback happened, in a phrase the UI can render. Kept as keys so a
#: test can assert on the cause rather than on wording.
REASON_NO_MODEL = "no_model"
REASON_REFUSED = "refused_identifying_data"
REASON_UNUSABLE = "unusable_reply"
REASON_DISABLED = "disabled"


# --------------------------------------------------------------------------- #
# Refusing anything that looks like a person
# --------------------------------------------------------------------------- #

#: A category label is a common noun phrase ("budget-conscious household
#: shopper"), so it is written in lower case. Two or three Title-Case words with
#: nothing else is how a person's name, a place or a brand is written, which is
#: exactly what rule 8 forbids. This is a heuristic: it will also refuse a
#: legitimate but Title-Cased category label, and the prompt asks for lower-case
#: labels so that is rare. Over-refusing is the chosen failure, for the same
#: reason :mod:`synthsim.knowledge` chooses it when scrubbing a page.
_PERSON_SHAPED = re.compile(r"^[A-Z][a-z'’\-]+(?:\s+[A-Z][a-z'’\-]+){1,2}$")

#: A narrow demographic slice: rule 8 names these alongside individuals. Catching
#: every phrasing is not possible; an explicit age is the form a model reaches for
#: when it starts slicing a population into people.
_NARROW_SLICE = re.compile(
    r"(?:"
    r"\bage[d]?\s*\d{1,2}\b"
    r"|\b\d{1,2}\s*(?:-|\s)?years?(?:-|\s)?old\b"
    r"|\b\d{1,2}\s*(?:yo|y/o)\b"
    r")",
    re.IGNORECASE,
)


def refusal_reason(name: str, description: str) -> str | None:
    """Why this category may not be shown, or ``None`` if it may.

    The order matters only for the message: an identifier is the strongest
    signal, so it is checked first.
    """
    for text in (name, description):
        found = find_identifiers(text)
        if found:
            return f"looks like it identifies a person ({found[0]})"
    if _PERSON_SHAPED.match(name.strip()):
        return "looks like a person's name rather than a category"
    for text in (name, description):
        match = _NARROW_SLICE.search(text)
        if match:
            return f"names a narrow demographic slice ({match.group(0).strip()})"
    return None


# --------------------------------------------------------------------------- #
# Cleaning a model's answer
# --------------------------------------------------------------------------- #


def _trim(text: Any, limit: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") or collapsed[:limit]


def _weight(value: Any) -> float:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return 1.0
    if weight != weight or weight in (float("inf"), float("-inf")):
        return 1.0
    return max(MIN_WEIGHT, min(MAX_WEIGHT, weight))


def clean_categories(
    payload: Any,
) -> tuple[list[SegmentSpec], list[str]]:
    """The usable categories, and the labels that were refused and why.

    An empty list means "nothing usable came back", which the caller turns into
    the fallback. A partially usable reply is used: refusing one category out of
    eight is better than discarding the other seven, and the count of refusals is
    reported rather than hidden.
    """
    raw = payload.get("categories") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return [], []
    kept: list[SegmentSpec] = []
    refused: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = _trim(item.get("name"), MAX_NAME_CHARS)
        description = _trim(item.get("description"), MAX_DESCRIPTION_CHARS)
        if not name or not description:
            continue
        reason = refusal_reason(name, description)
        if reason is not None:
            refused.append(f"{name}: {reason}")
            continue
        key = normalise(name)
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(
            SegmentSpec(name=name, description=description, weight=_weight(item.get("weight")))
        )
        if len(kept) >= MAX_CATEGORIES:
            break
    return kept, refused


def build_audience_prompt(
    subject: str,
    industry: str | None = None,
    region: str | None = None,
) -> str:
    """The prompt the categories are asked for with.

    It states the population-level rule in the prompt as well as enforcing it
    afterwards, so a model that follows instructions never has a category refused
    and a model that does not is caught.
    """
    lines = [
        "You are choosing the audience categories for a synthetic concept test.",
        "",
        "Design the broad categories that a concept test for THIS concept would",
        "sample from. They are categories of people, described at the level of a",
        "population, and they must be able to disagree with each other about this",
        "concept: a set that would all react the same way says nothing.",
        "",
        "The concept:",
        _trim(subject, 4000),
    ]
    industry = (industry or "").strip()
    region = (region or "").strip()
    if industry:
        lines += ["", f"Trade or industry: {_trim(industry, 120)}"]
    if region:
        lines += ["", f"Country or region: {_trim(region, 120)}"]
    lines += [
        "",
        "Rules, and they are not negotiable:",
        "- Between 4 and 8 categories.",
        "- A name is a short label in lower case, at most four words, with no",
        "  capital letters and no proper nouns or brand names.",
        "- A description is one sentence saying who they are and what they care",
        "  about, at the level of a population, not an individual.",
        "- Never name a person, never use a title with a name, and never describe a",
        "  narrow demographic slice (an age, a single household, a street). Nothing",
        "  may identify anybody.",
        "- Give each category a weight between 0.5 and 2.0 for how large a share of",
        "  the audience they are, relative to the others.",
        "",
        "Reply with one JSON object and nothing else:",
        '{"categories": [{"name": "...", "description": "...", "weight": 1.0}]}',
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The suggestion
# --------------------------------------------------------------------------- #


@dataclass
class SuggestionResult:
    """The categories, where they came from, and what the call cost."""

    categories: list[SegmentSpec]
    #: ``generated`` (a model answered this call), ``cached`` (a model answered an
    #: earlier, identical call) or ``fallback`` (the six, because no model was
    #: reachable or the answer was unusable).
    basis: str
    source: str
    note: str
    #: One entry per category that was refused, naming the category and why.
    refused: list[str] = field(default_factory=list)
    #: Set only when the fallback happened. One of the ``REASON_*`` keys.
    reason: str | None = None
    #: Measured usage of THIS call. ``None`` on a cache hit, because no call was
    #: made, and ``None`` on a fallback that never reached the provider.
    usage: TokenUsage | None = None
    model_id: str | None = None
    hit_count: int | None = None
    cache_entry_id: int | None = None


class AudienceSuggester:
    """Ask the model for the categories, read through the knowledge cache."""
    def __init__(self, settings: config_module.Settings | None = None) -> None:
        self._settings = settings

    @property
    def settings(self) -> config_module.Settings:
        return self._settings or config_module.get_settings()

    def suggest(
        self,
        session: Session | None = None,
        *,
        subject: str,
        industry: str | None = None,
        region: str | None = None,
        provider: LLMProvider | None = None,
        ledger: TokenLedger | None = None,
        cache: KnowledgeCache | None = None,
    ) -> SuggestionResult:
        """Categories for this concept, or the six, and which happened.

        Never raises for a model problem: an unreachable provider, a reply that is
        not JSON, or an answer with nothing usable in it all come back as the
        fallback with a reason. The panel must never be empty, because an empty
        panel reads as "there are no audiences", which is false.
        """
        subject = (subject or "").strip()
        industry = (industry or "").strip() or None
        region = (region or "").strip() or None
        if not subject:
            return self._fallback(REASON_UNUSABLE, "there was no subject to work from")

        cache = cache or KnowledgeCache(self.settings, session=session)
        key = cache_key(
            CACHE_KIND,
            CACHE_TOPIC,
            AUDIENCE_PROMPT_VERSION,
            subject,
            industry,
            region,
        )

        # What the producer filled in, read back after ``read_through``. The cached
        # content cannot carry a TokenUsage (it is a JSON column), so the usage of
        # a call made on this request is kept beside it.
        produced: dict[str, Any] = {}
        refusals: list[str] = []

        def producer() -> dict[str, Any]:
            categories, model_id, used, refused, reached = self._ask(
                subject=subject,
                industry=industry,
                region=region,
                provider=provider,
                ledger=ledger,
            )
            produced["usage"] = used
            produced["model_id"] = model_id
            produced["reached"] = reached
            refusals.extend(refused)
            return {"categories": [c.model_dump() for c in categories], "model_id": model_id}

        try:
            content, was_hit = cache.read_through(
                CACHE_KIND,
                key,
                producer,
                scope={
                    "subject": subject,
                    "industry": industry,
                    "region": region,
                    "normalised": normalise(f"{subject} {industry} {region}"),
                    "topic": CACHE_TOPIC,
                    "prompt_version": AUDIENCE_PROMPT_VERSION,
                },
                source=KNOWLEDGE_SOURCE_LLM,
                # Fewer than MIN_CATEGORIES is a failed call, not an answer. It
                # used to pass the accept check and be cached, so every repeat
                # inside the TTL fell back with "the model returned fewer than
                # four usable categories" without calling the model at all.
                accept=lambda value: len(value.get("categories") or [])
                >= MIN_CATEGORIES,
            )
        except Exception:  # noqa: BLE001 - a suggestion must never fail the request
            log.exception("audience suggestion failed for %r", subject[:80])
            return self._fallback(REASON_UNUSABLE, "the suggestion call failed")

        categories = [self._to_spec(c) for c in (content or {}).get("categories") or []]
        categories = [c for c in categories if c is not None]
        if len(categories) < MIN_CATEGORIES:
            # The model answered, and the answer was too thin or was refused down
            # to nothing. Fall back, and say which of the two happened; if the
            # model was never reached at all, say that instead.
            if not produced.get("reached", True):
                reason = REASON_NO_MODEL
                note = "No model could be reached for a suggestion."
            elif refusals:
                reason = REASON_REFUSED
                note = "; ".join(refusals)
            else:
                reason = REASON_UNUSABLE
                note = "The model returned fewer than four usable categories."
            return self._fallback(
                reason,
                note,
                refused=refusals,
                usage=produced.get("usage"),
                model_id=produced.get("model_id"),
            )

        entry_id = None
        hit_count = None
        if was_hit:
            note = (
                "Reused a suggestion already made for this concept, trade and "
                "region, so no model call was made for it."
            )
            basis = BASIS_CACHED
        else:
            note = "Suggested by the model for this concept."
            basis = BASIS_GENERATED
        return SuggestionResult(
            categories=categories,
            basis=basis,
            source=SOURCE_MODEL,
            note=note,
            refused=refusals,
            usage=produced.get("usage"),
            model_id=produced.get("model_id") or (content or {}).get("model_id"),
            hit_count=hit_count,
            cache_entry_id=entry_id,
        )
    # ------------------------------------------------------------------ internals
    def _ask(
        self,
        *,
        subject: str,
        industry: str | None,
        region: str | None,
        provider: LLMProvider | None,
        ledger: TokenLedger | None,
    ) -> tuple[list[SegmentSpec], str | None, TokenUsage | None, list[str], bool]:
        """One accounted model call.

        The last element is ``reached``: ``False`` when no provider could be built
        or the call failed, which is a different thing from a model that answered
        badly and is reported differently.
        """
        inner = provider
        if inner is None:
            try:
                inner = build_provider(self.settings)
            except Exception:  # noqa: BLE001 - an unconfigured provider is a fallback
                log.warning("no llm provider could be built for the audience suggestion")
                return [], None, None, [], False
        # Always through the accounting wrapper, even when a provider is handed in:
        # a call that is not metered is a call that is invisible on the bill.
        ledger = ledger or TokenLedger("audience_suggestion")
        metered = AccountingLLMProvider(inner, ledger)

        prompt = build_audience_prompt(subject, industry, region)
        ctx = LLMCallContext(
            run_id=ledger.run_id,
            round=0,
            turn=0,
            agent_id=AUDIENCE_AGENT_ID,
            purpose=AUDIENCE_PURPOSE,
        )
        params = RunParameters(
            temperature=AUDIENCE_TEMPERATURE,
            top_p=0.9,
            max_tokens=AUDIENCE_MAX_TOKENS,
        )
        try:
            response = metered.complete(prompt, params, ctx)
        except Exception:  # noqa: BLE001 - a model outage is a fallback, not an error
            log.warning("audience suggestion call failed", exc_info=True)
            return [], None, None, [], False

        model_id: str | None = None
        try:
            model_id = metered.describe().model
        except Exception:  # noqa: BLE001 - describe is best-effort metadata
            model_id = None

        parsed = extract_json_object(response.text)
        if parsed is None:
            log.warning(
                "audience suggestion reply was not a JSON object (%d chars)",
                len(response.text or ""),
            )
            return [], model_id, response.usage, [], True

        categories, refused = clean_categories(parsed)
        return categories, model_id, response.usage, refused, True

    @staticmethod
    def _to_spec(value: Any) -> SegmentSpec | None:
        if not isinstance(value, dict):
            return None
        name = _trim(value.get("name"), MAX_NAME_CHARS)
        description = _trim(value.get("description"), MAX_DESCRIPTION_CHARS)
        if not name or not description:
            return None
        # Cached entries were checked before they were stored; this is the same
        # check run again on the way out, so a hand-edited row cannot reach a panel.
        if refusal_reason(name, description) is not None:
            return None
        return SegmentSpec(name=name, description=description, weight=_weight(value.get("weight")))

    def _fallback(
        self,
        reason: str,
        note: str,
        *,
        refused: Sequence[str] | None = None,
        usage: TokenUsage | None = None,
        model_id: str | None = None,
    ) -> SuggestionResult:
        return SuggestionResult(
            categories=list(DEFAULT_SEGMENTS),
            basis=BASIS_FALLBACK,
            source=SOURCE_DEFAULT,
            note=note,
            refused=list(refused or []),
            reason=reason,
            usage=usage,
            model_id=model_id,
        )


# --------------------------------------------------------------------------- #
# What a set of categories will cost in archetypes
# --------------------------------------------------------------------------- #


def new_archetype_names(
    session: Session,
    settings: config_module.Settings,
    *,
    industry: str | None,
    region: str | None,
    segments: Sequence[str],
) -> list[str]:
    """The categories that have no fresh archetype for this trade and place.

    Empty when there is no industry or no region, because then no archetype is
    looked up at all. Capped at ``archetype_max_per_run``, because that is how
    many the run will actually synthesise; a segment past the cap costs nothing,
    and the run says so in its warnings.
    """
    industry = (industry or "").strip()
    region = (region or "").strip()
    names = list(dict.fromkeys(str(s).strip() for s in segments if str(s).strip()))
    if not (industry and region and names):
        return []
    limit = max(1, int(getattr(settings, "archetype_max_per_run", 8)))
    library = ArchetypeLibrary(settings)
    missing: list[str] = []
    for name in names[:limit]:
        try:
            row = library.lookup(session, archetype_key(industry, region, name))
        except SQLAlchemyError:  # pragma: no cover - defensive
            row = None
        if row is None:
            missing.append(name)
    return missing


def known_archetype_segments(
    session: Session,
    settings: config_module.Settings,
    *,
    industry: str | None,
    region: str | None,
    segments: Sequence[str],
) -> tuple[list[str], list[str]]:
    """``(known, new)`` for this trade, place and set of categories."""
    names = list(dict.fromkeys(str(s).strip() for s in segments if str(s).strip()))
    if not ((industry or "").strip() and (region or "").strip() and names):
        return [], []
    new = set(new_archetype_names(
        session, settings, industry=industry, region=region, segments=names
    ))
    return [n for n in names if n not in new], [n for n in names if n in new]


__all__ = [
    "AUDIENCE_PROMPT_VERSION",
    "AudienceSuggester",
    "BASIS_CACHED",
    "BASIS_FALLBACK",
    "BASIS_GENERATED",
    "SuggestionResult",
    "build_audience_prompt",
    "clean_categories",
    "known_archetype_segments",
    "new_archetype_names",
    "refusal_reason",
]
