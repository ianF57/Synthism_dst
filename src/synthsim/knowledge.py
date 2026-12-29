"""The reusable knowledge cache: do not pay a provider twice for one answer.

Two caches, and they are different things
-----------------------------------------
* **This module** is the knowledge cache. Anything an external call produced
  that we judge reusable (a Brave result set, a page extract, an LLM synthesis)
  is stored under a normalised key, and the next request for the same thing is
  served from the database instead of from the provider.
* **:mod:`synthsim.archetypes`** is the persona library: "what it is like to be
  X in Y", which grows as the service is used and which is built *on top of*
  entries in here.

The cache key is the whole design
---------------------------------
A cache that misses on whitespace and casing grows forever and is never reused,
which is the opposite of the point. So the key is normalised and deterministic:

1. NFKC-normalise and casefold the text.
2. Reduce it to word characters, so punctuation, quotes and hyphens vanish.
3. Drop a small set of stopwords, so "plumbing **in** Cape Town" and "**Cape
   Town** plumbing" agree.
4. **Sort and de-duplicate the remaining tokens**, so word order does not matter.

``"Plumbing in Cape Town"``, ``"plumbing cape town"`` and ``"Cape Town
plumbing"`` therefore all reduce to ``cape plumbing town`` and produce one key.

What is deliberately *not* done: no stemming and no synonym mapping. "Plumber"
and "plumbing" stay distinct keys. Stemming is a language-dependent guess, and a
guess that merges two different subjects is worse than a cache that misses:
merging serves an answer to a question nobody asked, which is unfalsifiable from
the outside and would quietly corrupt the library.

Expiry is not optional
----------------------
``expires_at`` is a column, and :meth:`KnowledgeCache.get` filters on it. An
expired entry is never served; it is re-fetched and replaced. Search results go
stale, and a stale cached answer presented as a current one is worse than a
slower fresh one.

A cache must never break the thing it is speeding up
---------------------------------------------------
Every read failure is treated as a miss and every write failure is logged and
swallowed. Losing a cache write costs money; raising it into a run that somebody
has already paid for costs the run.

Nothing identifying is ever stored
----------------------------------
:func:`scrub_identifiers` strips email addresses, telephone numbers, handles and
the "ask for <Name>" / "Mr <Name>" forms from every string before it is stored,
and :func:`assert_no_identifiers` raises if any survive. A cached page may
mention a real person; a knowledge entry may not.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from . import config as config_module
from .models import (
    KNOWLEDGE_CONTEXT_SYNTHESIS,
    KNOWLEDGE_KINDS,
    KNOWLEDGE_PAGE_EXTRACT,
    KNOWLEDGE_SEARCH_RESULT_SET,
    KNOWLEDGE_SOURCE_BRAVE,
    KnowledgeEntry,
)
from .interfaces import SearchResult

log = logging.getLogger(__name__)

#: Bumping this invalidates every cached key at once. Recorded in the key, so an
#: old entry simply stops being found rather than being served under a new rule.
KEY_VERSION = "v1"

#: Words that carry no subject. Deliberately short and only includes words that
#: cannot change what is being asked about: articles and the prepositions that
#: introduce a place or a topic. A word that could matter is never dropped, and
#: stemming is not attempted at all (see the module docstring).
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "near",
        "around",
        "within",
        "and",
        "or",
        "with",
    }
)

#: A key longer than this is hashed instead of carried, so the column stays
#: bounded without two long subjects being truncated onto each other.
MAX_KEY_SUBJECT_CHARS = 180

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


# --------------------------------------------------------------------------- #
# The key
# --------------------------------------------------------------------------- #


def normalise(text: str | None) -> str:
    """The canonical form of one piece of a cache key.

    Casefolded, punctuation-stripped, stopworded, and **sorted**, so word order
    and casing cannot produce two keys for one question. See the module docstring
    for what is deliberately left alone.
    """
    if not text:
        return ""
    folded = unicodedata.normalize("NFKC", str(text)).casefold()
    tokens = _WORD.findall(folded)
    if not tokens:
        return ""
    kept = [t for t in tokens if t not in STOPWORDS]
    if not kept:
        # Everything was a stopword ("the of a"). Keeping the original tokens is
        # the honest fallback: it is still deterministic, and it is a better key
        # than the empty string, which every such query would share.
        kept = tokens
    return " ".join(sorted(set(kept)))


def cache_key(kind: str, *parts: Any) -> str:
    """A normalised, deterministic key for one cached answer.

    ``kind`` is part of the key, so a search result set and a synthesis about the
    same subject can never collide.
    """
    subject = " ".join(normalise(str(p)) for p in parts if p not in (None, ""))
    if len(subject) > MAX_KEY_SUBJECT_CHARS:
        subject = "sha256:" + hashlib.sha256(subject.encode("utf-8")).hexdigest()
    return f"{KEY_VERSION}:{kind}:{subject}"


def search_cache_key(provider: str, query: str, limit: int | None = None) -> str:
    """The key under which a provider's answer to ``query`` is cached.

    The result count is part of the key because it is part of the answer: asking
    for three results and asking for ten are different requests, and serving the
    three-result answer to the ten-result caller would be a quiet truncation.
    """
    parts: list[Any] = [provider, query]
    if limit is not None:
        parts.append(f"limit {limit}")
    return cache_key(KNOWLEDGE_SEARCH_RESULT_SET, *parts)


def page_cache_key(url: str) -> str:
    """The key under which a fetched page's extracted text is cached.

    A page key is **exact**, not normalised. The search normaliser casefolds,
    drops stopwords and sorts words, which is right for a question and wrong for
    a URL: ``https://example.com/a`` and ``https://example.com/or`` collapsed
    onto one key ("a" and "or" are stopwords), as did ``/a/b`` and ``/b/a`` and
    two query strings with the same parameters in a different order. The cache
    is global, so a collision served one page's text as another's, across
    tenants. Hashing the URL verbatim cannot collide in any way that matters.
    """
    digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()
    return f"{KEY_VERSION}:{KNOWLEDGE_PAGE_EXTRACT}:url:{digest}"


# --------------------------------------------------------------------------- #
# Nothing identifying is ever stored
# --------------------------------------------------------------------------- #


class IdentifyingDataError(ValueError):
    """Raised when identifying data is about to reach a cache or an archetype."""


#: Redaction markers are written *into* the stored text rather than the sentence
#: being quietly dropped, so a reader of the cached entry can see that something
#: was removed and why.
REDACTION = "[redacted]"

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_HANDLE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{2,30}\b")
#: Telephone-shaped: at least three groups of digits, optionally punctuated. A
#: digit-count check runs after the match, so "R450 000" (6 digits) is not a
#: phone number while "+27 82 123 4567" (11) is.
_PHONE = re.compile(
    r"(?<![\w])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{1,4}\)[\s.\-]?)?"
    r"\d{1,4}(?:[\s.\-]?\d{2,4}){2,4}(?![\w])"
)
_TITLED_NAME = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Rev|Mx)\.?\s+"
    r"[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){0,2}\b"
)
#: A name introduced by a cue word. The cue list is deliberately narrow: a
#: broader one ("by", "from") redacts places and trades, which is exactly the
#: material the persona library is made of. The cue matches whatever case it is
#: written in; the name itself does not, because case is what identifies it.
#: A name introduced by a cue word.
#:
#: Two deliberate limits, because a person's name and a business's name have the
#: same shape and no regex can tell them apart:
#:
#: * **The cue list is narrow.** "call" and "called" are absent: "Call Cape Town
#:   Plumbers" is a sentence a trade page really carries, and "a tool called
#:   ProPipe" is a product. "by" and "from" are absent for the same reason.
#: * **Over-redaction is the chosen failure.** Where a cue really is ambiguous,
#:   the fragment is redacted and the marker is visible in the stored text, which
#:   is a cosmetic loss. The other direction stores a real person's name, which is
#:   a constraint this project does not break.
_CONTACT_NAME = re.compile(
    r"\b(?i:contact|ask for|speak to|speak with|owner|manager|director|"
    r"founder|named)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
)
#: A **single** given name after the least ambiguous cues ("ask for Riaan").
_CUE_SINGLE_NAME = re.compile(
    r"\b(?i:ask for|named|speak to|speak with)\s+([A-Z][a-z]{2,})\b"
)

_PHONE_MIN_DIGITS = 9
_PHONE_MAX_DIGITS = 15


def _digits(text: str) -> int:
    return sum(1 for ch in text if ch.isdigit())


def find_identifiers(text: str | None) -> list[str]:
    """Every identifying fragment in ``text``. Empty means "nothing recognised".

    Recognised means recognised by pattern, and the patterns are listed above.
    This is a filter, not a guarantee: it catches the forms a scraped page
    actually carries (an email, a phone number, "ask for John Smith"), and the
    archetype prompt independently forbids names. Saying it is a guarantee would
    be the kind of claim this project does not make.
    """
    if not text:
        return []
    found: list[str] = []
    for pattern in (_EMAIL, _HANDLE, _TITLED_NAME):
        found.extend(match.group(0) for match in pattern.finditer(text))
    found.extend(match.group(1) for match in _CONTACT_NAME.finditer(text))
    found.extend(match.group(1) for match in _CUE_SINGLE_NAME.finditer(text))
    for match in _PHONE.finditer(text):
        if _PHONE_MIN_DIGITS <= _digits(match.group(0)) <= _PHONE_MAX_DIGITS:
            found.append(match.group(0))
    # One fragment can be caught by two patterns ("call Mr Thabo Nkosi" is both a
    # titled name and a cued one). Reporting it once is what makes the count in
    # the error message mean something.
    return list(dict.fromkeys(found))


def scrub_identifiers(text: str | None) -> str:
    """Replace every recognised identifier with :data:`REDACTION`."""
    if not text:
        return text or ""
    cleaned = _EMAIL.sub(REDACTION, text)
    cleaned = _TITLED_NAME.sub(REDACTION, cleaned)
    cleaned = _CONTACT_NAME.sub(lambda m: f"{m.group(0)[: m.start(1) - m.start(0)]}{REDACTION}", cleaned)
    cleaned = _CUE_SINGLE_NAME.sub(lambda m: f"{m.group(0)[: m.start(1) - m.start(0)]}{REDACTION}", cleaned)
    cleaned = _HANDLE.sub(REDACTION, cleaned)
    cleaned = _PHONE.sub(
        lambda m: (
            REDACTION
            if _PHONE_MIN_DIGITS <= _digits(m.group(0)) <= _PHONE_MAX_DIGITS
            else m.group(0)
        ),
        cleaned,
    )
    return cleaned


def scrub_payload(value: Any) -> Any:
    """Scrub every string in a JSON-ish structure, keeping its shape.

    Dict keys are scrubbed too: a page's structure can carry a name in a key
    ("John Smith: 555 1234") as easily as in a value.
    """
    if isinstance(value, str):
        return scrub_identifiers(value)
    if isinstance(value, dict):
        return {str(scrub_identifiers(str(k))): scrub_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub_payload(v) for v in value]
    return value


def assert_no_identifiers(value: Any, *, where: str = "payload") -> None:
    """Raise unless ``value`` is free of identifying data.

    Called immediately before anything is stored or used, as a second line of
    defence behind :func:`scrub_payload`. It is reachable: a test plants a name
    and a telephone number and asserts this raises, so it cannot pass vacuously.
    """
    found = _identifiers_in(value)
    if found:
        raise IdentifyingDataError(
            f"{where} carries identifying data and must not be stored: "
            + ", ".join(sorted(set(found))[:5])
        )


def _identifiers_in(value: Any) -> list[str]:
    if isinstance(value, str):
        return find_identifiers(value)
    if isinstance(value, dict):
        out: list[str] = []
        for key, item in value.items():
            out.extend(_identifiers_in(str(key)))
            out.extend(_identifiers_in(item))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_identifiers_in(item))
        return out
    return []


# --------------------------------------------------------------------------- #
# The cache
# --------------------------------------------------------------------------- #

#: Which setting holds the TTL for each kind. Expiry is per kind because the
#: material stales at different rates: a search result set is the fastest to go
#: off, a synthesis about an occupation the slowest.
_TTL_SETTING = {
    KNOWLEDGE_SEARCH_RESULT_SET: "knowledge_search_ttl_days",
    KNOWLEDGE_CONTEXT_SYNTHESIS: "knowledge_synthesis_ttl_days",
    KNOWLEDGE_PAGE_EXTRACT: "knowledge_page_ttl_days",
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgeCache:
    """Read-through cache over ``knowledge_entries``.

    The rule it exists to enforce: **look up first, call the provider only on a
    miss, and store the answer before returning it.** Every call logs whether it
    was a hit or a miss, because a saving nobody can see is a saving nobody can
    verify.

    Sessions
    --------
    Given a ``session``, the cache joins that transaction and leaves the commit
    to the caller. Without one, it opens a short-lived scope of its own. The
    distinction matters on SQLite, where a second writer is blocked while a
    transaction is open, and it is why the run path hands the running session to
    the sources layer and gives the engine's own searches their own scope.
    """

    def __init__(
        self,
        settings: config_module.Settings | None = None,
        *,
        session: Session | None = None,
        run_id: str | None = None,
    ) -> None:
        self._settings = settings
        self._session = session
        self.run_id = run_id

    @property
    def settings(self) -> config_module.Settings:
        return self._settings or config_module.get_settings()

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.settings, "knowledge_cache_enabled", True))

    def ttl_days(self, kind: str) -> int:
        return int(getattr(self.settings, _TTL_SETTING[kind], 30))

    def expiry_for(self, kind: str, *, now: datetime | None = None) -> datetime:
        return (now or _utcnow()) + timedelta(days=self.ttl_days(kind))

    # ---------------------------------------------------------------- session
    @contextmanager
    def _scope(self) -> Iterator[Session]:
        if self._session is not None:
            yield self._session
            return
        from . import db as db_module

        with db_module.session_scope() as borrowed:
            yield borrowed

    # ------------------------------------------------------------------ read
    def get(self, kind: str, key: str) -> KnowledgeEntry | None:
        """A fresh entry, or ``None``. **An expired entry is never returned.**

        A hit bumps ``hit_count`` and ``last_hit_at``, which is what makes reuse
        visible: a key with a high count is a question the service keeps being
        asked, and the saving it represents is measurable rather than claimed.
        """
        try:
            with self._scope() as session:
                row = session.execute(
                    select(KnowledgeEntry).where(
                        KnowledgeEntry.cache_key == key,
                        KnowledgeEntry.kind == kind,
                        KnowledgeEntry.expires_at > _utcnow(),
                    )
                ).scalar_one_or_none()
                if row is not None:
                    row.hit_count = (row.hit_count or 0) + 1
                    row.last_hit_at = _utcnow()
                    session.flush()
                return row
        except SQLAlchemyError as exc:  # a cache read must never break a caller
            log.warning("knowledge cache read failed (%s); treating as a miss", exc)
            return None

    def read_through(
        self,
        kind: str,
        key: str,
        producer: Callable[[], Any],
        *,
        scope: dict[str, Any] | None = None,
        source: str = "llm",
        source_urls: Sequence[str] = (),
        accept: Callable[[Any], bool] | None = None,
    ) -> tuple[Any, bool]:
        """Return ``(value, was_hit)``.

        On a miss, ``producer()`` is called (that is the provider call, the thing
        being avoided), its result is stored, and ``was_hit`` is ``False``. On a
        hit the provider is not called at all.

        ``accept`` decides whether an answer is worth storing. It exists for the
        empty result: a provider that is rate limited returns no results, and
        caching that would poison the key for the whole TTL.
        """
        if not self.enabled:
            log.info(
                "knowledge cache disabled; calling the provider",
                extra={"kind": kind, "cache_key": key, "hit": False},
            )
            return producer(), False

        entry = self.get(kind, key)
        if entry is not None:
            log.info(
                "knowledge cache hit; no provider call",
                extra={
                    "kind": kind,
                    "cache_key": key,
                    "hit": True,
                    "hit_count": entry.hit_count,
                    "entry_id": entry.id,
                },
            )
            return entry.content, True

        value = producer()
        log.info(
            "knowledge cache miss; provider called and the answer stored",
            extra={"kind": kind, "cache_key": key, "hit": False},
        )
        if accept is None or accept(value):
            self.store(
                kind,
                key,
                content=value,
                scope=scope,
                source=source,
                source_urls=source_urls,
            )
        else:
            log.info(
                "knowledge cache: the answer is not worth storing, so it is not cached",
                extra={"kind": kind, "cache_key": key},
            )
        return value, False

    # ----------------------------------------------------------------- write
    def store(
        self,
        kind: str,
        key: str,
        *,
        content: Any,
        scope: dict[str, Any] | None = None,
        source: str = "llm",
        source_urls: Sequence[str] = (),
        run_id: str | None = None,
    ) -> KnowledgeEntry | None:
        """Insert the entry, or replace the one already under this key.

        Replacing in place rather than appending keeps one row per question, and
        the unique constraint on ``cache_key`` is what makes that true even if
        two callers race: the loser re-reads rather than duplicating.

        Nothing identifying is stored: the content and the scope are scrubbed,
        and :func:`assert_no_identifiers` runs after the scrub as a check that
        can actually fail (see the test that plants a name).
        """
        if kind not in KNOWLEDGE_KINDS:
            raise ValueError(f"unknown knowledge kind {kind!r}")
        now = _utcnow()
        safe_content = scrub_payload(content)
        safe_scope = scrub_payload(dict(scope or {}))
        # Source URLs were stored verbatim. A user-supplied URL can carry an
        # email address or a handle in its path or query, and the cache is
        # global, so the rule that applies to content and scope applies here.
        safe_urls = [scrub_identifiers(str(u)) for u in source_urls][:50]
        assert_no_identifiers(safe_content, where=f"{kind} content")
        assert_no_identifiers(safe_scope, where=f"{kind} scope")
        assert_no_identifiers(safe_urls, where=f"{kind} source_urls")

        try:
            with self._scope() as session:
                row = session.execute(
                    select(KnowledgeEntry).where(KnowledgeEntry.cache_key == key)
                ).scalar_one_or_none()
                if row is None:
                    row = KnowledgeEntry(
                        kind=kind,
                        cache_key=key,
                        hit_count=0,
                    )
                    session.add(row)
                row.scope = safe_scope
                row.content = safe_content
                row.source = source
                row.source_urls = safe_urls
                row.fetched_at = now
                row.expires_at = self.expiry_for(kind, now=now)
                if row.run_id_first_seen is None:
                    row.run_id_first_seen = run_id or self.run_id
                session.flush()
                return row
        except SQLAlchemyError as exc:
            # Logged and swallowed on purpose: see the module docstring. Losing a
            # cache write costs a provider call; raising it costs the run.
            log.warning(
                "knowledge cache write failed (%s); the answer was used but not cached",
                exc,
                extra={"kind": kind, "cache_key": key},
            )
            return None


# --------------------------------------------------------------------------- #
# The search adapter, with the cache in front of it
# --------------------------------------------------------------------------- #


class CachedSearchAdapter:
    """A :class:`~synthsim.interfaces.SearchAdapter` that reads through the cache.

    Wraps *any* adapter, so the rule is structural rather than remembered: there
    is one place the provider is called from, and it is behind this. An identical
    query inside the TTL makes **no provider call at all**, which is the property
    ``tests/test_knowledge_cache.py`` asserts by counting calls.

    Nothing else about the adapter changes: ``name``, ``enabled``,
    ``unavailable_reason`` and ``health()`` are the wrapped adapter's, because
    ``/seeds/inspect`` reports "search is unavailable" from them and a wrapper
    that swallowed the reason would turn a missing key into an empty result list.
    """

    def __init__(self, inner: Any, cache: KnowledgeCache) -> None:
        self.inner = inner
        self.cache = cache
        #: Whether the last query was served from the cache. Exposed so a caller
        #: can say so in the artefact it builds, rather than reporting a cached
        #: answer as one the provider was just asked for.
        self.last_hit: bool | None = None

    # ------------------------------------------------------------- delegation
    @property
    def name(self) -> str:
        return getattr(self.inner, "name", "null")

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.inner, "enabled", False))

    @property
    def unavailable_reason(self) -> str | None:
        return getattr(self.inner, "unavailable_reason", None)

    def health(self) -> dict:
        probe = getattr(self.inner, "health", None)
        health = probe() if callable(probe) else {"ok": True, "adapter": self.name}
        health = dict(health)
        health["cache"] = {
            "enabled": self.cache.enabled,
            "search_ttl_days": self.cache.ttl_days(KNOWLEDGE_SEARCH_RESULT_SET),
        }
        return health

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if not self.enabled:
            # A provider that is not configured is not a cached answer. Passing
            # through keeps "search is unavailable" distinguishable from "this
            # was the answer last time", which the UI depends on.
            return self.inner.search(query, limit=limit)

        count = max(1, min(int(limit or 5), 20))
        key = search_cache_key(self.name, query, count)

        def _call() -> dict[str, Any]:
            results = self.inner.search(query, limit=count)
            return {
                "query": query,
                "provider": self.name,
                "limit": count,
                "results": [
                    {
                        "title": r.title,
                        "url": r.url,
                        "snippet": r.snippet,
                        "score": r.score,
                    }
                    for r in results
                ],
            }

        content, hit = self.cache.read_through(
            KNOWLEDGE_SEARCH_RESULT_SET,
            key,
            _call,
            scope={
                "query": query,
                "normalised_query": normalise(query),
                "provider": self.name,
                "limit": count,
                "locale": getattr(self.inner, "country", None),
            },
            source=KNOWLEDGE_SOURCE_BRAVE if self.name == "brave" else "llm",
            # An empty result set is not cached: a rate-limited or down provider
            # answers with nothing, and storing that would keep answering with
            # nothing long after the provider recovered.
            accept=lambda payload: bool((payload or {}).get("results")),
        )
        self.last_hit = hit
        return [
            SearchResult(
                title=str(item.get("title") or ""),
                url=item.get("url"),
                snippet=str(item.get("snippet") or ""),
                score=float(item.get("score") or 0.0),
            )
            for item in ((content or {}).get("results") or [])
            if isinstance(item, dict)
        ]


# --------------------------------------------------------------------------- #
# Operator surface: what is stale, and purging it
# --------------------------------------------------------------------------- #


def stats(session: Session, *, now: datetime | None = None) -> dict[str, Any]:
    """How much is cached, how much of it is expired, and what was reused.

    "Report how many entries are expired" is a requirement, not a nicety: an
    operator has to be able to see what is stale without reading the table by
    hand. ``expired`` counts rows that are still present but will not be served.
    """
    moment = now or _utcnow()
    total = session.execute(select(func.count()).select_from(KnowledgeEntry)).scalar_one()
    expired = session.execute(
        select(func.count())
        .select_from(KnowledgeEntry)
        .where(KnowledgeEntry.expires_at <= moment)
    ).scalar_one()
    hits = session.execute(
        select(func.coalesce(func.sum(KnowledgeEntry.hit_count), 0))
    ).scalar_one()

    by_kind: dict[str, dict[str, int]] = {}
    for kind in KNOWLEDGE_KINDS:
        rows = session.execute(
            select(func.count(), func.coalesce(func.sum(KnowledgeEntry.hit_count), 0))
            .select_from(KnowledgeEntry)
            .where(KnowledgeEntry.kind == kind)
        ).one()
        expired_kind = session.execute(
            select(func.count())
            .select_from(KnowledgeEntry)
            .where(KnowledgeEntry.kind == kind, KnowledgeEntry.expires_at <= moment)
        ).scalar_one()
        by_kind[kind] = {
            "entries": int(rows[0] or 0),
            "expired": int(expired_kind or 0),
            "hits": int(rows[1] or 0),
        }

    return {
        "entries": int(total or 0),
        "expired": int(expired or 0),
        "fresh": int((total or 0) - (expired or 0)),
        "hits": int(hits or 0),
        "by_kind": by_kind,
    }


def purge_expired(session: Session, *, kind: str | None = None) -> int:
    """Delete expired entries. Returns how many were removed.

    Purging is not the same as ignoring: an expired entry is already never
    served, and removing it is what stops the table growing without bound. A
    purge never touches a fresh row, so an expired-then-refetched key is safe.
    """
    condition = [KnowledgeEntry.expires_at <= _utcnow()]
    if kind is not None:
        if kind not in KNOWLEDGE_KINDS:
            raise ValueError(f"unknown knowledge kind {kind!r}")
        condition.append(KnowledgeEntry.kind == kind)
    result = session.execute(delete(KnowledgeEntry).where(*condition))
    return int(result.rowcount or 0)


def purge_key(session: Session, key: str) -> int:
    """Delete one entry by its cache key, fresh or not. Returns 0 or 1."""
    result = session.execute(delete(KnowledgeEntry).where(KnowledgeEntry.cache_key == key))
    return int(result.rowcount or 0)


__all__ = [
    "CachedSearchAdapter",
    "IdentifyingDataError",
    "KEY_VERSION",
    "KnowledgeCache",
    "REDACTION",
    "STOPWORDS",
    "assert_no_identifiers",
    "cache_key",
    "find_identifiers",
    "normalise",
    "page_cache_key",
    "purge_expired",
    "purge_key",
    "scrub_identifiers",
    "scrub_payload",
    "search_cache_key",
    "stats",
]
