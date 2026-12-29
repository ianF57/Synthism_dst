"""SearchAdapter: a real provider, behind the same interface as the null one.

Two adapters and one factory:

* :class:`NullSearchAdapter` is still the default and still does nothing.
* :class:`BraveSearchAdapter` talks to the Brave Search API, which is a **paid
  API with a documented contract**. It was chosen over scraping a search engine's
  HTML because scraping is fragile in a way that shows up as a customer-visible
  breakage, and because it is against the terms of most engines.

**A missing key is not "no results".** With no ``BRAVE_API_KEY`` the factory
returns the null adapter, whose ``enabled`` is ``False`` and whose
``unavailable_reason`` says why. ``POST /seeds/inspect`` puts that reason in its
``search`` block, and the rule for the UI is that ``available: false`` must be
rendered as "search is unavailable", never as an empty result list. Those mean
different things to the person reading them.

The provider call itself goes through :class:`synthsim.fetcher.GuardedFetcher`,
so every outbound request in this service that carries a URL through this layer
also carries the size cap, the timeouts and the connection log. It is not a
user-supplied URL, so the SSRF rules are not load-bearing here; routing it
through the guard anyway means there is one egress path to read, not two.

**The provider is not called when the answer is already cached.** Pass a
:class:`synthsim.knowledge.KnowledgeCache` to :func:`build_search` and the
adapter is wrapped so a repeat of the same normalised query inside the TTL is
served from ``knowledge_entries`` with no outbound request at all. That is the
answer to "we want to cache to the database so we can re-reference it before we
use the brave api key again", and it matters more here than it looks: the
reference engine searches **per agent turn**, so a 50 x 5 panel asks its six
distinct questions 250 times.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import quote

from . import config as config_module
from .extract import strip_markup
from .fetcher import JSON_CONTENT_TYPES, GuardedFetcher
from .interfaces import SearchResult

log = logging.getLogger(__name__)

BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"


class NullSearchAdapter:
    """Returns nothing, does nothing. The default."""

    def __init__(self, name: str = "null", *, unavailable_reason: str | None = None) -> None:
        self.name = name
        self.enabled = False
        self.unavailable_reason = unavailable_reason
        self.last_error: str | None = None

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        return []

    def health(self) -> dict:
        return {
            "ok": True,
            "adapter": self.name,
            "enabled": False,
            "unavailable_reason": self.unavailable_reason,
        }


class BraveSearchAdapter:
    """Brave Search API (``/res/v1/web/search``).

    The API key travels in the ``X-Subscription-Token`` header. It is never
    logged, never persisted on a run, and never included in an error message.
    """

    name = "brave"

    def __init__(
        self,
        api_key: str,
        *,
        fetcher: GuardedFetcher | None = None,
        endpoint: str = BRAVE_ENDPOINT,
        country: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.enabled = True
        self.unavailable_reason: str | None = None
        self.endpoint = endpoint
        self.country = country
        self.last_error: str | None = None
        self._fetcher = fetcher

    @property
    def fetcher(self) -> GuardedFetcher:
        # Its own fetcher, with the JSON types allowed and a JSON ``accept``.
        # The document fetcher's allowlist deliberately excludes JSON, and
        # loosening it there to accommodate an API call would be the wrong trade.
        #
        # The accept belongs to the fetcher rather than to ``extra_headers``:
        # passing it per call appends a second Accept header next to the guard's
        # HTML one, and a request offering HTML to the Brave API is answered with
        # 422. That was a live failure, not a hypothetical one.
        if self._fetcher is None:
            self._fetcher = GuardedFetcher(
                content_types=JSON_CONTENT_TYPES,
                max_bytes=1_000_000,
                total_timeout=15.0,
                accept="application/json",
            )
        return self._fetcher

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Run one query. Returns ``[]`` on any failure, with ``last_error`` set.

        An engine turn must not fail because a search provider is down: the
        panel's prompt is worth more than the search block, and the failure is
        reported through :meth:`health` and the inspect response rather than
        raised into the simulation.
        """
        query = (query or "").strip()
        if not query:
            return []
        count = max(1, min(int(limit or 5), 20))
        url = f"{self.endpoint}?q={quote(query)}&count={count}"
        if self.country:
            url += f"&country={quote(self.country)}"

        result = self.fetcher.fetch(
            url,
            # The accept is the fetcher's own (see :attr:`fetcher`). Only the
            # credential travels per call, which is what it is for.
            extra_headers={"x-subscription-token": self.api_key},
        )
        if not result.ok:
            self.last_error = result.reason
            log.warning(
                "search provider call failed",
                extra={"provider": self.name, "query": query, "reason": result.reason},
            )
            return []

        try:
            document = json.loads(result.body or b"{}")
        except ValueError as exc:
            self.last_error = f"the response was not JSON: {exc}"
            log.warning("search provider returned invalid JSON: %s", exc)
            return []

        parsed = self._parse(document, limit=count)
        # A later success clears the failure. Without this, health stayed
        # "ok: false" for the rest of the process after one timeout.
        self.last_error = None
        return parsed

    @staticmethod
    def _parse(document: object, *, limit: int) -> list[SearchResult]:
        """Map Brave's response onto the interface's :class:`SearchResult`.

        Every shape is checked. A 200 response that was a JSON array, or whose
        fields were not strings, used to raise out of here and into the engine:
        the method's caller relies on "returns [] on any failure".
        """
        results: list[SearchResult] = []
        if not isinstance(document, dict):
            return results
        web = document.get("web")
        if not isinstance(web, dict):
            return results
        entries = web.get("results")
        if not isinstance(entries, list):
            return results
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            title = (
                strip_markup(entry.get("title")).strip()
                if isinstance(entry.get("title"), str)
                else ""
            )
            url = entry.get("url") if isinstance(entry.get("url"), str) else None
            # The provider returns the snippet with the page's markup in it, so
            # it is stripped here rather than rendered. A result really did come
            # back as "<strong>Yerbaé&#x27;s boldly flavored".
            snippet = (
                strip_markup(entry.get("description"))
                if isinstance(entry.get("description"), str)
                else ""
            )
            extra = entry.get("extra_snippets")
            if not snippet and isinstance(extra, list) and extra:
                snippet = strip_markup(str(extra[0]))
            if not title and not snippet:
                continue
            results.append(
                SearchResult(
                    title=title or (url or "result"),
                    url=url,
                    snippet=snippet,
                    # Brave returns an ordering, not a score. The rank is
                    # reported as a descending number rather than invented
                    # relevance.
                    score=max(0.0, 1.0 - (index * 0.1)),
                )
            )
            if len(results) >= limit:
                break
        return results

    def health(self) -> dict:
        return {
            "ok": self.last_error is None,
            "adapter": self.name,
            "enabled": True,
            "endpoint": self.endpoint,
            "last_error": self.last_error,
        }


def search_available(
    settings: config_module.Settings, mode: str | None = None
) -> bool:
    """Whether a requested search mode can actually call a provider.

    ``off`` and ``null`` are deliberately not "available": a run that asks for
    them is not asking for search. ``brave`` and ``auto`` require a key. This
    is the check the API uses to refuse a request that would otherwise run with
    the null adapter and no indication that search never happened.
    """
    effective = (mode or getattr(settings, "search_mode", "off") or "off").lower()
    if effective in ("off", "null"):
        return False
    return bool(getattr(settings, "brave_api_key", None))


def build_search(
    settings: config_module.Settings,
    mode: str | None = None,
    *,
    fetcher: GuardedFetcher | None = None,
    cache: Any | None = None,
) -> Any:
    """Construct the search adapter for the configured mode.

    ``off``   search is not wired at all.
    ``null``  the null adapter is wired (same behaviour; exercises the code
                path that would otherwise call a real provider).
    ``brave`` Brave, and it requires an API key. Without one the null adapter
                is returned with a reason, because a provider that is asked for
                and cannot run is a fact the UI has to state.
    ``auto``  Brave when a key is set, the null adapter otherwise.

    ``cache`` is an optional :class:`synthsim.knowledge.KnowledgeCache`. Given
    one, the adapter is wrapped so that **an identical query inside the TTL makes
    no provider call at all**: the answer comes out of ``knowledge_entries``.
    Wrapping here rather than at each call site is what makes that a property of
    the system instead of a thing every caller has to remember.
    """
    adapter = _build_uncached(settings, mode, fetcher=fetcher)
    if cache is None:
        return adapter
    from .knowledge import CachedSearchAdapter

    return CachedSearchAdapter(adapter, cache)


def _build_uncached(
    settings: config_module.Settings,
    mode: str | None = None,
    *,
    fetcher: GuardedFetcher | None = None,
) -> NullSearchAdapter | BraveSearchAdapter:
    """The provider adapter itself, with no cache in front of it."""
    effective = (mode or getattr(settings, "search_mode", "off") or "off").lower()
    key = getattr(settings, "brave_api_key", None)

    if effective == "brave":
        if not key:
            return NullSearchAdapter(
                name="null",
                unavailable_reason=(
                    "SEARCH_MODE=brave but BRAVE_API_KEY is not set, so no "
                    "provider is configured"
                ),
            )
        return BraveSearchAdapter(key, fetcher=fetcher)

    if effective == "auto":
        if key:
            return BraveSearchAdapter(key, fetcher=fetcher)
        return NullSearchAdapter(
            name="null",
            unavailable_reason=(
                "SEARCH_MODE=auto found no provider API key (BRAVE_API_KEY is unset)"
            ),
        )

    return NullSearchAdapter(
        name=effective if effective in ("off", "null") else "null",
        unavailable_reason=f"search is switched off (SEARCH_MODE={effective})",
    )
