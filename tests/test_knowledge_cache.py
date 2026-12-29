"""The reusable knowledge cache: one key per question, and nothing stale served.

The brief's rule is "cache to the database so we can re-reference it before we
use the brave api key again". That only works if the same question produces the
same key, so the normalisation tests come first: a cache that misses on casing
and word order grows forever and is never reused, which is the opposite of the
point.

The rest is the read-through contract:

* a repeat inside the TTL makes **no provider call at all**, asserted by counting
  calls rather than by inspecting a flag;
* an expired entry is **not served**, it is re-fetched and replaced;
* an empty answer is not cached, because a rate-limited provider answers with
  nothing and caching that poisons the key for the whole TTL;
* nothing identifying is stored, checked by planting a name and a telephone
  number and asserting neither survives.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from synthsim import config as config_module
from synthsim.fetcher import FetchResult
from synthsim.interfaces import SearchResult
from synthsim.knowledge import (
    CachedSearchAdapter,
    IdentifyingDataError,
    KnowledgeCache,
    assert_no_identifiers,
    cache_key,
    find_identifiers,
    normalise,
    page_cache_key,
    purge_expired,
    scrub_identifiers,
    search_cache_key,
    stats,
)
from synthsim.models import (
    KNOWLEDGE_PAGE_EXTRACT,
    KNOWLEDGE_SEARCH_RESULT_SET,
    KnowledgeEntry,
)

BRAVE_RESPONSE = {
    "web": {
        "results": [
            {
                "title": "Plumber in Cape Town",
                "url": "https://example.com/plumber",
                "description": "Same day callouts across the southern suburbs.",
            },
            {
                "title": "Trade directory",
                "url": "https://example.com/directory",
                "description": "Find a registered plumber near you.",
            },
        ]
    }
}


class CountingSearch:
    """A provider adapter that counts how many times it was asked."""

    name = "brave"
    enabled = True
    unavailable_reason = None

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.calls: list[str] = []
        self.results = results if results is not None else [
            SearchResult(title="Plumber in Cape Town", url="https://x/1", snippet="same day callouts"),
            SearchResult(title="Trade directory", url="https://x/2", snippet="find a plumber"),
        ]

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        self.calls.append(query)
        return list(self.results)[:limit]

    def health(self) -> dict:
        return {"ok": True, "adapter": self.name}


class FakeFetcher:
    """Stands in for the guarded fetcher. Records what it was asked for."""

    def __init__(self, body: bytes | None = None, content_type: str = "text/html") -> None:
        self.body = body if body is not None else (
            b"<html><head><title>Cape Town plumbing</title></head>"
            b"<body><p>A registered plumber in Cape Town. Callouts 24/7.</p></body></html>"
        )
        self.content_type = content_type
        self.calls: list[str] = []

    def fetch(self, url, *, content_types=None, extra_headers=None):  # noqa: ANN001
        self.calls.append(url)
        return FetchResult(
            url=url,
            status="ok",
            reason="fetched",
            http_status=200,
            content_type=self.content_type,
            body=self.body,
            final_url=url,
        )

    def probe(self, url):  # noqa: ANN001
        return "ok", f"resolves to a public address {url}", None


@pytest.fixture
def cache(session, settings):
    return KnowledgeCache(settings, session=session, run_id="run_test")


# --------------------------------------------------------------------------- #
# The key
# --------------------------------------------------------------------------- #


def test_three_phrasings_of_one_query_produce_one_cache_key():
    phrasings = [
        "Plumbing in Cape Town",
        "plumbing cape town",
        "Cape Town plumbing",
    ]
    keys = {cache_key("search_result_set", "brave", p) for p in phrasings}
    assert len(keys) == 1, (
        "equivalent requests must collide, or the cache grows without ever "
        f"being reused: {keys}"
    )
    assert normalise(phrasings[0]) == normalise(phrasings[1]) == normalise(phrasings[2])


def test_two_genuinely_different_queries_do_not_collide():
    a = cache_key("search_result_set", "brave", "plumbing in Cape Town")
    b = cache_key("search_result_set", "brave", "electrical in Cape Town")
    c = cache_key("search_result_set", "brave", "plumbing in Johannesburg")
    assert len({a, b, c}) == 3


def test_the_kind_is_part_of_the_key():
    """One subject, two kinds of answer: they are not the same cached thing."""
    assert cache_key("search_result_set", "plumbing") != cache_key("context_synthesis", "plumbing")


def test_case_punctuation_and_word_order_are_all_normalised():
    assert normalise("  Plumbing,   Cape-Town!  ") == normalise("cape town plumbing")
    assert normalise("PLUMBING") == normalise("plumbing")


def test_stemming_is_deliberately_not_applied():
    """A wrong merge is worse than a miss: it answers a question nobody asked."""
    assert normalise("plumber") != normalise("plumbing")


def test_the_result_count_is_part_of_the_search_key():
    """Three results and ten results are different answers."""
    assert search_cache_key("brave", "plumbing", 3) != search_cache_key("brave", "plumbing", 10)


def test_a_stopword_only_query_still_produces_a_key():
    """The empty key would be shared by every such query. It must not happen."""
    assert normalise("the of a") != ""
    assert normalise("") == ""


# --------------------------------------------------------------------------- #
# Read-through, and the call that is not made
# --------------------------------------------------------------------------- #


def test_a_repeat_search_makes_no_provider_call(cache):
    provider = CountingSearch()
    adapter = CachedSearchAdapter(provider, cache)

    first = adapter.search("Plumbing in Cape Town", limit=5)
    assert provider.calls == ["Plumbing in Cape Town"], "the first search must hit the provider"
    assert adapter.last_hit is False

    second = adapter.search("plumbing cape town", limit=5)
    assert provider.calls == ["Plumbing in Cape Town"], (
        "the second, identically-meaning search must make no provider call at all"
    )
    assert adapter.last_hit is True
    assert [r.url for r in second] == [r.url for r in first]


def test_the_first_search_stored_an_entry(cache, session):
    adapter = CachedSearchAdapter(CountingSearch(), cache)
    adapter.search("Plumbing in Cape Town", limit=5)
    session.commit()

    row = session.execute(select(KnowledgeEntry)).scalar_one()
    assert row.kind == KNOWLEDGE_SEARCH_RESULT_SET
    assert row.source == "brave"
    assert row.cache_key == search_cache_key("brave", "Plumbing in Cape Town", 5)
    assert row.scope["normalised_query"] == "cape plumbing town"
    assert row.expires_at > datetime.now(timezone.utc)
    assert row.hit_count == 0
    assert len(row.content["results"]) == 2


def test_a_hit_is_counted_so_the_saving_is_visible(cache, session):
    adapter = CachedSearchAdapter(CountingSearch(), cache)
    adapter.search("plumbing cape town", limit=5)
    session.commit()
    adapter.search("plumbing cape town", limit=5)
    adapter.search("Cape Town plumbing", limit=5)
    session.commit()

    row = session.execute(select(KnowledgeEntry)).scalar_one()
    assert row.hit_count == 2
    assert row.last_hit_at is not None


def test_a_provider_that_answers_with_nothing_is_not_cached(cache, session):
    """A rate-limited provider returns no results. Caching that poisons the key."""
    provider = CountingSearch(results=[])
    adapter = CachedSearchAdapter(provider, cache)
    assert adapter.search("plumbing cape town", limit=5) == []
    assert adapter.search("plumbing cape town", limit=5) == []
    session.commit()

    assert provider.calls == ["plumbing cape town", "plumbing cape town"]
    assert session.execute(select(KnowledgeEntry)).scalars().all() == []


def test_an_unconfigured_provider_is_never_cached_as_an_empty_answer(cache, session):
    from synthsim.search import NullSearchAdapter

    adapter = CachedSearchAdapter(NullSearchAdapter(name="null"), cache)
    assert adapter.enabled is False
    assert adapter.search("plumbing cape town") == []
    session.commit()
    assert session.execute(select(KnowledgeEntry)).scalars().all() == []


def test_the_wrapper_reports_the_wrapped_adapter_honestly():
    """"Search is unavailable" must not become "an empty result list"."""
    from synthsim.search import NullSearchAdapter

    inner = NullSearchAdapter(name="null", unavailable_reason="no key configured")
    adapter = CachedSearchAdapter(inner, KnowledgeCache(config_module.get_settings()))
    assert adapter.name == "null"
    assert adapter.enabled is False
    assert adapter.unavailable_reason == "no key configured"
    assert adapter.health()["cache"]["enabled"] is True


# --------------------------------------------------------------------------- #
# Expiry. Not optional.
# --------------------------------------------------------------------------- #


def test_an_expired_entry_is_not_served_and_is_refetched(cache, session):
    provider = CountingSearch()
    adapter = CachedSearchAdapter(provider, cache)
    adapter.search("plumbing cape town", limit=5)
    session.commit()

    # Age the entry past its TTL rather than travelling in time.
    row = session.execute(select(KnowledgeEntry)).scalar_one()
    row.content = {"query": "old", "results": [{"title": "stale", "url": None, "snippet": "", "score": 0.0}]}
    row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    session.commit()

    again = adapter.search("plumbing cape town", limit=5)
    assert provider.calls == ["plumbing cape town", "plumbing cape town"], (
        "an expired entry must be re-fetched, not served"
    )
    assert [r.title for r in again] == ["Plumber in Cape Town", "Trade directory"]
    assert again[0].title != "stale"

    session.expire_all()
    row = session.execute(select(KnowledgeEntry)).scalar_one()
    assert row.content["results"][0]["title"] == "Plumber in Cape Town"
    assert row.expires_at > datetime.now(timezone.utc), "the replacement is fresh again"


def test_expired_entries_are_reported_and_can_be_purged(cache, session):
    adapter = CachedSearchAdapter(CountingSearch(), cache)
    adapter.search("plumbing cape town", limit=5)
    adapter.search("electrical cape town", limit=5)
    session.commit()

    fresh = stats(session)
    assert fresh["entries"] == 2
    assert fresh["expired"] == 0
    assert fresh["by_kind"][KNOWLEDGE_SEARCH_RESULT_SET]["entries"] == 2

    for row in session.execute(select(KnowledgeEntry)).scalars():
        row.expires_at = datetime.now(timezone.utc) - timedelta(days=1)
    session.commit()

    stale = stats(session)
    assert stale["expired"] == 2, "an operator must be able to see what is stale"
    assert stale["fresh"] == 0

    assert purge_expired(session) == 2
    session.commit()
    assert stats(session)["entries"] == 0


def test_purging_leaves_fresh_entries_alone(cache, session):
    adapter = CachedSearchAdapter(CountingSearch(), cache)
    adapter.search("plumbing cape town", limit=5)
    adapter.search("electrical cape town", limit=5)
    session.commit()

    rows = list(session.execute(select(KnowledgeEntry)).scalars())
    rows[0].expires_at = datetime.now(timezone.utc) - timedelta(days=1)
    session.commit()

    assert purge_expired(session) == 1
    session.commit()
    assert stats(session)["entries"] == 1


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #


def _page_source(url: str = "https://example.com/plumbing"):
    from synthsim.sources import Source

    return Source(
        id="page_1",
        kind="web_page",
        label="a plumbing site",
        status="planned",
        url=url,
        reason="planned",
    )


def test_a_page_is_fetched_once_and_served_from_the_cache_afterwards(session, settings):
    from synthsim.sources import SourceGatherer

    fetcher = FakeFetcher()
    url = "https://example.com/plumbing"

    first = SourceGatherer(settings, fetcher=fetcher, session=session).hydrate_source(_page_source(url))
    session.commit()
    assert fetcher.calls == [url]
    assert first.status == "ok"
    assert "Cape Town" in (first.text or "")
    assert "fetched the page" in first.reason

    second = SourceGatherer(settings, fetcher=fetcher, session=session).hydrate_source(_page_source(url))
    session.commit()
    assert fetcher.calls == [url], "the second run must not fetch the page again"
    assert second.status == "ok"
    assert "served from the knowledge cache" in second.reason
    assert "Nothing was requested this time" in second.reason
    assert second.text == first.text


def test_the_review_path_does_not_bank_a_page(session, settings):
    """``/seeds/inspect`` shows a page; it does not keep it for later runs."""
    from synthsim.sources import SourceGatherer

    fetcher = FakeFetcher()
    url = "https://example.com/plumbing"
    gatherer = SourceGatherer(settings, fetcher=fetcher, session=session)
    gatherer.inspect({"urls": [url]}, fetch=True)
    session.commit()

    assert fetcher.calls == [url]
    assert session.execute(select(KnowledgeEntry)).scalars().all() == [], (
        "the review is a preview: a page the user may switch off is not cached"
    )


def test_a_cached_page_is_keyed_on_its_exact_url():
    """Page keys are exact, not search-normalised.

    Casefolding, stopword removal and token sorting are right for a question
    and wrong for a URL: they made `/a` and `/or` share a key, as they did for
    `/a/b` and `/b/a`, and served one page's extract as another's.
    """
    assert page_cache_key("https://Example.com/Plumbing/") != page_cache_key(
        "https://example.com/plumbing"
    )
    assert page_cache_key("https://example.com/a") != page_cache_key(
        "https://example.com/or"
    )
    assert page_cache_key("https://example.com/a/b") != page_cache_key(
        "https://example.com/b/a"
    )
    assert page_cache_key("https://example.com/a") != page_cache_key(
        "https://example.com/b"
    )


# --------------------------------------------------------------------------- #
# Nothing identifying is stored
# --------------------------------------------------------------------------- #

PLANTED_PAGE = (
    "<html><head><title>Riaan's Plumbing</title></head><body>"
    "<p>Ask for John Smith or call Mr Thabo Nkosi on +27 82 123 4567. "
    "Email john.smith@example.com for a quote.</p>"
    "<p>Registered plumber in Cape Town, 24/7 callouts, R450 000 a year turnover.</p>"
    "</body></html>"
)


def test_a_planted_name_and_phone_number_never_reach_the_cache(session, settings):
    from synthsim.sources import SourceGatherer

    url = "https://example.com/contact"
    fetcher = FakeFetcher(body=PLANTED_PAGE.encode())
    source = SourceGatherer(settings, fetcher=fetcher, session=session).hydrate_source(
        _page_source(url)
    )
    session.commit()

    row = session.execute(select(KnowledgeEntry)).scalar_one()
    stored = json.dumps(row.content)
    for needle in ("John Smith", "Thabo Nkosi", "123 4567", "john.smith@example.com", "82 123"):
        assert needle not in stored, f"{needle!r} was stored in a knowledge entry"
    # The material that is not identifying survives, so the trade-off is visible:
    # the page is still useful, and the reader can see what was removed.
    assert "Cape Town" in stored
    assert "[redacted]" in stored


def test_the_scrubber_catches_what_it_claims_to_and_leaves_the_rest(  ):
    planted = "Ask for John Smith, or ring Mr Thabo Nkosi on +27 82 123 4567 (john@example.com)"
    found = find_identifiers(planted)
    assert "John Smith" in found
    assert "Mr Thabo Nkosi" in found
    assert "+27 82 123 4567" in found
    assert "john@example.com" in found

    cleaned = scrub_identifiers(planted)
    assert "Smith" not in cleaned and "Nkosi" not in cleaned
    assert "4567" not in cleaned and "example.com" not in cleaned

    # And it does not destroy the material the persona library is made of.
    for innocent in (
        "A registered plumber in Cape Town bills R450 000 a year",
        "Call Cape Town Plumbers for a 24/7 callout",
        "A tool called ProPipe is common on these vans",
    ):
        assert find_identifiers(innocent) == [], innocent
        assert scrub_identifiers(innocent) == innocent


def test_the_identifier_check_can_actually_fail():
    """An assertion that cannot fail is worse than none, so this one is probed."""
    assert_no_identifiers({"note": "a quiet week"})
    with pytest.raises(IdentifyingDataError):
        assert_no_identifiers({"note": "speak to Sarah about the quote"})
    with pytest.raises(IdentifyingDataError):
        assert_no_identifiers({"note": "ring 021 555 1234"})


def test_the_store_check_is_reachable(monkeypatch, cache):
    """The check inside ``store`` is not decoration.

    Every string is scrubbed on the way in, so in normal operation the check
    after it has nothing to find. That is exactly the kind of assertion that
    quietly stops meaning anything, so this test disables the scrubber and
    asserts the check fires: it is what stands between a future edit that drops
    a pattern from :func:`scrub_identifiers` and the database.
    """
    monkeypatch.setattr("synthsim.knowledge.scrub_payload", lambda value: value)
    with pytest.raises(IdentifyingDataError):
        cache.store(
            KNOWLEDGE_PAGE_EXTRACT,
            page_cache_key("https://example.com/contact"),
            content={"text": "ask for John Smith about the quote"},
            source="user_supplied",
        )


def test_a_stored_page_carries_no_identifying_data(cache):
    entry = cache.store(
        KNOWLEDGE_PAGE_EXTRACT,
        page_cache_key("https://example.com/contact"),
        content={"text": "call 021 555 1234 and ask for John Smith"},
        source="user_supplied",
    )
    assert entry is not None
    stored = json.dumps(entry.content)
    assert "John Smith" not in stored
    assert "021 555 1234" not in stored


# --------------------------------------------------------------------------- #
# A cache must never break the caller
# --------------------------------------------------------------------------- #


def test_a_cache_write_failure_is_logged_and_swallowed(session, settings, caplog):
    cache = KnowledgeCache(settings, session=session)

    def _boom(*args, **kwargs):
        from sqlalchemy.exc import OperationalError

        raise OperationalError("insert", {}, Exception("database is locked"))

    session.execute = _boom  # type: ignore[method-assign]
    assert cache.store(
        KNOWLEDGE_SEARCH_RESULT_SET, "v1:test", content={"results": []}, source="llm"
    ) is None
    assert "not cached" in caplog.text


def test_a_cache_read_failure_is_a_miss_not_an_error(session, settings):
    cache = KnowledgeCache(settings, session=session)

    def _boom(*args, **kwargs):
        from sqlalchemy.exc import OperationalError

        raise OperationalError("select", {}, Exception("database is locked"))

    session.execute = _boom  # type: ignore[method-assign]
    assert cache.get(KNOWLEDGE_SEARCH_RESULT_SET, "v1:test") is None
    value, hit = cache.read_through(
        KNOWLEDGE_SEARCH_RESULT_SET,
        "v1:test",
        lambda: {"ok": True},
        source="llm",
    )
    assert value == {"ok": True} and hit is False


def test_the_cache_can_be_switched_off(session, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_CACHE_ENABLED", "false")
    config_module.reset_settings_cache()
    try:
        settings = config_module.get_settings()
        cache = KnowledgeCache(settings, session=session)
        assert cache.enabled is False
        provider = CountingSearch()
        adapter = CachedSearchAdapter(provider, cache)
        adapter.search("plumbing cape town", limit=5)
        adapter.search("plumbing cape town", limit=5)
        assert len(provider.calls) == 2, "with the cache off, every search is a provider call"
        session.commit()
        assert session.execute(select(KnowledgeEntry)).scalars().all() == []
    finally:
        config_module.reset_settings_cache()


def test_the_provider_key_never_reaches_a_cache_entry_or_a_log(caplog, cache, session):
    """The Brave key must stay in the request header.

    A cached entry is a copy of an answer that lives on in the database, so this
    is one more place the key could leak from. It travels in
    ``X-Subscription-Token`` only, and the guard never logs request headers.
    """
    import logging

    from synthsim.search import BraveSearchAdapter

    fetch = FakeFetcher(body=json.dumps(BRAVE_RESPONSE).encode(), content_type="application/json")
    adapter = CachedSearchAdapter(BraveSearchAdapter("the-secret-key", fetcher=fetch), cache)
    with caplog.at_level(logging.DEBUG):
        results = adapter.search("plumbing cape town", limit=5)
    session.commit()

    assert results, "the search must have produced results"
    assert fetch.calls == ["https://api.search.brave.com/res/v1/web/search?q=plumbing%20cape%20town&count=5"]
    assert "the-secret-key" not in "".join(fetch.calls)
    assert "the-secret-key" not in caplog.text
    row = session.execute(select(KnowledgeEntry)).scalar_one()
    assert "the-secret-key" not in json.dumps(row.content)
    assert "the-secret-key" not in json.dumps(row.scope)
    assert "the-secret-key" not in json.dumps(row.source_urls)
