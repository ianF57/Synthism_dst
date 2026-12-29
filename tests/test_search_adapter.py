"""The search adapter: a real provider, and an honest absence of one.

Two things matter here and both are about not lying to the user:

* with no API key, search is **unavailable**, and the API says so with a reason.
  It must never return an empty list that reads as "nothing matched";
* with a key, the provider's response is mapped onto the interface honestly,
  including a provider failure being reported rather than raised into a
  simulation turn.

The Brave adapter is exercised against a fake transport rather than the live API:
a test that needs a paid key and a network is a test that gets skipped.
"""

from __future__ import annotations

import json

import pytest

from synthsim import config as config_module
from synthsim.fetcher import FetchResult
from synthsim.interfaces import SearchResult
from synthsim.search import BraveSearchAdapter, NullSearchAdapter, build_search

BRAVE_RESPONSE = {
    "web": {
        "results": [
            {
                "title": "GourmetGears grinder review",
                "url": "https://example.com/review",
                "description": "A hands-on review of the GourmetGears burr grinder.",
            },
            {
                "title": "Best burr grinders 2026",
                "url": "https://example.com/best",
                "description": "Our pick: the GourmetGears at 249 dollars.",
                "extra_snippets": ["Cheaper than the alternatives."],
            },
            {"url": "https://example.com/no-title", "description": "A titleless entry."},
            {"title": "", "url": "", "description": ""},
        ]
    }
}


class FakeFetcher:
    """Stands in for the guarded fetcher. Records what it was asked for."""

    def __init__(self, response: bytes | None = None, failure: str | None = None) -> None:
        self.response = response
        self.failure = failure
        self.calls: list[tuple[str, dict]] = []

    def fetch(self, url, *, content_types=None, extra_headers=None):
        self.calls.append((url, extra_headers or {}))
        if self.failure:
            return FetchResult(url=url, status="blocked", reason=self.failure, code="http_error")
        return FetchResult(
            url=url,
            status="ok",
            reason="fetched",
            http_status=200,
            content_type="application/json",
            body=self.response,
            final_url=url,
        )


@pytest.fixture
def settings():
    return config_module.get_settings()


# --------------------------------------------------------------------------- #
# No key: unavailable, and said so
# --------------------------------------------------------------------------- #


def test_the_null_adapter_is_still_the_default(settings):
    adapter = build_search(settings, "null")
    assert isinstance(adapter, NullSearchAdapter)
    assert adapter.enabled is False
    assert adapter.search("anything") == []
    health = adapter.health()
    assert health["ok"] is True
    assert health["enabled"] is False


def test_brave_without_a_key_is_unavailable_not_empty(settings, monkeypatch):
    monkeypatch.setattr(settings, "brave_api_key", None)
    adapter = build_search(settings, "brave")
    assert adapter.enabled is False
    assert adapter.search("anything") == []
    # The reason is the point: a caller can tell "cannot search" from "no hits".
    assert "BRAVE_API_KEY" in (adapter.unavailable_reason or "")


def test_auto_without_a_key_is_unavailable(settings, monkeypatch):
    monkeypatch.setattr(settings, "brave_api_key", None)
    adapter = build_search(settings, "auto")
    assert adapter.enabled is False
    assert "no provider" in (adapter.unavailable_reason or "")


def test_off_says_it_is_switched_off(settings):
    adapter = build_search(settings, "off")
    assert adapter.enabled is False
    assert "switched off" in (adapter.unavailable_reason or "")


def test_auto_with_a_key_selects_brave(settings, monkeypatch):
    monkeypatch.setattr(settings, "brave_api_key", "test-key")
    adapter = build_search(settings, "auto", fetcher=FakeFetcher())
    assert isinstance(adapter, BraveSearchAdapter)
    assert adapter.enabled is True
    assert adapter.unavailable_reason is None


def test_config_reports_whether_search_is_available(settings, monkeypatch):
    monkeypatch.setattr(settings, "brave_api_key", "test-key")
    monkeypatch.setattr(settings, "search_mode", "auto")
    assert config_module.search_is_available(settings) is True
    assert config_module.redacted(settings)["search_available"] is True
    monkeypatch.setattr(settings, "brave_api_key", None)
    assert config_module.search_is_available(settings) is False


# --------------------------------------------------------------------------- #
# With a key: the provider is used, and its answer is mapped
# --------------------------------------------------------------------------- #


def test_brave_results_are_mapped_onto_the_interface():
    fetcher = FakeFetcher(response=json.dumps(BRAVE_RESPONSE).encode())
    adapter = BraveSearchAdapter("secret-key", fetcher=fetcher)

    results = adapter.search("burr grinder", limit=5)

    assert all(isinstance(r, SearchResult) for r in results)
    assert results[0].title == "GourmetGears grinder review"
    assert results[0].url == "https://example.com/review"
    assert "hands-on review" in results[0].snippet
    # Entries with nothing usable are dropped, not returned empty.
    assert len(results) == 3
    # Rank order is reported as a descending number, not invented relevance.
    assert results[0].score > results[1].score
    assert results[-1].score >= 0.0


def test_the_api_key_travels_in_the_header_and_never_in_the_url():
    fetcher = FakeFetcher(response=json.dumps(BRAVE_RESPONSE).encode())
    adapter = BraveSearchAdapter("secret-key", fetcher=fetcher)
    adapter.search("burr grinder", limit=3)

    url, headers = fetcher.calls[0]
    assert "secret-key" not in url, "the API key must not appear in a URL or a log line"
    assert headers["x-subscription-token"] == "secret-key"
    assert "q=burr%20grinder" in url
    assert "count=3" in url


def test_the_result_limit_is_applied_and_bounded():
    fetcher = FakeFetcher(response=json.dumps(BRAVE_RESPONSE).encode())
    adapter = BraveSearchAdapter("k", fetcher=fetcher)
    assert len(adapter.search("x", limit=1)) == 1
    adapter.search("x", limit=9999)
    assert "count=20" in fetcher.calls[-1][0]


def test_an_empty_query_makes_no_call():
    fetcher = FakeFetcher(response=b"{}")
    adapter = BraveSearchAdapter("k", fetcher=fetcher)
    assert adapter.search("   ") == []
    assert fetcher.calls == []


def test_a_provider_failure_is_reported_not_raised():
    fetcher = FakeFetcher(failure="refused: the endpoint answered HTTP 429")
    adapter = BraveSearchAdapter("k", fetcher=fetcher)
    assert adapter.search("burr grinder") == []
    assert "429" in (adapter.last_error or "")
    assert adapter.health()["ok"] is False


def test_a_non_json_response_is_reported_not_raised():
    fetcher = FakeFetcher(response=b"<html>rate limited</html>")
    adapter = BraveSearchAdapter("k", fetcher=fetcher)
    assert adapter.search("x") == []
    assert "not JSON" in (adapter.last_error or "")


def test_an_empty_result_set_is_a_real_answer():
    """Unlike a missing key, an empty set here *is* "nothing matched"."""
    fetcher = FakeFetcher(response=b'{"web": {"results": []}}')
    adapter = BraveSearchAdapter("k", fetcher=fetcher)
    assert adapter.search("obscure query") == []
    assert adapter.last_error is None
    assert adapter.health()["ok"] is True


# --------------------------------------------------------------------------- #
# Through the gatherer: search results become sources
# --------------------------------------------------------------------------- #


def test_search_results_become_sources_with_a_reason(monkeypatch, settings):
    from synthsim.sources import SourceGatherer

    fetcher = FakeFetcher(response=json.dumps(BRAVE_RESPONSE).encode())
    adapter = BraveSearchAdapter("k", fetcher=fetcher)
    gatherer = SourceGatherer(settings, search=adapter)

    sources = gatherer.plan({"texts": ["a brief"]}, search_query="burr grinder")

    assert [s.kind for s in sources] == ["text", "search_result", "search_result", "search_result"]
    result = sources[1]
    assert result.origin == "search"
    assert result.status == "ok"
    assert result.id.startswith("srch_")
    assert "brave" in result.reason
    assert "burr grinder" in result.reason
    # The snippet is labelled as the provider's, not the page's: the panel must
    # not be told it has read a page it has only seen a description of.
    assert "the snippet is the provider's" in result.reason
    assert result.default_enabled() is True


def test_a_search_result_id_is_stable_so_a_toggle_can_match_it(monkeypatch, settings):
    from synthsim.sources import SourceGatherer

    fetch = lambda: FakeFetcher(response=json.dumps(BRAVE_RESPONSE).encode())  # noqa: E731
    first = SourceGatherer(
        settings, search=BraveSearchAdapter("k", fetcher=fetch())
    ).plan({}, search_query="burr grinder")
    second = SourceGatherer(
        settings, search=BraveSearchAdapter("k", fetcher=fetch())
    ).plan({}, search_query="burr grinder")
    assert [s.id for s in first] == [s.id for s in second]


def test_with_no_provider_the_query_produces_no_sources_and_a_warning(settings):
    from synthsim.sources import SourceGatherer

    gatherer = SourceGatherer(settings, search=NullSearchAdapter(name="null"))
    sources, warnings = gatherer.inspect({"texts": ["a brief"]}, search_query="burr grinder")
    assert [s.kind for s in sources] == ["text"]
    assert any("search is unavailable" in w for w in warnings)
    status = gatherer.search_status(["burr grinder"])
    assert status["available"] is False
    assert status["queries"] == ["burr grinder"]
    assert "unavailable" in status["note"]


# --------------------------------------------------------------------------- #
# The headers the request actually carries
# --------------------------------------------------------------------------- #


def test_the_search_client_asks_for_json_and_sends_exactly_one_accept():
    """Regression: the Brave API answers 422 when it is offered HTML.

    The adapter used to pass ``accept: application/json`` through
    ``extra_headers``, which appended it *after* the guard's own
    ``accept: text/html,...``. A live call returned 422 every time, and the
    cause was two Accept headers with HTML first. The accept is now the
    fetcher's own, and this asserts there is exactly one.
    """
    from synthsim.fetcher import DEFAULT_ACCEPT, GuardedFetcher

    document = GuardedFetcher()
    assert document.accept == DEFAULT_ACCEPT
    assert [h for h in document.request_headers() if h[0] == b"accept"] == [
        (b"accept", DEFAULT_ACCEPT.encode())
    ]

    adapter = BraveSearchAdapter("k")
    search_fetcher = adapter.fetcher
    accepts = [h for h in search_fetcher.request_headers(
        {"x-subscription-token": "k"}
    ) if h[0] == b"accept"]
    assert accepts == [(b"accept", b"application/json")]
    assert search_fetcher.accept == "application/json"


def test_extra_headers_cannot_override_a_header_the_guard_owns():
    from synthsim.fetcher import GuardedFetcher

    with pytest.raises(ValueError):
        GuardedFetcher().request_headers({"accept": "text/html"})


def test_a_header_value_with_a_newline_is_refused_at_construction():
    from synthsim.fetcher import GuardedFetcher

    with pytest.raises(ValueError):
        GuardedFetcher(accept="application/json\r\nx-evil: 1")
