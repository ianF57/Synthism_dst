"""SeedIngestor, plus the rule that replaced "seed URLs are stored, never fetched".

The rule this file used to encode was absolute: no code path may retrieve a
user-supplied seed URL, and the test proved it by making ``httpx`` explode and
ingesting a URL anyway. The product now fetches those URLs, because that is what
the feature is, so the rule has been replaced by a narrower one that this file
encodes instead:

* **Recording a URL fetches nothing.** Ingest and plan make no network call, and
  the tests below still prove it by making every HTTP entry point explode.
* **Every outbound fetch goes through the guard**, ``synthsim.fetcher``, which
  refuses non-http schemes and every non-public address and re-validates each
  redirect hop. That is asserted structurally, by parsing the AST of every module
  and checking that only a named few import a network client at all, and
  behaviourally in ``tests/test_fetch_guard.py``.
* **Nothing is fetched that the user has not seen and enabled.** Asserted in
  ``tests/test_run_sources.py``: a disabled source is never fetched and never
  reaches the engine.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from synthsim.ingest import IngestError, SeedIngestor, summarize_seeds

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src" / "synthsim"

#: Modules allowed to import something that can open a socket. Two LLM clients
#: and the guard. Anything else appearing here is the bug this test exists for.
NETWORK_CAPABLE_MODULES = {
    "fetcher.py",  # the guarded fetcher: httpcore + socket, on purpose
    "llm/ollama.py",
    "llm/openai_compat.py",
    "llm/opencode.py",
    # The validation post-back a payment provider's notification is confirmed
    # with. It is here because it is an outbound HTTP call, not because rule 7
    # applies to it: its URL is a constant from PayFast's documentation, selected
    # by configuration mode, and no part of it comes from a request or a payload,
    # so there is no address to resolve and guard. Adding a name to this set is
    # how the rule is extended rather than broken, and the reasoning is stated in
    # the module itself.
    "payment_http.py",
}

#: Roots that mean "this module can reach the network itself".
#:
#: ``urllib`` is deliberately absent: ``urllib.parse`` cannot open a socket and
#: is used for URL parsing in three modules. ``urllib.request`` is listed in full
#: instead, because that one can.
NETWORK_ROOTS = {
    "httpx",
    "requests",
    "urllib3",
    "httpcore",
    "socket",
    "aiohttp",
    "http",
}
NETWORK_MODULES = {"urllib.request", "urllib.error", "http.client", "ftplib", "smtplib"}


@pytest.fixture
def ingestor():
    return SeedIngestor()


def _network_imports(path: Path) -> set[str]:
    """Network-capable imports of one module, read from its AST.

    Parsed rather than grepped so that a module name in a docstring or a comment
    cannot produce a false pass or a false failure.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return {
        name
        for name in imported
        if name in NETWORK_MODULES or name.split(".")[0] in NETWORK_ROOTS
    }


def test_text_seed(ingestor):
    item = ingestor.from_text("  a new coffee subscription  ", label="brief")
    assert item.kind == "text"
    assert item.text == "a new coffee subscription"
    assert item.label == "brief"
    assert item.id.startswith("txt_")


def test_text_seed_must_not_be_empty(ingestor):
    with pytest.raises(IngestError):
        ingestor.from_text("   ")


def test_product_sheet_seed(ingestor):
    sheet = {"name": "Roast Club", "price_usd": 12.0, "cadence_days": 14, "trail": True}
    item = ingestor.from_product_sheet(sheet)
    assert item.kind == "product_sheet"
    assert item.structured == sheet
    assert item.label == "Roast Club"


def test_product_sheet_rejects_unsupported_types(ingestor):
    with pytest.raises(IngestError):
        ingestor.from_product_sheet({"name": "x", "bad": object()})


def test_product_sheet_requires_fields(ingestor):
    with pytest.raises(IngestError):
        ingestor.from_product_sheet({})


def test_url_seed_is_recorded_and_not_fetched(ingestor, monkeypatch):
    """Recording a URL still touches no network client.

    This is the half of the old guarantee that survives, and it is the half that
    matters at this point in the flow: the fetch belongs to the worker, after the
    user has been shown the source and enabled it.
    """
    def _explode(*args, **kwargs):
        raise AssertionError("the ingest path attempted network I/O")

    import httpcore
    import httpx

    monkeypatch.setattr(httpx, "get", _explode)
    monkeypatch.setattr(httpx, "post", _explode)
    monkeypatch.setattr(httpx, "request", _explode)
    monkeypatch.setattr(httpx.Client, "request", _explode)
    monkeypatch.setattr(httpcore, "ConnectionPool", _explode)

    item = ingestor.from_url("https://example.com/listing/123", label="competing listing")

    assert item.kind == "url"
    assert item.url == "https://example.com/listing/123"
    assert item.structured["fetched"] is False
    assert item.structured["fetch_policy"] == "guarded_fetch_on_enable"
    # No content was retrieved, because nothing was retrieved at all.
    assert item.text is None
    assert item.status == "planned"


def test_the_url_fetch_policy_is_named_in_the_record(ingestor):
    """A stored source says which policy will apply to it, not merely that it is
    unfetched: "stored_only" and "guarded_fetch_on_enable" are different promises."""
    item = ingestor.from_url("https://example.com/x")
    assert item.structured["fetch_policy"] == "guarded_fetch_on_enable"
    assert "guard" in item.reason or "fetcher" in item.reason


def test_the_ingest_path_imports_no_network_client():
    """Structural: only the guard (and the two LLM clients) may reach the network.

    Enumerated over the whole package rather than one module, because the mistake
    this catches is a *new* module that quietly grows its own HTTP call: a source
    fetched outside the guard is a source fetched without the address checks.
    """
    offenders: dict[str, set[str]] = {}
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        relative = path.relative_to(SOURCE_ROOT).as_posix()
        if relative in NETWORK_CAPABLE_MODULES:
            continue
        bad = _network_imports(path)
        if bad:
            offenders[relative] = bad
    assert not offenders, (
        "these modules import a network client directly; every outbound request "
        f"must go through synthsim.fetcher: {offenders}"
    )


def test_the_source_layer_goes_through_the_guard():
    """The module that fetches a user-supplied URL must import the guard.

    ``sources.py`` is the only module that hydrates a source, so it is the one
    that has to import the guard; ``extract.py`` is pure parsing and must not
    fetch at all, which the test above already enforces.
    """
    tree = ast.parse(
        (SOURCE_ROOT / "sources.py").read_text(encoding="utf-8"), filename="sources.py"
    )
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert any("fetcher" in module for module in imported), (
        "sources.py fetches user-supplied URLs but does not import the guard"
    )
    # And the guard's own protections are present, not merely imported.
    fetcher_source = (SOURCE_ROOT / "fetcher.py").read_text(encoding="utf-8")
    for required in ("address_refusal", "PinnedNetworkBackend", "resolve_and_validate"):
        assert required in fetcher_source, f"fetcher.py lost {required}"


def test_url_requires_http_scheme(ingestor):
    with pytest.raises(IngestError):
        ingestor.from_url("ftp://example.com/x")
    with pytest.raises(IngestError):
        ingestor.from_url("")


def test_urls_can_be_disabled():
    strict = SeedIngestor(allow_urls=False)
    with pytest.raises(IngestError):
        strict.from_url("https://example.com")


def test_ingest_mixed_payload_dedupes_and_orders(ingestor):
    payload = {
        "texts": ["brief one", {"text": "brief one", "label": "dup"}, "brief two"],
        "product_sheets": [{"name": "A", "price": 1}],
        "urls": ["https://example.com/a", {"url": "https://example.com/a"}],
    }
    items = ingestor.ingest(payload)
    ids = [i.id for i in items]
    assert len(ids) == len(set(ids)), "duplicates must be collapsed"
    assert len(items) == 4  # text one (deduped), text two, sheet, url

    counts = summarize_seeds(items)
    assert counts == {"text": 2, "product_sheet": 1, "url": 1}


def test_ingest_empty_payload_raises(ingestor):
    with pytest.raises(IngestError):
        ingestor.ingest({})
    with pytest.raises(IngestError):
        ingestor.ingest({"texts": []})


def test_ingest_file_json(ingestor, tmp_path):
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps({"texts": ["from a file"]}), encoding="utf-8")
    items = ingestor.ingest_file(path)
    assert len(items) == 1
    assert items[0].text == "from a file"


def test_ingest_file_yaml(ingestor, tmp_path):
    path = tmp_path / "seeds.yaml"
    path.write_text("texts:\n  - from yaml\n", encoding="utf-8")
    items = ingestor.ingest_file(path)
    assert items[0].text == "from yaml"


def test_poc_fixture_ingests(ingestor):
    from pathlib import Path

    fixture_path = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "seed_poc.json"
    items = ingestor.ingest_file(str(fixture_path))
    assert len(items) == 1
    assert items[0].kind == "text"
    assert "coffee" in (items[0].text or "").lower()
