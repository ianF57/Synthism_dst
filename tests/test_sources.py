"""Source gathering, SSRF-guarded fetching, and source toggling tests."""

from __future__ import annotations

import base64
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from synthsim import config as config_module
from synthsim.service import RunService
from synthsim.sources import SourceGatherer, select_sources
from tests.conftest import StubLLMProvider

PUBLIC_IP = "93.184.216.34"
TEST_HOST = "public.test"

PAGE_HTML = b"""<html><head><title>GourmetGears</title></head><body>
<nav>Home About</nav>
<h1>GourmetGears grinder</h1>
<p>The GourmetGears burr grinder sells for 249 dollars and ships in two days.</p>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # noqa: D102
        pass

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/grinder":
            body = PAGE_HTML
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        elif path == "/private":
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1/")
            body = b""
        else:
            body = b"<html><body>not found</body></html>"
            self.send_response(404)
            self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def fake_network(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.block_on_close = False
    threading.Thread(target=server.serve_forever, daemon=True).start()

    monkeypatch.setenv("FETCH_ALLOWED_PORTS", "")
    config_module.reset_settings_cache()

    real_create_connection = socket.create_connection
    real_getaddrinfo = socket.getaddrinfo
    connect_calls: list[tuple] = []

    def fake_create_connection(address, timeout=None, source_address=None):
        connect_calls.append(address)
        return real_create_connection(
            ("127.0.0.1", server.server_port), timeout, source_address
        )

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == TEST_HOST:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC_IP, port))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    yield server.server_port, connect_calls

    server.shutdown()
    server.server_close()


@pytest.fixture
def recording_provider(monkeypatch):
    class RecordingProvider(StubLLMProvider):
        def __init__(self) -> None:
            super().__init__()
            self.prompts: list[str] = []

        def complete(self, prompt, params, ctx):
            self.prompts.append(prompt)
            return super().complete(prompt, params, ctx)

    provider = RecordingProvider()
    monkeypatch.setattr(
        "synthsim.service.build_provider", lambda settings=None, name=None: provider
    )
    return provider


def test_plan_fetches_nothing_while_inspect_fetches_guarded(fake_network, settings):
    port, connect_calls = fake_network
    gatherer = SourceGatherer(settings)
    seeds = {
        "texts": ["Coffee subscription brief."],
        "urls": [f"http://{TEST_HOST}:{port}/grinder"],
    }

    planned = gatherer.plan(seeds)
    assert len(planned) == 2
    assert connect_calls == [], "plan() must never open a socket"

    inspected, _warnings = gatherer.inspect(seeds, fetch=True)
    assert len(connect_calls) >= 1
    url_source = next(s for s in inspected if s.url is not None)
    assert url_source.status == "ok"
    assert "GourmetGears" in (url_source.text or "")


def test_private_ip_and_non_http_schemes_are_refused(settings):
    from synthsim.ingest import IngestError

    gatherer = SourceGatherer(settings)
    sources, _warnings = gatherer.inspect(
        {"urls": ["http://127.0.0.1/secret"]},
        fetch=True,
    )
    assert all(s.status == "blocked" for s in sources)
    with pytest.raises(IngestError, match="http"):
        gatherer.inspect({"urls": ["file:///etc/passwd"]}, fetch=True)


def test_disabled_source_is_neither_fetched_nor_given_to_agents(
    session, fake_network, recording_provider, settings
):
    port, connect_calls = fake_network
    service = RunService(settings)
    seeds = {
        "texts": ["Base coffee concept"],
        "urls": [f"http://{TEST_HOST}:{port}/grinder"],
    }
    planned = SourceGatherer(settings).plan(seeds)
    text_only_id = next(s.id for s in planned if s.kind == "text")

    spec = service.create_payload_to_spec(
        {
            "seed": 7,
            "persona_count": 3,
            "rounds": 1,
            "seeds": seeds,
            "enabled_source_ids": [text_only_id],
        },
        session=session,
    )
    rec = service.run_sync(session, spec)
    assert rec.status == "succeeded"
    assert connect_calls == [], "disabled URL must never be fetched"
    assert not any("GourmetGears" in p for p in recording_provider.prompts)


def test_enabled_url_source_reaches_agent_prompts(
    session, fake_network, recording_provider, settings
):
    port, connect_calls = fake_network
    service = RunService(settings)
    seeds = {
        "texts": ["Base coffee concept"],
        "urls": [f"http://{TEST_HOST}:{port}/grinder"],
    }
    spec = service.create_payload_to_spec(
        {"seed": 7, "persona_count": 3, "rounds": 1, "seeds": seeds},
        session=session,
    )
    rec = service.run_sync(session, spec)
    assert rec.status == "succeeded"
    assert len(connect_calls) >= 1
    assert any("GourmetGears" in p for p in recording_provider.prompts)


def test_unknown_enabled_source_id_is_refused(settings):
    planned = SourceGatherer(settings).plan({"texts": ["only brief"]})
    with pytest.raises(ValueError, match="not in this payload"):
        select_sources(planned, ["does_not_exist"])


def test_uploaded_text_document_extracted_without_network(
    session, fake_network, recording_provider, settings
):
    _port, connect_calls = fake_network
    raw = b"Spec sheet: ceramic burrs and 18 grind settings."
    seeds = {
        "documents": [
            {
                "filename": "spec.txt",
                "content_type": "text/plain",
                "content_base64": base64.b64encode(raw).decode("ascii"),
            }
        ]
    }
    service = RunService(settings)
    spec = service.create_payload_to_spec(
        {"seed": 11, "persona_count": 2, "rounds": 1, "seeds": seeds},
        session=session,
    )
    rec = service.run_sync(session, spec)
    assert rec.status == "succeeded"
    assert connect_calls == []
    assert any("ceramic burrs" in p for p in recording_provider.prompts)
