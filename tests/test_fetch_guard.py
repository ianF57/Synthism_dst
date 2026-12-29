"""The guard. Every refusal the feature depends on, one test each.

This is the file that has to keep the fetcher honest, because the fetcher is the
thing that turns a user-supplied URL into a request made by our server. If these
tests are wrong or missing, ``http://169.254.169.254/latest/meta-data/`` is a
working feature request.

Two kinds of test here:

* **Validation tests** need no server at all: they drive
  :func:`synthsim.fetcher.resolve_and_validate` and the fetcher's probe path, and
  assert the URL is refused *before* a connection exists. One of them makes the
  connect itself explode, which is how "refused without connecting" is proven
  rather than assumed.
* **Transfer tests** run a real local HTTP server. The network is simulated two
  ways so that the guard's own path is still the one under test: a resolver that
  answers with a public address (fake DNS), and a ``socket.create_connection``
  that routes to the local server while *recording the address it was asked for*.
  That recording is what proves the connection is pinned to the validated IP
  rather than made to the hostname, which is the DNS-rebind protection.
"""

from __future__ import annotations

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from synthsim.fetcher import (
    CODE_ADDRESS_NOT_PUBLIC,
    CODE_BODY_TOO_LARGE,
    CODE_CONTENT_TYPE_NOT_ALLOWED,
    CODE_HTTP_ERROR,
    CODE_MALFORMED_URL,
    CODE_REDIRECT_WITHOUT_LOCATION,
    CODE_SCHEME_NOT_ALLOWED,
    CODE_TIMEOUT,
    CODE_TOO_MANY_REDIRECTS,
    DOCUMENT_CONTENT_TYPES,
    BlockedURL,
    GuardedFetcher,
    address_refusal,
    default_resolver,
    resolve_and_validate,
)

#: A public address that no test ever actually reaches: the connect is routed to
#: the local server, and the address itself is only ever validated.
PUBLIC_IP = "93.184.216.34"
TEST_HOST = "public.test"


# --------------------------------------------------------------------------- #
# Validation: no server, no connection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "url,expected_code",
    [
        # IPv4 loopback, in three spellings a naive check would miss.
        ("http://127.0.0.1/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://127.1.2.3/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://0x7f000001/", CODE_ADDRESS_NOT_PUBLIC),
        # IPv6 loopback.
        ("http://[::1]/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://[0:0:0:0:0:0:0:1]/", CODE_ADDRESS_NOT_PUBLIC),
        # Link-local: the cloud metadata address, which is the whole point.
        ("http://169.254.169.254/latest/meta-data/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://[fe80::1]/", CODE_ADDRESS_NOT_PUBLIC),
        # Private ranges.
        ("http://10.0.0.1/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://10.255.255.254/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://192.168.0.1/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://192.168.255.255/admin", CODE_ADDRESS_NOT_PUBLIC),
        ("http://172.16.5.4/", CODE_ADDRESS_NOT_PUBLIC),
        # An IPv4-mapped IPv6 address is a private v4 address in disguise.
        ("http://[::ffff:127.0.0.1]/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://[::ffff:10.0.0.1]/", CODE_ADDRESS_NOT_PUBLIC),
        # Carrier-grade NAT, which is neither obviously private nor routable.
        ("http://100.64.0.1/", CODE_ADDRESS_NOT_PUBLIC),
        # Multicast, unspecified and reserved.
        ("http://224.0.0.1/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://0.0.0.0/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://240.0.0.1/", CODE_ADDRESS_NOT_PUBLIC),
        # Non-http schemes, refused by name.
        ("file:///etc/passwd", CODE_SCHEME_NOT_ALLOWED),
        ("gopher://127.0.0.1:70/", CODE_SCHEME_NOT_ALLOWED),
        ("ftp://127.0.0.1/x", CODE_SCHEME_NOT_ALLOWED),
        ("data:text/html,<h1>hi</h1>", CODE_SCHEME_NOT_ALLOWED),
        ("javascript:alert(1)", CODE_SCHEME_NOT_ALLOWED),
        ("//example.com/x", CODE_SCHEME_NOT_ALLOWED),
        # A host that only resolves to loopback, including one that does so
        # through a name rather than a literal.
        ("http://localhost/", CODE_ADDRESS_NOT_PUBLIC),
        ("http://localhost:8000/admin", CODE_ADDRESS_NOT_PUBLIC),
    ],
)
def test_the_guard_refuses(url, expected_code):
    with pytest.raises(BlockedURL) as caught:
        resolve_and_validate(url)
    assert caught.value.code == expected_code
    # The reason is for the user, so it must name the offending thing.
    assert caught.value.reason


def test_a_control_character_in_the_url_is_refused():
    """A newline in a URL is a request-splitting attempt, not a typo."""
    with pytest.raises(BlockedURL) as caught:
        resolve_and_validate("http://example.com/\r\nX-Injected: 1")
    assert caught.value.code == CODE_MALFORMED_URL


@pytest.mark.parametrize(
    "address,expected",
    [
        ("127.0.0.1", "loopback"),
        ("::1", "loopback"),
        ("169.254.169.254", "link-local"),
        ("10.0.0.1", "private"),
        ("192.168.1.1", "private"),
        ("172.16.0.1", "private"),
        ("fe80::1", "link-local"),
        ("fc00::1", "private"),
        ("0.0.0.0", "unspecified"),
        ("::", "unspecified"),
        ("224.0.0.1", "multicast"),
        ("ff02::1", "multicast"),
        ("::ffff:127.0.0.1", "loopback"),
        # And the ones that must pass.
        ("93.184.216.34", None),
        ("8.8.8.8", None),
        ("1.1.1.1", None),
        ("2606:2800:220:1:248:1893:25c8:1946", None),
    ],
)
def test_address_refusal_names_the_reason(address, expected):
    reason = address_refusal(address)
    if expected is None:
        assert reason is None, f"{address} should be allowed, got {reason}"
    else:
        assert reason is not None, f"{address} should be refused"
        assert expected in reason


def test_a_name_answering_with_a_public_and_a_private_address_is_refused(monkeypatch):
    """The mixed-answer case.

    Accepting the public answer means accepting whichever answer the resolver
    gives next time, which is exactly the DNS-rebind shape. So the whole name is
    refused, and the reason says both addresses.
    """
    answers = ["93.184.216.34", "10.0.0.7"]

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, 1, 6, "", (ip, 0)) for ip in answers]
    )
    with pytest.raises(BlockedURL) as caught:
        resolve_and_validate("http://mixed.test/")
    assert caught.value.code == CODE_ADDRESS_NOT_PUBLIC
    assert "10.0.0.7" in caught.value.reason
    assert caught.value.detail["addresses"] == answers


def test_a_name_answering_with_only_public_addresses_is_allowed(monkeypatch):
    """The other half of the rule, so the test above cannot pass vacuously."""
    answers = ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, 1, 6, "", (ip, 0)) for ip in answers]
    )
    target = resolve_and_validate("http://mixed.test/")
    assert target.ip == "93.184.216.34"
    assert set(target.addresses) == set(answers)


def test_a_refused_url_is_refused_without_connecting(monkeypatch):
    """Proves "refused" means "no connection", not "connected then blocked"."""
    attempts: list[tuple] = []

    def _explode(self, host, port, timeout=None, local_address=None, socket_options=None):
        attempts.append((host, port))
        raise AssertionError(f"the fetcher tried to connect to {host}:{port}")

    from synthsim.fetcher import PinnedNetworkBackend

    monkeypatch.setattr(PinnedNetworkBackend, "connect_tcp", _explode)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: attempts.append(a))

    fetcher = GuardedFetcher()
    for url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1/",
        "file:///etc/passwd",
        "http://localhost:8000/",
    ):
        result = fetcher.fetch(url)
        assert result.status == "blocked", url
        assert result.reason.startswith("refused:")
        assert result.body is None

    assert attempts == [], f"a refused URL opened a connection: {attempts}"


def test_the_probe_reports_what_a_fetch_would_do():
    """``fetch: false`` inspection still knows a URL is impossible."""
    fetcher = GuardedFetcher()
    status, reason, code = fetcher.probe("http://169.254.169.254/")
    assert status == "blocked"
    assert code == CODE_ADDRESS_NOT_PUBLIC
    assert "link-local" in reason

    # Without a server this cannot connect, but validation must pass first: an
    # unroutable *port* is not a guard question. Port 9 is the discard port.
    status, reason, code = fetcher.probe("http://93.184.216.34/")
    assert status == "planned"
    assert code is None
    assert reason


def test_only_the_named_ports_are_fetched():
    """A source URL may not be used to probe a host's other services."""
    fetcher = GuardedFetcher(allow_ports=(80, 443))
    result = fetcher.fetch("http://93.184.216.34:22/")
    assert result.status == "blocked"
    assert "port 22" in result.reason


def test_a_relative_resolution_is_not_a_scheme():
    with pytest.raises(BlockedURL) as caught:
        resolve_and_validate("example.com/page")
    assert caught.value.code == CODE_SCHEME_NOT_ALLOWED


# --------------------------------------------------------------------------- #
# Transfer: a real local server, with the network simulated underneath
# --------------------------------------------------------------------------- #


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # noqa: D102 - silence
        pass

    def _send(self, status: int, body: bytes, content_type: str = "text/html", **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        if "Content-Length" not in headers:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # the client aborted, as designed
            pass

    def do_GET(self) -> None:  # noqa: N802 - http.server's naming
        path = self.path.split("?", 1)[0]
        if path == "/page":
            self._send(200, b"<html><head><title>T</title></head><body>hello</body></html>")
        elif path == "/redirect":
            self._send(302, b"", Location="/page")
        elif path == "/redirect-private":
            self._send(302, b"", Location="http://127.0.0.1/")
        elif path == "/redirect-loop":
            self._send(302, b"", Location="/redirect-loop")
        elif path == "/redirect-nolocation":
            self._send(302, b"")
        elif path == "/binary":
            self._send(200, b"\x00\x01\x02", content_type="application/zip")
        elif path == "/unlabelled":
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.end_headers()
            self.wfile.write(b"abc")
        elif path == "/big-declared":
            # Declares far more than the cap. The fetcher must refuse from the
            # header, before reading a byte of it.
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(5_000_000))
            self.end_headers()
            try:
                self.wfile.write(b"x" * 1000)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif path == "/big-stream":
            # No Content-Length: the cap has to be enforced while streaming.
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk = b"y" * 8192
            try:
                for _ in range(400):  # ~3.2 MB
                    self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
        elif path == "/slow":
            time.sleep(3.0)
            self._send(200, b"<html><body>eventually</body></html>")
        elif path == "/gzip-bomb":
            import gzip

            payload = gzip.compress(b"\x00" * 2_000_000)
            self._send(
                200,
                payload,
                content_type="text/html",
                Content_Encoding="gzip",
            )
        elif path == "/404":
            self._send(404, b"<html><body>not found</body></html>")
        else:
            self._send(404, b"nope")


@pytest.fixture
def local_server(monkeypatch):
    """A real HTTP server, plus a network that routes the guard's connect to it.

    ``connect_calls`` records the ``(host, port)`` the fetcher asked the socket
    layer for. That is the assertion that the connection is pinned to the
    validated address: a fetcher that connected to the *name* would record
    ``public.test`` here.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.block_on_close = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    real_create_connection = socket.create_connection
    connect_calls: list[tuple] = []

    def fake_create_connection(address, timeout=None, source_address=None):
        connect_calls.append(address)
        # Every connection lands on the test server, whatever address the guard
        # validated. The guard's decision is unchanged by this; only the wire is.
        return real_create_connection(("127.0.0.1", server.server_port), timeout, source_address)

    monkeypatch.setattr(socket, "create_connection", fake_create_connection)

    def fake_resolver(host, port):
        if host == TEST_HOST:
            return [PUBLIC_IP]
        # Everything else resolves for real, so a redirect to 127.0.0.1 is
        # put through the same address check a first-hop URL would be.
        return default_resolver(host, port)

    def make_fetcher(**kwargs) -> GuardedFetcher:
        kwargs.setdefault("resolver", fake_resolver)
        # The test server's port is not 80, so the port allowlist is off here;
        # it has its own test above.
        kwargs.setdefault("allow_ports", None)
        return GuardedFetcher(**kwargs)

    yield make_fetcher, server.server_port, connect_calls

    server.shutdown()
    server.server_close()


def test_a_page_is_fetched_over_the_pinned_address(local_server):
    make_fetcher, port, connect_calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/page")

    assert result.status == "ok", result.reason
    assert result.http_status == 200
    assert b"hello" in (result.body or b"")
    assert result.connect_ip == PUBLIC_IP
    # The connection went to the validated address, never to the hostname.
    assert connect_calls == [(PUBLIC_IP, port)]
    assert TEST_HOST not in [host for host, _port in connect_calls]


def test_a_redirect_to_a_private_address_is_refused(local_server):
    """The standard bypass: a public URL that 302s to the loopback interface."""
    make_fetcher, port, connect_calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/redirect-private")

    assert result.status == "blocked", result.reason
    assert result.code == CODE_ADDRESS_NOT_PUBLIC
    assert "127.0.0.1" in result.reason
    # Both hops are recorded, so a user can see where it was sent.
    assert len(result.hops) == 2
    assert result.hops[-1] == "http://127.0.0.1/"


def test_a_redirect_to_a_public_address_is_followed_and_revalidated(local_server):
    """The other half: a redirect that is fine must still work."""
    make_fetcher, port, connect_calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/redirect")

    assert result.status == "ok", result.reason
    assert b"hello" in (result.body or b"")
    assert result.hops == [f"http://{TEST_HOST}:{port}/redirect", f"http://{TEST_HOST}:{port}/page"]
    # Two hops, two connections, each pinned to the checked address.
    assert connect_calls == [(PUBLIC_IP, port), (PUBLIC_IP, port)]


def test_a_redirect_loop_stops_at_the_hop_limit(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(max_redirects=2)
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/redirect-loop")

    assert result.status == "blocked"
    assert result.code == CODE_TOO_MANY_REDIRECTS
    assert len(result.hops) == 3  # the original plus two followed


def test_a_redirect_with_no_location_is_refused(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/redirect-nolocation")
    assert result.status == "blocked"
    assert result.code == CODE_REDIRECT_WITHOUT_LOCATION


def test_an_oversized_declared_body_is_refused_from_its_header(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(max_bytes=1000)
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/big-declared")

    assert result.status == "blocked"
    assert result.code == CODE_BODY_TOO_LARGE
    assert "5,000,000" not in result.reason  # reason is written for a person
    assert "5000000" in result.reason


def test_an_oversized_streamed_body_is_aborted_mid_transfer(local_server):
    """No Content-Length, so the cap has to hold while the bytes arrive."""
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(max_bytes=32_000)
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/big-stream")

    assert result.status == "blocked"
    assert result.code == CODE_BODY_TOO_LARGE
    assert result.body is None  # nothing was kept


def test_a_slow_server_hits_the_total_timeout(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(total_timeout=1.0, read_timeout=1.0, connect_timeout=0.5)
    started = time.monotonic()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/slow")
    elapsed = time.monotonic() - started

    assert result.status == "blocked", result.reason
    assert result.code == CODE_TIMEOUT
    assert elapsed < 2.5, f"the deadline was not enforced: took {elapsed:.1f}s"


def test_an_unexpected_content_type_is_refused(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/binary")
    assert result.status == "blocked"
    assert result.code == CODE_CONTENT_TYPE_NOT_ALLOWED
    assert "application/zip" in result.reason


def test_a_response_with_no_content_type_is_refused(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/unlabelled")
    assert result.status == "blocked"
    assert result.code == CODE_CONTENT_TYPE_NOT_ALLOWED


def test_the_content_type_allowlist_can_be_widened_by_the_caller(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(content_types=DOCUMENT_CONTENT_TYPES | {"application/zip"})
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/binary")
    assert result.status == "ok", result.reason
    assert result.body == b"\x00\x01\x02"


def test_an_http_error_is_reported_as_blocked_with_its_status(local_server):
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher()
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/404")
    assert result.status == "blocked"
    assert result.code == CODE_HTTP_ERROR
    assert result.http_status == 404


def test_every_refusal_carries_a_reason_and_a_code(local_server):
    """The property the feature is built on: a refusal is never silent."""
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(max_bytes=1000)
    for path in (
        "/binary",
        "/unlabelled",
        "/big-declared",
        "/redirect-private",
        "/redirect-nolocation",
        "/404",
    ):
        result = fetcher.fetch(f"http://{TEST_HOST}:{port}{path}")
        assert not result.ok
        assert result.status in ("blocked", "error")
        assert result.code, f"{path} produced no code"
        assert result.reason, f"{path} produced no reason"
        assert result.hops, f"{path} recorded no hops"
        assert result.error, f"{path} produced no error text"


def test_a_decompression_bomb_is_refused_end_to_end(local_server):
    """A compressed body must not expand its way past the byte cap."""
    make_fetcher, port, _calls = local_server
    fetcher = make_fetcher(max_bytes=50_000)
    result = fetcher.fetch(f"http://{TEST_HOST}:{port}/gzip-bomb")

    assert result.status == "blocked", result.reason
    assert result.code == CODE_BODY_TOO_LARGE
    # Refused, not truncated: half a document is not a source.
    assert result.body is None


def test_decompress_refuses_rather_than_truncating_a_bomb():
    import gzip

    from synthsim.fetcher import decompress

    bomb = gzip.compress(b"\x00" * 1_000_000)
    assert len(bomb) < 5000  # small on the wire, vast when expanded
    with pytest.raises(BlockedURL) as caught:
        decompress(bomb, "gzip", max_bytes=10_000)
    assert caught.value.code == CODE_BODY_TOO_LARGE

    # And an ordinary body is decoded normally.
    assert decompress(gzip.compress(b"hello"), "gzip", max_bytes=10_000) == b"hello"
    assert decompress(b"plain", None, max_bytes=10_000) == b"plain"
