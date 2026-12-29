"""GuardedFetcher: the one door out.

This module exists because the product now fetches URLs that a user supplied,
which is a server-side request forgery (SSRF) vector the moment it is done
naively: an attacker submits ``http://169.254.169.254/latest/meta-data/`` or
``http://localhost:8000/admin/`` and the server fetches it *for them*, from
inside the network. Everything below is the set of protections that make that
acceptable, and every one of them is tested in ``tests/test_fetch_guard.py``.

The rules, all enforced here and nowhere else:

1. **Only ``http`` and ``https``.** ``file:``, ``gopher:``, ``data:``, ``ftp:``
   and everything else are refused by scheme, before any resolution happens.
2. **The hostname is resolved, and every resolved address is checked.** If *any*
   answer is private, loopback, link-local, multicast, reserved, site-local,
   unspecified or otherwise not globally routable, the whole hostname is
   refused. A name that answers with both a public and a private address is
   refused, because accepting it means accepting whichever answer the resolver
   happens to give next time.
3. **The connection goes to the address that was checked.** Not to the name. The
   TCP connection is pinned to the validated IP through an ``httpcore`` network
   backend, while TLS still uses the original hostname for SNI and certificate
   verification. A DNS rebind between the check and the connect therefore cannot
   win: there is no second lookup to poison.
4. **Redirects are followed manually and re-validated hop by hop.** A public URL
   that 302s to ``http://127.0.0.1/`` is the standard bypass; here the Location
   header is resolved and put through rules 1 to 3 again before it is fetched.
5. **The body is streamed with a hard byte cap.** A URL that claims to be a PDF
   and returns 4 GB is aborted mid-stream, not buffered.
6. **Connect and total timeouts.** A server that never finishes answering is
   abandoned, not waited on forever.
7. **A content-type allowlist.** A response whose type is not one this service
   knows how to read is refused rather than guessed at.
8. **Refusals are logged and returned with a reason.** ``FetchResult.reason`` is
   written for the person who supplied the URL, and is surfaced in
   ``/seeds/inspect`` rather than swallowed.

There is deliberately no "trusted host" escape hatch. If a deployment needs to
reach an internal address, that is a different feature with a different review.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence
from urllib.parse import urljoin, urlparse, urlunparse

import httpcore

log = logging.getLogger(__name__)

#: Schemes that may be fetched. Everything else is refused by name.
ALLOWED_SCHEMES = ("http", "https")

#: Statuses we follow, and the cap on how many times. Following is manual (see
#: rule 4 in the module docstring), so this is a loop bound, not a client option.
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

#: What a source document may be. Anything else is refused rather than decoded.
DOCUMENT_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "text/markdown",
        "application/pdf",
    }
)

#: What the Brave search API returns. Passed explicitly by that caller only.
JSON_CONTENT_TYPES = frozenset({"application/json", "application/json; charset=utf-8"})

DEFAULT_MAX_BYTES = 2_000_000
DEFAULT_TOTAL_TIMEOUT = 20.0
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 10.0
DEFAULT_MAX_REDIRECTS = 3

DEFAULT_USER_AGENT = "synthsim-source-fetcher/0.1 (+https://example.invalid/synthsim)"

#: What a fetched document is asked for. A JSON API client is constructed with
#: its own ``accept`` instead (see :class:`GuardedFetcher`): an API that is asked
#: for HTML answers 422, which is how the Brave adapter was found to be broken.
DEFAULT_ACCEPT = "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.9,*/*;q=0.1"

#: Machine-readable refusal reasons. Surfaced to the UI so a refusal is
#: actionable rather than mysterious.
CODE_EMPTY_URL = "empty_url"
CODE_MALFORMED_URL = "malformed_url"
CODE_SCHEME_NOT_ALLOWED = "scheme_not_allowed"
CODE_NO_HOST = "no_host"
CODE_INVALID_PORT = "invalid_port"
CODE_HOST_NOT_RESOLVABLE = "host_not_resolvable"
CODE_ADDRESS_NOT_PUBLIC = "address_not_public"
CODE_TOO_MANY_REDIRECTS = "too_many_redirects"
CODE_REDIRECT_WITHOUT_LOCATION = "redirect_without_location"
CODE_CONTENT_TYPE_NOT_ALLOWED = "content_type_not_allowed"
CODE_CONTENT_ENCODING_NOT_ALLOWED = "content_encoding_not_allowed"
CODE_BODY_TOO_LARGE = "body_too_large"
CODE_BODY_UNREADABLE = "body_unreadable"
CODE_TIMEOUT = "timeout"
CODE_CONNECT_FAILED = "connect_failed"
CODE_HTTP_ERROR = "http_error"
CODE_TOO_MANY_ROUTES = "too_many_routes"


class BlockedURL(Exception):
    """A URL the guard refused. Carries a code and a human-readable reason."""

    def __init__(self, code: str, reason: str, detail: dict | None = None) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.detail = detail or {}


@dataclass(frozen=True)
class ResolvedTarget:
    """A URL that passed every check that can be made without connecting."""

    url: str
    scheme: str
    host: str
    port: int
    #: Every address the name resolved to, in resolver order.
    addresses: tuple[str, ...]
    #: The address the connection will be pinned to (the first one checked).
    ip: str
    #: The hostname as the user wrote it, for the ``Host`` header and TLS SNI.
    connect_host: str


@dataclass
class FetchResult:
    """The outcome of one guarded fetch. ``reason`` is always set."""

    url: str
    #: ``ok``, ``blocked`` or ``error``.
    status: str
    reason: str
    code: str | None = None
    http_status: int | None = None
    content_type: str | None = None
    body: bytes | None = None
    #: Where the fetch actually ended up after redirects.
    final_url: str | None = None
    #: The validated address the connection was pinned to.
    connect_ip: str | None = None
    #: Every URL visited, in order, including the original.
    hops: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


# --------------------------------------------------------------------------- #
# Address validation
# --------------------------------------------------------------------------- #


def address_refusal(addr: str) -> str | None:
    """Why ``addr`` may not be connected to, or ``None`` when it is allowed.

    Deliberately blunt: the answer must be a globally routable unicast address.
    Every special-purpose range is named in the refusal, because "why was my URL
    refused" is the question this whole module exists to answer.
    """
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return f"{addr!r} is not an IP address"

    # An IPv4-mapped IPv6 address (::ffff:127.0.0.1) is a way to write a private
    # v4 address that the v6 checks below do not catch, so unwrap it first.
    for attribute in ("ipv4_mapped", "sixtofour"):
        embedded = getattr(ip, attribute, None)
        if embedded is not None:
            inner = address_refusal(str(embedded))
            return (
                f"{addr} carries {embedded} inside it and {inner}"
                if inner
                else None
            )

    checks = (
        (getattr(ip, "is_unspecified", False), "unspecified"),
        (getattr(ip, "is_loopback", False), "a loopback address"),
        (getattr(ip, "is_link_local", False), "a link-local address"),
        (getattr(ip, "is_multicast", False), "a multicast address"),
        (getattr(ip, "is_private", False), "a private address"),
        (getattr(ip, "is_reserved", False), "a reserved address"),
        (getattr(ip, "is_site_local", False), "a site-local address"),
    )
    for is_bad, description in checks:
        if is_bad:
            return f"{addr} is {description}"
    if not getattr(ip, "is_global", False):
        return f"{addr} is not globally routable"
    return None


def resolve_with_timeout(host: str, port: int, timeout: float) -> list[str]:
    """``default_resolver`` with a deadline.

    ``socket.getaddrinfo`` has no timeout of its own. A black-holed resolver
    could therefore hold a request, or the single worker thread, well past the
    fetcher's documented total timeout. The lookup runs in a daemon thread and
    is abandoned when the deadline passes; the abandoned lookup cannot write to
    the result because the caller has already raised.
    """
    result: dict[str, list[str]] = {}
    failure: dict[str, BaseException] = {}

    def run() -> None:
        try:
            result["addresses"] = default_resolver(host, port)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            failure["exc"] = exc

    thread = threading.Thread(target=run, name="synthsim-dns", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise BlockedURL(
            CODE_TIMEOUT,
            f"resolving {host!r} took longer than {timeout:.1f}s; refused",
            {"host": host, "timeout": timeout},
        )
    if "exc" in failure:
        raise failure["exc"]
    return result.get("addresses") or []


def default_resolver(host: str, port: int) -> list[str]:
    """Resolve ``host`` to every address it answers with.

    Raises :class:`BlockedURL` when the name does not resolve at all. The result
    is not filtered here: :func:`resolve_and_validate` decides, so that a name
    answering with one public and one private address is refused as a whole
    rather than silently narrowed to the public one.
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise BlockedURL(
            CODE_HOST_NOT_RESOLVABLE,
            f"could not resolve {host!r}: {exc}",
            {"host": host, "error": str(exc)},
        ) from exc
    except (UnicodeError, OSError) as exc:
        raise BlockedURL(
            CODE_HOST_NOT_RESOLVABLE,
            f"could not resolve {host!r}: {type(exc).__name__}: {exc}",
            {"host": host, "error": str(exc)},
        ) from exc

    addresses: list[str] = []
    for _family, _type, _proto, _canon, sockaddr in infos:
        address = sockaddr[0]
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise BlockedURL(
            CODE_HOST_NOT_RESOLVABLE,
            f"{host!r} resolved to no addresses",
            {"host": host},
        )
    return addresses


def resolve_and_validate(
    url: str,
    *,
    resolver: Callable[[str, int], list[str]] | None = None,
    allow_ports: Sequence[int] | None = None,
) -> ResolvedTarget:
    """Run rules 1 to 3: scheme, host, port, DNS, and the address allowlist.

    No connection is made, so this is what ``/seeds/inspect`` uses when the
    caller asked for ``fetch: false``: a URL that cannot be fetched is still
    reported as blocked, with the same reason a fetch would have given.
    """
    resolver = resolver or default_resolver
    raw = (url or "").strip()
    if not raw:
        raise BlockedURL(CODE_EMPTY_URL, "no URL was supplied")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise BlockedURL(
            CODE_MALFORMED_URL,
            "the URL contains a control character, which is never part of a real URL",
        )
    if len(raw) > 4096:
        raise BlockedURL(CODE_MALFORMED_URL, "the URL is longer than 4096 characters")

    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise BlockedURL(CODE_MALFORMED_URL, f"the URL could not be parsed: {exc}") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise BlockedURL(
            CODE_SCHEME_NOT_ALLOWED,
            (
                f"only http and https are fetched; this URL uses "
                f"{parsed.scheme or '(no scheme)'!r}"
            ),
            {"scheme": parsed.scheme, "allowed": list(ALLOWED_SCHEMES)},
        )

    host = parsed.hostname
    if not host:
        raise BlockedURL(CODE_NO_HOST, "the URL has no host")

    try:
        port = parsed.port
    except ValueError as exc:
        raise BlockedURL(CODE_INVALID_PORT, f"the URL has an invalid port: {exc}") from exc
    if port is None:
        port = 443 if scheme == "https" else 80

    addresses = resolver(host, port)

    allowed: list[str] = []
    refusals: list[str] = []
    for address in addresses:
        refusal = address_refusal(address)
        if refusal is None:
            allowed.append(address)
        else:
            refusals.append(refusal)

    if refusals:
        # A name with one bad answer is refused outright, even when another
        # answer is public: accepting the public one means trusting whichever
        # answer the resolver gives on the next lookup.
        raise BlockedURL(
            CODE_ADDRESS_NOT_PUBLIC,
            (
                f"{host!r} resolves to {', '.join(refusals)}; this service only "
                "fetches hosts whose every address is globally routable"
            ),
            {"host": host, "addresses": list(addresses), "refused": refusals},
        )
    if not allowed:  # pragma: no cover - unreachable: an empty list is refused by the resolver
        raise BlockedURL(CODE_HOST_NOT_RESOLVABLE, f"{host!r} resolved to no usable address")

    # The port is checked *after* the address, so that a URL naming a private
    # address and a non-standard port is refused for the reason that matters
    # (it is private) rather than the incidental one.
    if allow_ports is not None and port not in allow_ports:
        raise BlockedURL(
            CODE_MALFORMED_URL,
            (
                f"port {port} is not fetched; only "
                f"{', '.join(str(p) for p in allow_ports)} are"
            ),
            {"port": port, "allowed_ports": list(allow_ports)},
        )

    # Rebuilt from the parsed parts rather than used verbatim, so that nothing
    # unexpected in the original string (embedded credentials, a second '@', a
    # bare '#' fragment smuggled into the path) reaches the request line.
    display_host = f"[{host}]" if ":" in host else host  # IPv6 literal keeps its brackets
    default_port = 443 if scheme == "https" else 80
    netloc = display_host if port == default_port else f"{display_host}:{port}"
    clean_url = urlunparse((scheme, netloc, parsed.path or "/", "", parsed.query, ""))

    return ResolvedTarget(
        url=clean_url,
        scheme=scheme,
        host=host,
        port=port,
        addresses=tuple(allowed),
        ip=allowed[0],
        connect_host=host,
    )


# --------------------------------------------------------------------------- #
# The pinned connection
# --------------------------------------------------------------------------- #


class PinnedNetworkBackend(httpcore.SyncBackend):
    """A network backend that connects to one validated address, not to a name.

    This is rule 3. ``httpcore`` hands this the *hostname* it wants to reach;
    we ignore it and connect to the address that passed validation. TLS is
    unaffected: ``httpcore`` still calls ``start_tls(server_hostname=host)``, so
    SNI and certificate verification use the real name and a certificate for the
    wrong host is still rejected.
    """

    def __init__(self, connect_ip: str) -> None:
        self.connect_ip = connect_ip
        #: Every host httpcore asked for. Kept so a test can assert we did not
        #: connect to what we were asked for.
        self.requested_hosts: list[str] = []

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable | None = None,
    ):  # noqa: ANN201 - httpcore's own signature
        self.requested_hosts.append(host)
        return super().connect_tcp(
            self.connect_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


# --------------------------------------------------------------------------- #
# The fetcher
# --------------------------------------------------------------------------- #


class GuardedFetcher:
    """Fetches a user-supplied URL under every rule in the module docstring.

    Every refusal is returned as a :class:`FetchResult` with ``status="blocked"``
    and a ``reason``, and logged. Nothing raises at the caller: a URL that cannot
    be fetched is a normal outcome of a feature whose whole point is telling the
    user where their material will come from.
    """

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        total_timeout: float = DEFAULT_TOTAL_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        content_types: Iterable[str] | None = None,
        allow_ports: Sequence[int] | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        accept: str = DEFAULT_ACCEPT,
        resolver: Callable[[str, int], list[str]] | None = None,
        dns_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ) -> None:
        self.max_bytes = int(max_bytes)
        self.total_timeout = float(total_timeout)
        self.connect_timeout = float(connect_timeout)
        self.dns_timeout = float(dns_timeout)
        self.read_timeout = float(read_timeout)
        self.max_redirects = int(max_redirects)
        self.content_types = frozenset(
            t.lower() for t in (content_types or DOCUMENT_CONTENT_TYPES)
        )
        #: ``None`` means "any port"; the default comes from settings.
        self.allow_ports = tuple(allow_ports) if allow_ports else None
        self.user_agent = user_agent
        #: What this client asks for. Chosen at construction rather than per
        #: call, so a JSON API client cannot end up sending an HTML ``accept``
        #: alongside its own: an API that is asked for HTML answers 422.
        if any(ch in accept for ch in "\r\n"):
            raise ValueError("accept must be a single header value")
        self.accept = accept
        #: A test seam, and the seam the fake-DNS redirect tests use. It must
        #: itself enforce the address allowlist (see :func:`resolve_and_validate`)
        #: or it is a hole rather than a seam.
        self.resolver = resolver

    def _resolve(self, host: str, port: int) -> list[str]:
        """The resolver used by the guard, with a deadline."""
        if self.resolver is not None:
            return self.resolver(host, port)
        return resolve_with_timeout(host, port, self.dns_timeout)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_settings(cls, settings, **overrides) -> "GuardedFetcher":
        """The configured fetcher. One place where the limits come from."""
        kwargs = {
            "max_bytes": getattr(settings, "fetch_max_bytes", DEFAULT_MAX_BYTES),
            "total_timeout": getattr(
                settings, "fetch_total_timeout_seconds", DEFAULT_TOTAL_TIMEOUT
            ),
            "connect_timeout": getattr(
                settings, "fetch_connect_timeout_seconds", DEFAULT_CONNECT_TIMEOUT
            ),
            # The DNS lookup gets the same budget as a connect, so a resolver
            # that never answers cannot outlive the total timeout.
            "dns_timeout": getattr(
                settings, "fetch_connect_timeout_seconds", DEFAULT_CONNECT_TIMEOUT
            ),
            "max_redirects": getattr(settings, "fetch_max_redirects", DEFAULT_MAX_REDIRECTS),
            # An empty port allowlist means "no port check"; the shipped default
            # is 80 and 443, so a source URL cannot probe other services.
            "allow_ports": getattr(settings, "fetch_allowed_ports", None) or None,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    # ---------------------------------------------------------------- probe
    def probe(self, url: str) -> tuple[str, str, str | None]:
        """Check a URL without connecting. Returns ``(status, reason, code)``.

        ``status`` is ``"planned"`` when the URL passed every check that can be
        made without a connection, and ``"blocked"`` with the reason when it did
        not. This is what a ``fetch: false`` inspection reports.
        """
        try:
            target = resolve_and_validate(
                url, resolver=self._resolve, allow_ports=self.allow_ports
            )
        except BlockedURL as exc:
            return "blocked", exc.reason, exc.code
        return "planned", f"would be fetched from {target.ip}", None

    # ---------------------------------------------------------------- fetch
    def fetch(
        self,
        url: str,
        *,
        content_types: Iterable[str] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> FetchResult:
        """Fetch ``url``, following redirects with re-validation on every hop.

        ``extra_headers`` exists for the search provider's API key. Headers a
        caller adds cannot remove the guard's own: they are appended to a fixed
        list whose entries the guard owns.
        """
        started = time.monotonic()
        allowed_types = (
            frozenset(t.lower() for t in content_types)
            if content_types is not None
            else self.content_types
        )
        hops: list[str] = []
        current = url.strip()
        deadline = started + self.total_timeout

        for hop in range(self.max_redirects + 1):
            try:
                target = resolve_and_validate(
                    current, resolver=self._resolve, allow_ports=self.allow_ports
                )
            except BlockedURL as exc:
                return self._refuse(
                    url,
                    hops + [current.strip()],
                    current,
                    exc.code,
                    exc.reason,
                    started,
                    detail=exc.detail,
                    hop=hop,
                )

            hops.append(target.url)
            try:
                http_status, headers, body = self._fetch_once(
                    target, allowed_types, deadline, extra_headers
                )
            except _FetchRefusal as refusal:
                return self._refuse(
                    url,
                    hops,
                    target.url,
                    refusal.code,
                    refusal.reason,
                    started,
                    detail=refusal.detail,
                    hop=hop,
                    connect_ip=target.ip,
                    http_status=refusal.http_status,
                )
            except Exception as exc:  # noqa: BLE001 - any transport failure is reported
                return self._error(url, hops, target.url, exc, started, connect_ip=target.ip)

            if http_status in REDIRECT_STATUSES:
                location = headers.get("location")
                if not location:
                    return self._refuse(
                        url,
                        hops,
                        target.url,
                        CODE_REDIRECT_WITHOUT_LOCATION,
                        f"{target.url} answered {http_status} with no Location header",
                        started,
                        hop=hop,
                        connect_ip=target.ip,
                        http_status=http_status,
                    )
                nxt = urljoin(target.url, location.strip())
                log.info(
                    "following a redirect",
                    extra={"from": target.url, "to": nxt, "hop": hop + 1},
                )
                current = nxt
                continue

            content_type = headers.get("content-type")
            body = body or b""
            result = FetchResult(
                url=url,
                status="ok",
                reason=(
                    f"fetched {len(body)} bytes from {target.ip}"
                    f" as {content_type or 'an unlabelled type'}"
                ),
                http_status=http_status,
                content_type=content_type,
                body=body,
                final_url=target.url,
                connect_ip=target.ip,
                hops=list(hops),
                elapsed_ms=(time.monotonic() - started) * 1000.0,
            )
            return result

        return self._refuse(
            url,
            hops,
            current,
            CODE_TOO_MANY_REDIRECTS,
            (
                f"more than {self.max_redirects} redirects; the last hop was "
                f"{hops[-1] if hops else url}"
            ),
            started,
            hop=self.max_redirects,
        )

    # ---------------------------------------------------------------- internals
    def request_headers(
        self, extra_headers: dict[str, str] | None = None
    ) -> list[tuple[bytes, bytes]]:
        """The headers one request carries.

        Factored out so the exact set can be asserted in a test, because getting
        it wrong is invisible until a provider refuses the request. It was:
        :class:`~synthsim.search.BraveSearchAdapter` passed ``accept:
        application/json`` through ``extra_headers``, which **appended** it to
        the guard's own ``accept: text/html,...``. Two Accept headers with HTML
        first is not a request the Brave API will process, and it answered 422
        every time. The fix is that the accept is the guard's own and is chosen
        at construction (``accept=``), so there is exactly one.

        ``extra_headers`` still cannot remove a header the guard owns; it can
        only add one. The API key therefore travels here, which is what
        ``extra_headers`` exists for.
        """
        headers = [
            (b"user-agent", self.user_agent.encode("ascii", "ignore")),
            (b"accept", self.accept.encode("latin-1", "ignore")),
            # We do not decompress brotli or zstd, so we do not ask for them.
            (b"accept-encoding", b"gzip, deflate, identity"),
            (b"connection", b"close"),
        ]
        owned = {name for name, _ in headers}
        for name, value in (extra_headers or {}).items():
            encoded = name.encode("latin-1").lower()
            if encoded in owned:
                raise ValueError(
                    f"{name!r} is a header the guard owns and sets at "
                    "construction; extra_headers cannot override it"
                )
            headers.append((encoded, str(value).encode("latin-1", "ignore")))
        return headers

    def _fetch_once(
        self,
        target: ResolvedTarget,
        allowed_types: frozenset[str],
        deadline: float,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """One hop. Returns ``(status, headers, body)``."""
        backend = PinnedNetworkBackend(target.ip)
        # No keep-alive pool: one hop, one connection, closed either way.
        pool = httpcore.ConnectionPool(
            ssl_context=httpcore.default_ssl_context(),
            network_backend=backend,
            max_connections=1,
            max_keepalive_connections=0,
            retries=0,
        )
        remaining = max(0.1, deadline - time.monotonic())
        extensions = {
            "timeout": {
                "connect": min(self.connect_timeout, remaining),
                "read": min(self.read_timeout, remaining),
                "write": min(self.read_timeout, remaining),
                "pool": min(self.connect_timeout, remaining),
            }
        }
        headers = self.request_headers(extra_headers)
        try:
            with pool.stream(
                "GET", target.url, headers=headers, extensions=extensions
            ) as response:
                status = int(response.status)
                header_map = {
                    key.decode("latin-1").lower(): value.decode("latin-1")
                    for key, value in response.headers
                }
                if int(response.status) in REDIRECT_STATUSES:
                    return status, header_map, b""

                if not 200 <= status < 300:
                    raise _FetchRefusal(
                        CODE_HTTP_ERROR,
                        f"{target.url} answered HTTP {status}",
                        http_status=status,
                    )

                content_type = header_map.get("content-type")
                self._check_content_type(target, content_type, allowed_types)
                self._check_encoding(header_map)
                self._check_declared_length(target, header_map)

                raw = self._read_capped(response.stream, target, deadline)
                # The cap was applied to what arrived on the wire; it is applied
                # again to what a compressed body expands to, which is where a
                # decompression bomb would otherwise get in.
                body = decompress(
                    raw, header_map.get("content-encoding"), max_bytes=self.max_bytes
                )
        except _FetchRefusal:
            raise
        except BlockedURL as exc:
            # A refusal discovered inside a helper (a decompression bomb, say) is
            # still a refusal: it keeps its code and its reason.
            raise _FetchRefusal(exc.code, exc.reason, detail=exc.detail) from exc
        except Exception as exc:  # noqa: BLE001 - translated by the caller
            if _is_timeout(exc):
                raise _FetchRefusal(
                    CODE_TIMEOUT,
                    (
                        f"{target.url} did not answer within "
                        f"{self.total_timeout:g}s (connect {self.connect_timeout:g}s)"
                    ),
                ) from exc
            raise
        finally:
            try:
                pool.close()
            except Exception:  # noqa: BLE001 - closing must never mask the reason
                pass

        return status, header_map, body

    @staticmethod
    def _check_content_type(
        target: ResolvedTarget, content_type: str | None, allowed_types: frozenset[str]
    ) -> None:
        """Rule 7. An unlabelled or unexpected type is refused, not guessed at."""
        if not content_type:
            raise _FetchRefusal(
                CODE_CONTENT_TYPE_NOT_ALLOWED,
                (
                    f"{target.url} returned no Content-Type; only "
                    f"{', '.join(sorted(allowed_types))} are read"
                ),
            )
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type not in allowed_types:
            raise _FetchRefusal(
                CODE_CONTENT_TYPE_NOT_ALLOWED,
                (
                    f"{target.url} is {media_type!r}; only "
                    f"{', '.join(sorted(allowed_types))} are read"
                ),
                detail={"content_type": media_type, "allowed": sorted(allowed_types)},
            )

    @staticmethod
    def _check_encoding(header_map: dict[str, str]) -> None:
        encoding = (header_map.get("content-encoding") or "identity").strip().lower()
        if encoding not in ("", "identity", "gzip", "x-gzip", "deflate"):
            raise _FetchRefusal(
                CODE_CONTENT_ENCODING_NOT_ALLOWED,
                f"the response is {encoding!r}-encoded, which this fetcher does not decode",
                detail={"content_encoding": encoding},
            )

    def _check_declared_length(
        self, target: ResolvedTarget, header_map: dict[str, str]
    ) -> None:
        """Refuse an oversized body from its own Content-Length, before reading."""
        declared = header_map.get("content-length")
        if declared is None:
            return
        try:
            size = int(declared)
        except ValueError:
            return
        if size > self.max_bytes:
            raise _FetchRefusal(
                CODE_BODY_TOO_LARGE,
                (
                    f"{target.url} declares {size} bytes; the limit is "
                    f"{self.max_bytes}"
                ),
                detail={"bytes": size, "limit": self.max_bytes},
            )

    def _read_capped(
        self, stream: Iterable[bytes], target: ResolvedTarget, deadline: float
    ) -> bytes:
        """Rule 5 and rule 6: stream, cap, and abandon a stalled server.

        The body is never accumulated past ``max_bytes``. The deadline is
        re-checked between chunks, so a server that trickles bytes cannot hold
        the connection open past it; a single stalled read is bounded by the read
        timeout, which is itself capped at the time left in the budget.
        """
        chunks: list[bytes] = []
        total = 0
        for chunk in stream:
            if time.monotonic() > deadline:
                raise _FetchRefusal(
                    CODE_TIMEOUT,
                    f"{target.url} was still sending after {self.total_timeout:g}s",
                )
            if not chunk:
                continue
            total += len(chunk)
            if total > self.max_bytes:
                raise _FetchRefusal(
                    CODE_BODY_TOO_LARGE,
                    (
                        f"{target.url} sent more than {self.max_bytes} bytes; "
                        "the transfer was aborted"
                    ),
                    detail={"limit": self.max_bytes},
                )
            chunks.append(chunk)
        return b"".join(chunks)

    # ------------------------------------------------------------------ results
    def _refuse(
        self,
        requested: str,
        hops: list[str],
        url: str,
        code: str,
        reason: str,
        started: float,
        *,
        detail: dict | None = None,
        hop: int = 0,
        connect_ip: str | None = None,
        http_status: int | None = None,
    ) -> FetchResult:
        log.warning(
            "fetch refused",
            extra={
                "requested_url": requested,
                "url": url,
                "code": code,
                "reason": reason,
                "hop": hop,
                "detail": detail or {},
            },
        )
        return FetchResult(
            url=requested,
            status="blocked",
            reason=f"refused: {reason}",
            code=code,
            http_status=http_status,
            final_url=url,
            connect_ip=connect_ip,
            hops=list(hops),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            error=reason,
        )

    def _error(
        self,
        requested: str,
        hops: list[str],
        url: str,
        exc: Exception,
        started: float,
        *,
        connect_ip: str | None = None,
    ) -> FetchResult:
        code = CODE_TIMEOUT if _is_timeout(exc) else CODE_CONNECT_FAILED
        reason = f"{type(exc).__name__}: {exc}"
        log.warning(
            "fetch failed",
            extra={"requested_url": requested, "url": url, "code": code, "reason": reason},
        )
        return FetchResult(
            url=requested,
            status="error",
            reason=f"could not be fetched: {reason}",
            code=code,
            final_url=url,
            connect_ip=connect_ip,
            hops=list(hops),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            error=reason,
        )


class _FetchRefusal(Exception):
    """Internal: a refusal discovered mid-hop, before a FetchResult exists."""

    def __init__(self, code: str, reason: str, *, detail: dict | None = None, http_status: int | None = None) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.detail = detail or {}
        self.http_status = http_status


def _is_timeout(exc: Exception) -> bool:
    return isinstance(
        exc,
        (httpcore.ConnectTimeout, httpcore.ReadTimeout, httpcore.WriteTimeout, httpcore.PoolTimeout, socket.timeout, TimeoutError),
    )


def decompress(body: bytes, encoding: str | None, *, max_bytes: int) -> bytes:
    """Decode a gzip/deflate body with a cap on the decompressed size.

    A decompression bomb is the same problem as an oversized body, one layer
    down: 1 MB of gzip expands to roughly a thousand times that. The decompressor
    is given ``max_length`` and whatever is left over after the cap is **refused**
    rather than truncated: half a document is not a source, and silently passing
    one on would be the same failure as inventing content.

    ``zlib.decompress``'s third positional argument is a buffer hint, not a cap,
    which is why this uses a decompress object instead.
    """
    if not encoding or encoding in ("identity", ""):
        return body
    encoding = encoding.lower()
    wbits = 16 + zlib.MAX_WBITS if encoding in ("gzip", "x-gzip") else zlib.MAX_WBITS

    def _decode(window: int) -> bytes:
        obj = zlib.decompressobj(window)
        out = obj.decompress(body, max_bytes)
        if obj.unconsumed_tail:
            raise BlockedURL(
                CODE_BODY_TOO_LARGE,
                (
                    f"the {encoding}-compressed body expands past {max_bytes} "
                    "bytes; it was refused rather than truncated"
                ),
                {"limit": max_bytes, "content_encoding": encoding},
            )
        if not obj.eof:
            # A complete gzip stream ends with a trailer. A stream cut short
            # leaves eof false with an empty tail, which the old check accepted
            # as a successful body: 2 KB of a 200 KB page looked like a source.
            raise BlockedURL(
                CODE_BODY_UNREADABLE,
                f"the {encoding}-compressed body ended before the stream was complete",
                {"content_encoding": encoding},
            )
        return out

    try:
        return _decode(wbits)
    except zlib.error as first:
        try:  # a raw deflate stream, which some servers send for 'deflate'
            return _decode(-zlib.MAX_WBITS)
        except zlib.error:
            # Not compressed, or corrupt. Refuse it: returning a prefix of the
            # compressed bytes as page text is worse than refusing, and the
            # module promises "refused rather than truncated".
            raise BlockedURL(
                CODE_BODY_UNREADABLE,
                f"the body was labelled {encoding} but could not be decoded",
                {"content_encoding": encoding, "error": str(first)},
            ) from first
