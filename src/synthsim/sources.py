"""SourceGatherer: plan, inspect and hydrate the material a run is built from.

The shape of the flow, which is the answer to "okay, this is where we are going
to get our info":

1. **plan**: turn a seeds payload into sources, with no network access at all.
   Uploaded documents are extracted here (that is local work), texts and product
   sheets are taken as given, and URL-ish sources are recorded as ``planned``.
2. **inspect**: ``POST /seeds/inspect``. With ``fetch: true`` it fetches the
   planned sources and fills in their text, status, character count and reason;
   with ``fetch: false`` it runs only the checks that need no connection. Either
   way it returns the list the user reviews and toggles.
3. **hydrate**: at run time, in the worker, fetch the sources the user enabled
   and hand the extracted text to the engine.

Nothing here fetches anything a user has not been shown and enabled. Step 1 and
step 2-with-``fetch: false`` make no outbound call at all, which
``tests/test_ingest.py`` asserts by making every HTTP entry point explode.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any, Iterable

from . import config as config_module
from .extract import ExtractionError, youtube_to_text, youtube_video_id
from .fetcher import GuardedFetcher
from .ingest import IngestError, SeedIngestor, _stable_id
from .interfaces import SearchAdapter
from .knowledge import KnowledgeCache, page_cache_key
from .models import KNOWLEDGE_PAGE_EXTRACT, KNOWLEDGE_SOURCE_BRAVE, KNOWLEDGE_SOURCE_USER
from .schemas import SeedItem, SourceSummary

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

#: How much of a source's text a preview carries. Enough to recognise the page,
#: short enough that a 50-source review list is still a list.
PREVIEW_CHARS = 240

#: The keys a seeds payload may carry. ``youtube`` and ``documents`` are
#: additions to the brief's ``texts``/``product_sheets``/``urls``: the brief asks
#: for YouTube links and for user-attached files, and neither fits the other
#: three keys.
SEED_KEYS = ("texts", "product_sheets", "urls", "youtube", "documents")


#: What will be done with a fetchable source, said in the source's own reason.
#: This is the sentence the user shows a client, so it says what will be read,
#: not just that something will be read.
PLAN_NOTES = {
    "web_page": (
        "the page's readable text will be extracted; scripts, styles and "
        "navigation are stripped"
    ),
    "pdf": "the PDF's text layer will be extracted",
    "youtube": (
        "the caption track will be used when the video has one; otherwise only "
        "the title and description are, and the notes say which"
    ),
}


def plan_reason(kind: str, where: str) -> str:
    note = PLAN_NOTES.get(kind)
    return f"would be fetched from {where}" + (f"; {note}" if note else "")


def normalize_preview(text: str | None, limit: int = PREVIEW_CHARS) -> str | None:
    """One short, single-paragraph excerpt for the review list."""
    if not text:
        return None
    collapsed = " ".join(text.split())
    if not collapsed:
        return None
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


class Source:
    """A source under review, plus the text once there is any.

    Deliberately not a Pydantic model: this is the working object, and the wire
    shape is :class:`~synthsim.schemas.SourceSummary`. Keeping them apart means
    the review response cannot accidentally serialise 40,000 characters of
    extracted page text.
    """

    __slots__ = (
        "id",
        "kind",
        "label",
        "origin",
        "status",
        "text",
        "url",
        "error",
        "reason",
        "notes",
        "meta",
    )

    def __init__(
        self,
        *,
        id: str,
        kind: str,
        label: str,
        origin: str = "user",
        status: str = "ok",
        text: str | None = None,
        url: str | None = None,
        error: str | None = None,
        reason: str = "",
        notes: Iterable[str] = (),
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.id = id
        self.kind = kind
        self.label = label
        self.origin = origin
        self.status = status
        self.text = text
        self.url = url
        self.error = error
        self.reason = reason
        self.notes = list(notes)
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ views
    @property
    def chars(self) -> int:
        return len(self.text or "")

    @property
    def needs_fetch(self) -> bool:
        return (
            self.kind in ("url", "web_page", "pdf", "youtube")
            and bool(self.url)
            and not (self.text or "").strip()
        )

    @property
    def can_disable(self) -> bool:
        """Whether the user has anything to toggle.

        A source that came back ``ok`` can be turned off. A ``planned`` source
        can be left off (it is not fetched until it is enabled), so it is
        toggleable too. A refused or failed source is not used either way, and
        offering a switch for it would imply it could be made to work.
        """
        return self.status in ("ok", "planned")

    def default_enabled(self) -> bool:
        """What the toggle starts as.

        A ``planned`` source is one the caller supplied and the run will fetch,
        and ``select_sources(None)`` includes it. The review therefore has to
        show it on as well: it used to be shown off while the run used it, which
        is exactly the "a source the user saw switched off was fetched" defect
        the inspect flow exists to prevent.
        """
        if self.status == "planned":
            return True
        return self.status == "ok" and bool((self.text or "").strip())

    def summary(self, *, enabled: bool) -> SourceSummary:
        return SourceSummary(
            id=self.id,
            kind=self.kind,
            label=self.label,
            origin=self.origin,
            status=self.status,
            preview=normalize_preview(self.text),
            chars=self.chars,
            error=self.error,
            reason=self.reason,
            enabled=enabled,
            can_disable=self.can_disable,
            url=self.url,
            notes=list(self.notes),
        )

    def to_seed_item(self, *, structured_extra: dict[str, Any] | None = None) -> SeedItem:
        """The engine-facing shape. ``text`` is what the panel will actually see."""
        structured = dict(structured_extra or {})
        if self.meta:
            structured.setdefault("source_meta", self.meta)
        if self.notes:
            structured.setdefault("source_notes", list(self.notes))
        return SeedItem(
            id=self.id,
            kind=self.kind,  # type: ignore[arg-type]
            text=self.text,
            url=self.url,
            structured=structured,
            label=self.label,
            origin=self.origin,  # type: ignore[arg-type]
            status=self.status,  # type: ignore[arg-type]
            preview=normalize_preview(self.text),
            chars=self.chars,
            reason=self.reason,
            notes=list(self.notes),
            error=self.error,
        )

    @classmethod
    def from_seed_item(cls, item: SeedItem) -> "Source":
        meta = {}
        if isinstance(item.structured, dict):
            meta = dict(item.structured.get("source_meta") or {})
        return cls(
            id=item.id,
            kind=item.kind,
            label=item.label or item.url or item.kind,
            origin=item.origin,
            status=item.status,
            text=item.text,
            url=item.url,
            error=item.error,
            reason=item.reason,
            notes=item.notes,
            meta=meta,
        )


class SourceGatherer:
    """Plans, inspects and hydrates the sources of one run.

    Constructed per call rather than cached: settings are read lazily everywhere
    else in this service, and a cached gatherer would freeze whatever the
    environment happened to look like when it was built.

    The knowledge cache
    -------------------
    Two kinds of external call happen here, and both are cached:

    * **search**, through :func:`synthsim.search.build_search`, so a repeat of the
      same query does not spend the Brave key again;
    * **a page fetch**, as a ``page_extract`` entry keyed on the URL, so a second
      run that needs the same page does not fetch and parse it again.

    Given a ``session``, the cache writes join that transaction and are committed
    by the caller. That matters on SQLite, where a second writer is blocked while
    a transaction is open, and it is why the run path hands its session in.
    """

    def __init__(
        self,
        settings: config_module.Settings | None = None,
        *,
        fetcher: GuardedFetcher | None = None,
        search: SearchAdapter | None = None,
        ingestor: SeedIngestor | None = None,
        session: Session | None = None,
        run_id: str | None = None,
    ) -> None:
        self._settings = settings
        self._fetcher = fetcher
        self._search = search
        self._session = session
        self.run_id = run_id
        self.ingestor = ingestor or SeedIngestor()

    @property
    def settings(self) -> config_module.Settings:
        return self._settings or config_module.get_settings()

    @property
    def cache(self) -> KnowledgeCache:
        return KnowledgeCache(self.settings, session=self._session, run_id=self.run_id)

    @property
    def fetcher(self) -> GuardedFetcher:
        if self._fetcher is None:
            self._fetcher = GuardedFetcher.from_settings(self.settings)
        return self._fetcher

    @property
    def search(self) -> SearchAdapter:
        if self._search is None:
            from .search import build_search

            # Through the knowledge cache: the provider is the thing we are
            # trying not to pay twice for.
            self._search = build_search(self.settings, cache=self.cache)
        return self._search

    # ------------------------------------------------------------------ plan
    def plan(self, payload: dict[str, Any] | None, *, search_query: str | None = None) -> list[Source]:
        """Every source a payload describes. **Makes no network call.**

        Uploaded documents *are* decoded and extracted here, because that is
        local work and there is nothing to review about it: the file the user
        attached is the file they will get.
        """
        payload = payload or {}
        sources: list[Source] = []

        for entry in payload.get("texts", []) or []:
            if isinstance(entry, str):
                item = self.ingestor.from_text(entry)
            elif isinstance(entry, dict):
                item = self.ingestor.from_text(entry.get("text", ""), entry.get("label"))
            else:
                raise IngestError(f"unsupported text entry: {type(entry).__name__}")
            sources.append(
                Source(
                    id=item.id,
                    kind="text",
                    label=item.label or "text",
                    text=item.text,
                    reason="supplied directly by the user as text; nothing is fetched",
                )
            )

        for entry in payload.get("product_sheets", []) or []:
            if not isinstance(entry, dict):
                raise IngestError(
                    f"unsupported product_sheet entry: {type(entry).__name__}"
                )
            item = self.ingestor.from_product_sheet(entry, entry.get("label"))
            rendered = "\n".join(
                f"{key}: {value}" for key, value in sorted(item.structured.items())
            )
            sources.append(
                Source(
                    id=item.id,
                    kind="product_sheet",
                    label=item.label or "product sheet",
                    text=rendered,
                    meta={"fields": sorted(item.structured)},
                    reason="supplied directly by the user as a product sheet",
                )
            )

        for entry in payload.get("urls", []) or []:
            url, label = _url_entry(entry, "url")
            item = self.ingestor.from_url(url, label)
            kind = _guess_url_kind(url)
            sources.append(
                Source(
                    id=item.id,
                    kind=kind,
                    label=item.label or url,
                    status="planned",
                    url=url,
                    reason=plan_reason(kind, url),
                )
            )

        for entry in payload.get("youtube", []) or []:
            url, label = _url_entry(entry, "youtube")
            item = self.ingestor.from_youtube(url, label)
            sources.append(
                Source(
                    id=item.id,
                    kind="youtube",
                    label=item.label or url,
                    status="planned",
                    url=url,
                    reason=plan_reason("youtube", url),
                )
            )

        for entry in payload.get("documents", []) or []:
            if not isinstance(entry, dict):
                raise IngestError(
                    f"unsupported document entry: {type(entry).__name__}"
                )
            sources.append(self._plan_document(entry))

        # De-duplicate by id, preserving first-seen order, exactly as the
        # ingestor does. A source sent twice is one source.
        seen: set[str] = set()
        unique: list[Source] = []
        for source in sources:
            if source.id in seen:
                continue
            seen.add(source.id)
            unique.append(source)

        if search_query:
            # Search results are appended after the user's sources; two provider
            # hits with the same URL share an id, and RunSpec rejects duplicate
            # ids, so the run failed with a 422 after a review that showed the
            # duplicate. De-duplicate across both groups.
            seen_ids = {source.id for source in unique}
            for source in self._search_sources(search_query):
                if source.id in seen_ids:
                    continue
                seen_ids.add(source.id)
                unique.append(source)

        if not unique:
            raise IngestError("seed payload produced no usable sources")
        return unique

    def _plan_document(self, entry: dict[str, Any]) -> Source:
        """Extract an uploaded document. Local only: nothing is fetched."""
        filename = str(entry.get("filename") or entry.get("name") or "upload")
        max_bytes = int(getattr(self.settings, "max_document_bytes", 800_000))
        try:
            item = self.ingestor.from_document(
                entry,
                filename=filename,
                max_bytes=max_bytes,
                max_chars=int(getattr(self.settings, "extract_max_chars", 40_000)),
            )
        except (IngestError, ExtractionError) as exc:
            # A refused upload is a source with a reason, not an exception: the
            # review list has to be able to show the user why their file was not
            # accepted alongside everything else.
            digest = hashlib.sha256(
                (filename + str(entry.get("content_base64") or entry.get("text"))[:4096]).encode()
            ).hexdigest()[:12]
            return Source(
                id=f"doc_{digest}",
                kind="document",
                label=filename,
                status="error",
                error=str(exc),
                reason=f"the uploaded document could not be read: {exc}",
            )
        kind = "pdf" if item.kind == "pdf" else "document"
        chars = len(item.text or "")
        return Source(
            id=item.id,
            kind=kind,
            label=filename,
            text=item.text,
            status="ok",
            url=None,
            notes=item.notes,
            meta=item.structured.get("source_meta") if item.structured else None,
            reason=(
                f"uploaded by the user and read locally ({chars} characters); "
                "nothing is fetched for an upload"
            ),
        )

    def _search_sources(self, query: str) -> list[Source]:
        adapter = self.search
        if not adapter.enabled:
            return []
        try:
            results = adapter.search(query, limit=int(getattr(self.settings, "search_max_results", 5)))
        except Exception:  # noqa: BLE001 - a search failure must not lose the payload
            log.exception("the search adapter failed for query %r", query)
            return []
        out: list[Source] = []
        # Whether this adapter answered from the knowledge cache. Reported in
        # each source's reason, because "the provider was asked just now" and
        # "this came out of the database" are different facts about the material.
        from_cache = bool(getattr(adapter, "last_hit", False))
        for index, result in enumerate(results):
            text = "\n".join(
                part for part in [result.title, result.snippet] if part
            ).strip()
            key = result.url or text
            out.append(
                Source(
                    id=_stable_id("srch", f"{adapter.name}:{key}"),
                    kind="search_result",
                    label=result.title or (result.url or f"result {index + 1}"),
                    origin="search",
                    status="ok",
                    text=text,
                    url=result.url,
                    meta={
                        "provider": adapter.name,
                        "query": query,
                        "rank": index + 1,
                        "from_cache": from_cache,
                    },
                    reason=(
                        f"result {index + 1} of {len(results)} from the "
                        f"{adapter.name} search provider for the query {query!r}; "
                        "the snippet is the provider's, not the page's"
                        + (
                            " (served from the knowledge cache; no provider call "
                            "was made this time)"
                            if from_cache
                            else ""
                        )
                    ),
                )
            )
        return out

    # --------------------------------------------------------------- inspect
    def inspect(
        self,
        payload: dict[str, Any] | None,
        *,
        fetch: bool = True,
        search_query: str | None = None,
    ) -> tuple[list[Source], list[str]]:
        """Plan, then optionally fetch. Returns ``(sources, warnings)``.

        Read-only with respect to the database and the simulation: it starts no
        run and writes nothing.
        """
        sources = self.plan(payload, search_query=search_query)
        warnings: list[str] = []

        # The operator's kill switch applies here as well as in the worker.
        # It used to be checked only in ``hydrate_items``, so an operator who
        # set SEED_FETCH_URLS=false still had a public inspect endpoint that
        # fetched every URL and ran yt-dlp.
        if fetch and not bool(getattr(self.settings, "seed_fetch_urls", True)):
            warnings.append(
                "fetching is disabled by configuration (SEED_FETCH_URLS=false); "
                "sources are planned but not retrieved"
            )
            fetch = False

        for source in sources:
            if source.status == "error":
                warnings.append(f"{source.label}: {source.error}")
                continue
            if not source.needs_fetch:
                continue
            if not fetch:
                status, reason, _code = self.fetcher.probe(source.url or "")
                source.status = status
                if status == "blocked":
                    source.reason = reason
                    source.error = reason
                    warnings.append(f"{source.label} was refused: {reason}")
                else:
                    # The probe validates and reports the address it would
                    # connect to; the plan note says what would be read there.
                    address = reason.rsplit(" ", 1)[-1]
                    source.reason = plan_reason(source.kind, address)
                continue
            self.hydrate_source(source, use_cache=False)
            if source.status == "blocked":
                warnings.append(f"{source.label} was refused: {source.error}")
            elif source.status == "error":
                warnings.append(f"{source.label} could not be read: {source.error}")
            elif not (source.text or "").strip():
                warnings.append(f"{source.label} produced no readable text")

        if search_query and not self.search.enabled:
            warnings.append(self.search_unavailable_note())
        elif search_query and getattr(self.search, "last_error", None):
            # A provider failure was previously indistinguishable from "no
            # results": the adapter returned [] and the reason was dropped.
            warnings.append(
                "search could not be completed: "
                f"{getattr(self.search, 'last_error', 'the provider failed')}. "
                "No search sources were added; this is not an empty result set."
            )

        return sources, warnings

    def search_status(self, queries: list[str] | None = None) -> dict[str, Any]:
        """The ``search`` block of an inspect response.

        The **provider is not named**. Which company answers the query is an
        implementation detail that the customer did not choose, cannot change and
        does not benefit from knowing; what they need to know is what the agents
        are about to do. The provider's name is still reported by `/health` and in
        the logs, where an operator is the reader.
        """
        adapter = self.search
        # `enabled` only says an adapter is wired. A provider that is failing is
        # not available, and saying it is made an outage look like "no results".
        available = bool(adapter.enabled) and getattr(adapter, "last_error", None) is None
        note = (
            "the agents will search the web for material about your subject "
            "before the panel reacts, and what they find is added as sources you "
            "can switch off"
            if available
            else self.search_unavailable_note()
        )
        return {
            "available": available,
            "provider": adapter.name if adapter.name in ("brave", "null") else "null",
            "queries": list(queries or []),
            "note": note,
        }

    def search_unavailable_note(self) -> str:
        """Why search cannot be used. Never phrased as "no results".

        Deliberately says nothing about keys or environment variables. The people
        who need that are the people running the deployment, and they have the
        logs and `/health`; the person reading a wizard step needs to know what
        will happen to their run.
        """
        return (
            "search is unavailable: web search is switched off on this deployment, "
            "so the agents work only from the material you give them"
        )

    # ---------------------------------------------------------------- hydrate
    def hydrate_source(self, source: Source, *, use_cache: bool = True) -> Source:
        """Fetch and extract one source, in place. Never raises for a refusal.

        ``use_cache`` is ``False`` on the review path. ``/seeds/inspect`` shows
        the user what a fetch *would* produce, before they have decided to use it,
        and banking a page they then switch off is material nobody asked for. A
        run is where the user commits to the source, so a run is where the page
        extract is cached. Search is the other way round (see
        :attr:`search`): the Brave call is the thing being paid for, so it is read
        through the cache on every path, review included.
        """
        if not source.needs_fetch:
            return source

        url = source.url or ""
        if source.kind == "youtube":
            # Canonicalise to YouTube's own host before anything else. The
            # previous code probed whatever URL arrived and then handed that same
            # URL to yt-dlp, which resolves names and follows redirects itself:
            # a user URL on an arbitrary host could therefore reach a private
            # address that the guard had never checked. Only an id parsed from a
            # real YouTube URL is accepted, and the URL given to yt-dlp is built
            # from that id, so its host is not user-controlled.
            video_id = youtube_video_id(url)
            if video_id is None:
                source.status = "blocked"
                source.error = "not a YouTube URL"
                source.reason = (
                    "the source is marked as a video but the URL is not on "
                    "youtube.com or youtu.be"
                )
                return source
            canonical = f"https://www.youtube.com/watch?v={video_id}"
            target_status, target_reason, _code = self.fetcher.probe(canonical)
            if target_status == "blocked":
                source.status = "blocked"
                source.error = target_reason
                source.reason = target_reason
                log.warning(
                    "youtube source refused",
                    extra={"source_id": source.id, "url": url, "reason": target_reason},
                )
                return source
            try:
                extracted = youtube_to_text(
                    canonical,
                    max_chars=int(getattr(self.settings, "extract_max_chars", 40_000)),
                    socket_timeout=float(
                        getattr(self.settings, "fetch_total_timeout_seconds", 20.0)
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                source.status = "error"
                source.error = f"{type(exc).__name__}: {exc}"
                source.reason = f"the video could not be read: {source.error}"
                return source
            source.text = extracted.text
            source.notes = extracted.notes
            source.meta = dict(extracted.meta)
            if extracted.title:
                source.label = source.label or extracted.title
            source.status = "ok" if (extracted.text or "").strip() else "error"
            source.error = None if source.status == "ok" else "no text could be recovered"
            source.reason = "; ".join(extracted.notes) or "the video was read"
            return source

        if use_cache:
            cached = self._cached_page(url)
            if cached is not None:
                self._apply_page(source, cached, cached=True)
                return source

        result = self.fetcher.fetch(url)
        source.meta = dict(source.meta)
        source.meta.update(
            {
                "http_status": result.http_status,
                "content_type": result.content_type,
                "final_url": result.final_url,
                "connect_ip": result.connect_ip,
                "hops": result.hops,
                "bytes": len(result.body or b""),
            }
        )
        if result.status != "ok":
            source.status = result.status
            source.error = result.error or result.reason
            source.reason = result.reason
            return source

        # Lowercased: the fetcher's allowlist is case-insensitive, so a server
        # returning ``Application/PDF`` passed the guard and then reached the
        # HTML extractor, which stored the raw PDF bytes as page text.
        content_type = (result.content_type or "").lower()
        data = result.body or b""
        max_chars = int(getattr(self.settings, "extract_max_chars", 40_000))
        try:
            if (result.final_url or url).lower().endswith(".pdf") or "application/pdf" in content_type:
                extracted = self.ingestor.extract_pdf(data, max_chars=max_chars)
                source.kind = "pdf"
            else:
                extracted = self.ingestor.extract_web_page(
                    data, content_type=content_type, max_chars=max_chars
                )
                source.kind = "web_page"
        except (ExtractionError, IngestError) as exc:
            source.status = "error"
            source.error = str(exc)
            source.reason = f"the page was fetched but could not be read: {exc}"
            return source

        source.text = extracted.text
        source.notes = extracted.notes
        source.meta.update(dict(extracted.meta))
        if extracted.title:
            source.meta.setdefault("title", extracted.title)
        if extracted.description:
            source.meta.setdefault("description", extracted.description)
        source.status = "ok" if (extracted.text or "").strip() else "error"
        source.error = None if source.status == "ok" else "no readable text was found"
        source.reason = (
            f"fetched {'the PDF' if source.kind == 'pdf' else 'the page'} "
            f"({len(data)} bytes, HTTP {result.http_status} as {content_type}) and "
            f"extracted {source.chars} characters of text"
            + ("; " + "; ".join(extracted.notes) if extracted.notes else "")
        )
        if use_cache and source.status == "ok":
            self._store_page(source, url=url)
        return source

    # ------------------------------------------------------- the page cache
    def _cached_page(self, url: str) -> dict[str, Any] | None:
        """A fresh extracted page for this URL, or ``None``. Makes no request.

        The saving is real but it is a *trade*: the page is served from the cache
        for its TTL rather than being re-read, so what the panel sees is the page
        as it was when it was last fetched, and the reason says so.
        """
        entry = self.cache.get(KNOWLEDGE_PAGE_EXTRACT, page_cache_key(url))
        if entry is None:
            return None
        content = dict(entry.content or {})
        if not (content.get("text") or "").strip():
            return None
        return content

    def _store_page(self, source: Source, *, url: str) -> None:
        """Cache one extracted page, keyed on the URL that was fetched."""
        self.cache.store(
            KNOWLEDGE_PAGE_EXTRACT,
            page_cache_key(url),
            content={
                "url": url,
                "final_url": source.meta.get("final_url"),
                "kind": source.kind,
                "http_status": source.meta.get("http_status"),
                "content_type": source.meta.get("content_type"),
                "bytes": source.meta.get("bytes"),
                "title": source.meta.get("title"),
                "description": source.meta.get("description"),
                "text": source.text,
                "notes": list(source.notes),
                "meta": {
                    k: v
                    for k, v in source.meta.items()
                    if k
                    in (
                        "http_status",
                        "content_type",
                        "final_url",
                        "connect_ip",
                        "hops",
                        "bytes",
                        "title",
                        "description",
                    )
                },
            },
            scope={"url": url, "kind": source.kind, "origin": source.origin},
            source=(
                KNOWLEDGE_SOURCE_BRAVE if source.origin == "search" else KNOWLEDGE_SOURCE_USER
            ),
            source_urls=[url],
        )

    @staticmethod
    def _apply_page(source: Source, content: dict[str, Any], *, cached: bool) -> None:
        """Fill a source from a cached page extract."""
        source.text = content.get("text")
        source.notes = list(content.get("notes") or [])
        source.kind = content.get("kind") or source.kind
        source.meta = dict(source.meta)
        source.meta.update(content.get("meta") or {})
        if content.get("title"):
            source.meta.setdefault("title", content["title"])
        if content.get("description"):
            source.meta.setdefault("description", content["description"])
        source.status = "ok" if (source.text or "").strip() else "error"
        source.error = None if source.status == "ok" else "no readable text was found"
        source.reason = (
            f"served from the knowledge cache: this page was fetched earlier and "
            f"the extract was reused ({source.chars} characters, originally HTTP "
            f"{content.get('http_status')} as {content.get('content_type')}). "
            "Nothing was requested this time."
            if cached
            else source.reason
        )
        if content.get("title") and not (source.label or "").strip():
            source.label = str(content["title"])

    def hydrate_items(
        self, items: list[SeedItem]
    ) -> tuple[list[SeedItem], list[str]]:
        """Fetch and extract the sources of a run, just before the engine runs.

        Returns the items that are ready to be passed to the engine, and the
        warnings to attach to the trace. A source that cannot be fetched is
        **dropped** rather than passed on empty: an engine that is handed a
        source with no text will invent one.
        """
        settings = self.settings
        prepared: list[SeedItem] = []
        warnings: list[str] = []

        fetching_enabled = bool(getattr(settings, "seed_fetch_urls", True))

        for item in items:
            if not item.needs_fetch:
                prepared.append(item)
                continue
            if not fetching_enabled:
                # The one switch that turns the whole feature off. Sources stay
                # as references, and the trace says so rather than leaving the
                # reader to wonder why a page they enabled is not in the trace.
                warnings.append(
                    f"source {item.label or item.url} was not fetched: fetching is "
                    "disabled by configuration (SEED_FETCH_URLS=false)"
                )
                continue
            source = Source.from_seed_item(item)
            self.hydrate_source(source)
            if source.status != "ok" or not (source.text or "").strip():
                warnings.append(
                    f"source {item.label or item.url} was not used: {source.error or 'no text'}"
                )
                continue
            # ``fetched`` is flipped in the record the engine's material is built
            # from: a source that was retrieved must not still be labelled as one
            # that was not.
            prepared.append(
                source.to_seed_item(
                    structured_extra={
                        **item.structured,
                        "fetched": True,
                        "fetch_policy": "guarded_fetch_on_enable",
                        "http_status": source.meta.get("http_status"),
                        "content_type": source.meta.get("content_type"),
                        "final_url": source.meta.get("final_url"),
                    }
                )
            )

        if any(i.status == "ok" for i in prepared):
            log.info(
                "sources prepared",
                extra={
                    "sources": len(prepared),
                    "chars": sum(i.chars for i in prepared),
                    "max_source_bytes": settings.fetch_max_bytes,
                },
            )
        return prepared, warnings

    @staticmethod
    def summaries(
        sources: list[Source],
        *,
        enabled_ids: set[str] | None = None,
    ) -> list[SourceSummary]:
        """The wire shape, with each source's toggled state resolved.

        ``enabled_ids=None`` means "nothing was chosen yet", so each source takes
        its default: a source that came back ``ok`` is on.
        """
        out: list[SourceSummary] = []
        for source in sources:
            if enabled_ids is None:
                enabled = source.default_enabled()
            else:
                enabled = source.id in enabled_ids and source.can_disable
            out.append(source.summary(enabled=enabled))
        return out


def select_sources(
    sources: list["Source"], enabled_ids: list[str] | None
) -> list["Source"]:
    """Apply the toggle list to a planned set of sources.

    ``enabled_ids is None`` means the caller did not choose, so everything that
    can contribute is used: sources that already carry text, plus sources that
    are planned and will be fetched. A source that was refused or failed is
    never included either way, because there is nothing to include.

    An id that names no source raises, rather than being ignored: it means the
    client is working from a review that no longer matches the payload, and
    quietly running with fewer sources than the user asked for is the failure
    mode this whole feature exists to prevent.
    """
    if enabled_ids is None:
        return [s for s in sources if s.status in ("ok", "planned")]

    known = {s.id: s for s in sources}
    unknown = [sid for sid in enabled_ids if sid not in known]
    if unknown:
        raise ValueError(
            "enabled_source_ids names sources that are not in this payload: "
            + ", ".join(sorted(unknown)[:10])
        )
    chosen = {sid: known[sid] for sid in enabled_ids}
    ordered = [s for s in sources if s.id in chosen]
    dropped = [s for s in ordered if not s.can_disable]
    if dropped:
        raise ValueError(
            "these sources cannot be enabled: "
            + ", ".join(f"{s.id} ({s.status})" for s in dropped[:10])
        )
    return ordered


def _url_entry(entry: Any, field: str) -> tuple[str, str | None]:
    if isinstance(entry, str):
        return entry, None
    if isinstance(entry, dict):
        return str(entry.get("url") or ""), entry.get("label")
    raise IngestError(f"unsupported {field} entry: {type(entry).__name__}")


def _guess_url_kind(url: str) -> str:
    """What a URL will most likely be, before it has been fetched.

    A guess, and reported as one: the kind becomes ``web_page`` or ``pdf`` for
    real once the response's content type is known.
    """
    lowered = (url or "").lower().split("?", 1)[0].split("#", 1)[0]
    return "pdf" if lowered.endswith(".pdf") else "web_page"
