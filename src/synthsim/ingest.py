"""SeedIngestor: accepts text, product sheets, URLs, videos and uploads.

**What changed, and why.** This module used to store URLs and never fetch them,
and ``tests/test_ingest.py`` enforced that structurally. The product now needs
the opposite: a user supplies a link or a video and expects the panel to be given
what is on it. That rule has been replaced by a narrower one, which is the one
this module and its tests now encode:

* **In this module, nothing is fetched, ever.** There is still no HTTP client
  imported here and no code path that opens a socket. ``from_url`` and
  ``from_youtube`` record a plan for a source; they do not retrieve it.
* **Fetching happens in exactly one place**, :mod:`synthsim.fetcher`, behind the
  guard that refuses non-http schemes and every non-public address, re-validates
  each redirect hop, caps the body and applies a content-type allowlist.
* **Nothing is fetched until the user has been shown it and switched it on.** The
  flow is inspect, then enable, then fetch. The worker is what hydrates, not the
  ingest path.

Extraction that needs no network (an uploaded PDF or text file) *does* happen
here, because the user has already handed over those bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .extract import (
    DEFAULT_MAX_CHARS,
    ExtractedText,
    ExtractionError,
    decode_upload,
    document_to_text,
    html_to_text,
    pdf_to_text,
)
from .schemas import SeedItem

#: Fields permitted in a structured product sheet. Kept flat and primitive so
#: sheets stay inspectable and diffable.
_ALLOWED_SHEET_SCALARS = (str, int, float, bool, type(None))


class IngestError(ValueError):
    """Raised when supplied seed material cannot be normalised."""


def _stable_id(prefix: str, payload: str) -> str:
    return f"{prefix}_{hashlib.sha256(payload.encode()).hexdigest()[:12]}"


class SeedIngestor:
    """Normalises seed material into :class:`SeedItem` objects.

    Accepts a JSON-ish payload::

        {
          "texts":          ["...", {"text": "...", "label": "..."}],
          "product_sheets": [{"name": "...", "price": 12.0, ...}],
          "urls":           ["https://example.com/listing",
                             {"url": "...", "label": "..."}]
        }
    """

    def __init__(self, allow_urls: bool = True) -> None:
        self.allow_urls = allow_urls

    # ------------------------------------------------------------------ parts
    def from_text(self, text: str, label: str | None = None) -> SeedItem:
        text = (text or "").strip()
        if not text:
            raise IngestError("text seed must be non-empty")
        return SeedItem(
            id=_stable_id("txt", text),
            kind="text",
            text=text,
            label=label,
        )

    def from_product_sheet(
        self, sheet: dict[str, Any], label: str | None = None
    ) -> SeedItem:
        if not isinstance(sheet, dict) or not sheet:
            raise IngestError("product sheet must be a non-empty mapping")
        for key, value in sheet.items():
            if not isinstance(key, str):
                raise IngestError(f"product sheet keys must be strings, got {key!r}")
            if isinstance(value, (list, dict)):
                # Nested structures are allowed but must be JSON-serialisable
                # and are stored verbatim.
                try:
                    json.dumps(value)
                except (TypeError, ValueError) as exc:
                    raise IngestError(f"field {key!r} is not JSON-serialisable") from exc
            elif not isinstance(value, _ALLOWED_SHEET_SCALARS):
                raise IngestError(
                    f"field {key!r} has unsupported type {type(value).__name__}"
                )
        canonical = json.dumps(sheet, sort_keys=True, separators=(",", ":"))
        return SeedItem(
            id=_stable_id("sheet", canonical),
            kind="product_sheet",
            structured=dict(sheet),
            label=label or str(sheet.get("name") or sheet.get("title") or "product"),
        )

    def from_url(self, url: str, label: str | None = None) -> SeedItem:
        """Record a URL as a source **to be reviewed and, if enabled, fetched**.

        No network request is made here, and none may be: the fetch happens in
        the worker, through :class:`synthsim.fetcher.GuardedFetcher`, after the
        user has seen this source in ``POST /seeds/inspect`` and left it on.
        """
        if not self.allow_urls:
            raise IngestError("URL seeds are disabled by configuration")
        url = (url or "").strip()
        if not url:
            raise IngestError("url seed must be non-empty")
        if not (url.startswith("http://") or url.startswith("https://")):
            raise IngestError(f"url seed must be http(s), got {url!r}")
        return SeedItem(
            id=_stable_id("url", url),
            kind="url",
            url=url,
            label=label or url,
            # Explicit: nothing has been retrieved, and the policy is named.
            structured={"fetched": False, "fetch_policy": "guarded_fetch_on_enable"},
            status="planned",
            reason="waiting to be fetched; the fetcher checks the address first",
        )

    def from_youtube(self, url: str, label: str | None = None) -> SeedItem:
        """Record a YouTube video as a source to review and fetch.

        The video page itself is checked by the guard when it is fetched; the
        caption track is retrieved by yt-dlp when it is installed (see
        :func:`synthsim.extract.youtube_to_text`).
        """
        if not self.allow_urls:
            raise IngestError("URL seeds are disabled by configuration")
        url = (url or "").strip()
        if not url:
            raise IngestError("youtube seed must be non-empty")
        if not (url.startswith("http://") or url.startswith("https://")):
            raise IngestError(f"youtube seed must be http(s), got {url!r}")
        return SeedItem(
            id=_stable_id("yt", url),
            kind="youtube",
            url=url,
            label=label or url,
            structured={"fetched": False, "fetch_policy": "guarded_fetch_on_enable"},
            status="planned",
            reason="waiting to be fetched; captions are used when the video has them",
        )

    def extract_web_page(
        self, data: bytes, *, content_type: str | None = None, max_chars: int = DEFAULT_MAX_CHARS
    ) -> ExtractedText:
        """Readable text from a fetched page. Pure: no network, no state."""
        return html_to_text(data, content_type=content_type, max_chars=max_chars)

    def extract_pdf(
        self, data: bytes, *, max_chars: int = DEFAULT_MAX_CHARS
    ) -> ExtractedText:
        """Text from a fetched PDF."""
        return pdf_to_text(data, max_chars=max_chars)

    def from_document(
        self,
        entry: dict[str, Any],
        *,
        filename: str | None = None,
        max_bytes: int,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> SeedItem:
        """Accept an uploaded document, as base64 bytes or as ready text.

        Extraction happens here rather than in the worker because there is
        nothing to fetch: the bytes came with the request. A file that cannot be
        read raises :class:`IngestError`, which the caller turns into a source
        with a reason rather than a failed request.
        """
        if not isinstance(entry, dict):
            raise IngestError(f"unsupported document entry: {type(entry).__name__}")
        name = filename or str(entry.get("filename") or entry.get("name") or "upload")

        if entry.get("content_base64"):
            try:
                data = decode_upload(str(entry["content_base64"]), max_bytes=max_bytes)
            except ExtractionError as exc:
                raise IngestError(str(exc)) from exc
            try:
                extracted = document_to_text(
                    data,
                    filename=name,
                    content_type=entry.get("content_type"),
                    max_chars=max_chars,
                )
            except ExtractionError as exc:
                raise IngestError(str(exc)) from exc
        elif isinstance(entry.get("text"), str) and entry["text"].strip():
            text = entry["text"]
            if len(text.encode("utf-8")) > max_bytes:
                raise IngestError(
                    f"{name} is {len(text.encode('utf-8'))} bytes; the limit is {max_bytes}"
                )
            extracted = ExtractedText(text=text.strip(), notes=[f"uploaded file: {name}"])
        else:
            raise IngestError(
                f"{name} carries neither 'content_base64' nor 'text'; there is nothing to read"
            )

        # A file with no readable text is a refused upload with a reason, not a
        # SeedItem. Constructing one here raised ValidationError from the
        # pdf/document validator, which neither caller caught, so a scanned PDF
        # or an empty .txt became a 500 on /seeds/inspect.
        text = (extracted.text or "").strip()
        if not text:
            detail = "; ".join(extracted.notes) if extracted.notes else "no text was found"
            raise IngestError(f"{name} produced no readable text: {detail}")

        digest = hashlib.sha256(
            (name + "\x00").encode() + text.encode("utf-8")
        ).hexdigest()[:12]
        kind = "pdf" if (extracted.meta.get("pages") or name.lower().endswith(".pdf")) else "document"
        return SeedItem(
            id=f"doc_{digest}",
            kind=kind,
            text=text,
            label=name,
            structured={
                "filename": name,
                "fetched": False,
                "fetch_policy": "local_only",
                "source_meta": extracted.meta,
            },
            status="ok",
            reason="read locally from the uploaded file; nothing is fetched for an upload",
            notes=list(extracted.notes),
            error=None,
        )

    # ------------------------------------------------------------------ whole
    def ingest(self, payload: dict[str, Any]) -> list[SeedItem]:
        """Normalise a full seed payload into an ordered, de-duplicated list.

        Still makes no network call for any of these kinds. Uploaded documents
        are handled by :class:`synthsim.sources.SourceGatherer`, which knows the
        configured size cap; this method has no settings to consult.
        """
        if not isinstance(payload, dict):
            raise IngestError("seed payload must be a mapping")

        items: list[SeedItem] = []

        for entry in payload.get("texts", []) or []:
            if isinstance(entry, str):
                items.append(self.from_text(entry))
            elif isinstance(entry, dict):
                items.append(self.from_text(entry.get("text", ""), entry.get("label")))
            else:
                raise IngestError(f"unsupported text entry: {type(entry).__name__}")

        for entry in payload.get("product_sheets", []) or []:
            if isinstance(entry, dict):
                items.append(self.from_product_sheet(entry, entry.get("label")))
            else:
                raise IngestError(
                    f"unsupported product_sheet entry: {type(entry).__name__}"
                )

        for entry in payload.get("urls", []) or []:
            if isinstance(entry, str):
                items.append(self.from_url(entry))
            elif isinstance(entry, dict):
                items.append(self.from_url(entry.get("url", ""), entry.get("label")))
            else:
                raise IngestError(f"unsupported url entry: {type(entry).__name__}")

        for entry in payload.get("youtube", []) or []:
            if isinstance(entry, str):
                items.append(self.from_youtube(entry))
            elif isinstance(entry, dict):
                items.append(
                    self.from_youtube(entry.get("url", ""), entry.get("label"))
                )
            else:
                raise IngestError(f"unsupported youtube entry: {type(entry).__name__}")

        # De-duplicate by id, preserving first-seen order.
        seen: set[str] = set()
        unique: list[SeedItem] = []
        for item in items:
            if item.id in seen:
                continue
            seen.add(item.id)
            unique.append(item)

        if not unique:
            raise IngestError("seed payload produced no usable seed items")
        return unique

    def ingest_file(self, path: str | Path) -> list[SeedItem]:
        """Load a JSON or YAML seed payload from disk and ingest it."""
        path = Path(path)
        raw = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            payload = yaml.safe_load(raw)
        else:
            payload = json.loads(raw)
        return self.ingest(payload)


def summarize_seeds(items: Iterable[SeedItem]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.kind] = counts.get(item.kind, 0) + 1
    return counts
