"""Extraction: bytes in, readable text out.

Everything here is pure: bytes in, an :class:`ExtractedText` out. No network, no
clock, no settings object. That keeps the hard part (parsing HTML, PDFs and
caption tracks) testable from fixtures, and keeps the egress rules in
:mod:`synthsim.fetcher` where they can be read in one place.

The one honesty rule this module enforces: **it never pretends to have something
it does not have.** A YouTube description is returned as a description, with a
note saying the transcript was unavailable, and never as a transcript. The
``notes`` list is the machine-readable version of that claim, and the UI shows it.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import re
import tempfile
import os
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

log = logging.getLogger(__name__)

#: Tags whose contents are never page text. ``nav``, ``header`` and ``footer``
#: are here because the brief asks for them by name: a scraped page that leads
#: with someone else's navigation menu is not context, it is noise.
SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "math",
        "iframe",
        "object",
        "embed",
        "form",
        "input",
        "button",
        "select",
        "option",
        "textarea",
        "nav",
        "header",
        "footer",
        "aside",
        "menu",
        "dialog",
        "figure",
        "video",
        "audio",
    }
)

#: Elements with no end tag. They must never increase the skip depth, or one
#: ``<input>`` in a search box silently swallows the rest of the document. This
#: was not hypothetical: it cost a real Wikipedia page its entire text.
VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

#: The only tags skipped when a page's own containers turn out to be unbalanced.
ALWAYS_SKIP = frozenset({"script", "style", "noscript", "template", "svg", "textarea"})

#: Tags that end a line when they open or close.
BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "li",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "tr",
        "td",
        "th",
        "table",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "pre",
        "br",
        "hr",
        "figcaption",
        "caption",
        "summary",
        "details",
        "address",
    }
)

DEFAULT_MAX_CHARS = 40_000
DEFAULT_MAX_PDF_PAGES = 150

YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
        "youtu.be",
    }
)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


@dataclass
class ExtractedText:
    """What was recovered from one source, and how honest it is about it."""

    text: str = ""
    title: str | None = None
    description: str | None = None
    #: Human-readable statements about what was and was not retrieved. These are
    #: shown to the user, so they are phrased for a person, not for a log.
    notes: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def chars(self) -> int:
        return len(self.text)


class ExtractionError(ValueError):
    """Raised when the bytes cannot be turned into text at all."""


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #


def charset_from_content_type(content_type: str | None) -> str | None:
    """The ``charset=`` parameter of a Content-Type header, if any."""
    if not content_type or ";" not in content_type:
        return None
    for part in content_type.split(";")[1:]:
        key, _, value = part.partition("=")
        if key.strip().lower() == "charset":
            return value.strip().strip('"').strip("'") or None
    return None


def decode_text(data: bytes, content_type: str | None = None) -> str:
    """Decode bytes as text, preferring the declared charset and never raising.

    The order is: the declared charset, a byte-order mark if one is present,
    UTF-8, then cp1252. cp1252 is the last named fallback because a mis-declared
    page on the web is far more often cp1252 than anything else, and because it
    *fails* on five byte values, so it cannot silently swallow every input the
    way latin-1 can. If none of them fit, UTF-8 with replacement characters is
    the answer: it is visibly wrong, which is the honest way to be wrong.
    """
    # A byte-order mark is definitive and outranks a declared charset: a
    # UTF-8-BOM body mislabelled iso-8859-1 decoded as "ï»¿cafÃ©", and a
    # UTF-16 body decoded as "ÿþc\x00a\x00f\x00é\x00". The docstring already
    # promised the BOM was honoured; the order did not.
    candidates: list[str] = []
    if data[:3] == b"\xef\xbb\xbf":
        candidates.append("utf-8-sig")
    elif data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        candidates.append("utf-16")
    charset = charset_from_content_type(content_type)
    if charset:
        candidates.append(charset)
    candidates += ["utf-8", "cp1252"]

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return data.decode(candidate)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #


class _Fragment(HTMLParser):
    """Collects the text of a short fragment of markup, dropping the tags.

    A search provider returns its snippet with the source page's markup in it:
    a real result from the search adapter came back as
    ``<strong>Yerbaé&#x27;s boldly flavored``. That is the provider's own snippet
    and the UI says so, but showing the tag and the entity is showing the
    plumbing. ``convert_charrefs`` decodes the entities, which is why this is an
    ``HTMLParser`` and not a regular expression.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def text(self) -> str:
        return " ".join(" ".join(self._chunks).split())


def strip_markup(markup: str | None) -> str:
    """The readable text of a fragment, with its tags and entities resolved.

    Never raises: a fragment that will not parse is returned with only its
    whitespace collapsed. A snippet is a nicety, and losing one because its angle
    brackets do not balance is not a failure worth propagating.
    """
    raw = markup or ""
    parser = _Fragment()
    try:
        parser.feed(raw)
        parser.close()
    except Exception as exc:  # noqa: BLE001 - malformed markup is normal
        log.debug("snippet parser gave up: %s", exc)
        return " ".join(raw.split())
    return parser.text()


class _ReadableHTML(HTMLParser):
    """Collects readable text, the title and the meta description.

    Written against the standard library rather than a parser library for the
    same reason the rest of this service avoids new dependencies for small jobs:
    the subset that matters here (skip these tags, break lines on those, take
    the title) is a hundred lines, and it is testable.
    """

    def __init__(self, skip_tags: frozenset[str] = SKIP_TAGS) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_tags = skip_tags
        self._skip_depth = 0
        self._open_skips: list[str] = []
        self._in_title = False
        self._chunks: list[str] = []
        self.title: str | None = None
        self.description: str | None = None
        self.lang: str | None = None

    # -- start tags --------------------------------------------------------
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._skip_tags:
            # A void element has no content, so it cannot open a skip region.
            if tag not in VOID_TAGS:
                self._skip_depth += 1
                self._open_skips.append(tag)
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
            return
        if tag == "html":
            for key, value in attrs:
                if key.lower() == "lang" and value:
                    self.lang = value
        if tag == "meta":
            attributes = {k.lower(): v for k, v in attrs if v is not None}
            name = (attributes.get("name") or attributes.get("property") or "").lower()
            if name in ("description", "og:description") and attributes.get("content"):
                self.description = self.description or attributes["content"].strip()
        if tag in BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in BLOCK_TAGS and not self._skip_depth:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._skip_tags:
            if tag in VOID_TAGS:
                return
            # Close the innermost matching region. An unmatched end tag is
            # ignored rather than decrementing a region it did not open.
            for index in range(len(self._open_skips) - 1, -1, -1):
                if self._open_skips[index] == tag:
                    del self._open_skips[index:]
                    self._skip_depth = len(self._open_skips)
                    break
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
            return
        if tag in BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not data:
            return
        if self._in_title:
            self.title = (self.title or "") + data
            return
        self._chunks.append(data)

    # -- result ------------------------------------------------------------
    @property
    def unclosed_skips(self) -> list[str]:
        """Skip regions left open at the end of the document.

        Real pages get this wrong, and an unclosed ``<nav>`` is indistinguishable
        from "the rest of the document is navigation" by this parser alone. The
        caller uses this to notice and recover, rather than returning a page's
        worth of nothing.
        """
        return list(self._open_skips)

    def text(self, max_chars: int = DEFAULT_MAX_CHARS) -> str:
        out: list[str] = []
        for line in "".join(self._chunks).splitlines():
            line = " ".join(line.split())
            if line:
                out.append(line)
        joined = "\n".join(out)
        if len(joined) > max_chars:
            joined = joined[:max_chars].rstrip() + "\n[...truncated]"
        return joined


def html_to_text(
    data: bytes, *, content_type: str | None = None, max_chars: int = DEFAULT_MAX_CHARS
) -> ExtractedText:
    """Strip a page down to readable text, its title and its description.

    If the page's own containers turn out to be unbalanced, the text is recovered
    by re-reading it with only ``script``, ``style`` and friends skipped. That
    keeps a page's worth of content from being lost to one unclosed ``<nav>``,
    and says in the notes that it happened.
    """
    markup = decode_text(data, content_type)
    parser = _ReadableHTML()
    try:
        parser.feed(markup)
        parser.close()
    except Exception as exc:  # noqa: BLE001 - malformed HTML is normal, not fatal
        log.debug("HTML parser gave up part way through: %s", exc)

    text = parser.text(max_chars)
    notes: list[str] = []
    if parser.unclosed_skips:
        retry = _ReadableHTML(skip_tags=ALWAYS_SKIP)
        try:
            retry.feed(markup)
            retry.close()
        except Exception:  # noqa: BLE001 - the first result is still usable
            retry = None  # type: ignore[assignment]
        if retry is not None:
            recovered = retry.text(max_chars)
            if len(recovered) > len(text):
                log.debug(
                    "recovered text from a page with unbalanced containers",
                    extra={"unclosed": parser.unclosed_skips[:5]},
                )
                notes.append(
                    "the page has unbalanced markup, so it was read without "
                    "skipping navigation and footer elements; some of the text "
                    "may be menu or boilerplate"
                )
                parser, text = retry, recovered

    title = " ".join((parser.title or "").split()) or None
    if title:
        notes.insert(0, f"page title: {title}")
    if not text:
        notes.append(
            "the page rendered to no readable text (it may need JavaScript to render)"
        )
    return ExtractedText(
        text=text,
        title=title,
        description=parser.description,
        notes=notes,
        meta={"lang": parser.lang} if parser.lang else {},
    )


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def pdf_to_text(
    data: bytes, *, max_pages: int = DEFAULT_MAX_PDF_PAGES, max_chars: int = DEFAULT_MAX_CHARS
) -> ExtractedText:
    """Extract text from a PDF with pypdf.

    A PDF that is a scan has no text layer, and pypdf honestly returns nothing
    for it. That is reported as a note rather than dressed up, because inventing
    content for a scanned brief would be worse than admitting it could not be
    read.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - pypdf is a declared dependency
        raise ExtractionError(
            "PDF text extraction needs the 'pypdf' package, which is not installed"
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - reported below
                raise ExtractionError(
                    "the PDF is encrypted and cannot be read without a password"
                ) from exc
        pages = list(reader.pages)
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises a wide range
        raise ExtractionError(f"could not read the PDF: {type(exc).__name__}: {exc}") from exc

    chunks: list[str] = []
    notes: list[str] = []
    used = 0
    for index, page in enumerate(pages):
        if index >= max_pages:
            notes.append(
                f"only the first {max_pages} of {len(pages)} pages were read"
            )
            break
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - one bad page must not lose the rest
            log.warning("could not extract text from page %d: %s", index + 1, exc)
            notes.append(f"page {index + 1} could not be read")
            continue
        if page_text.strip():
            chunks.append(page_text.strip())
            used += 1

    text = "\n\n".join(chunks)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[...truncated]"
    notes.insert(0, f"{len(pages)} page PDF, text extracted from {used}")
    if not text.strip():
        notes.append(
            "no text layer was found; this looks like a scanned PDF, so only "
            "the images are present and no text can be quoted from it"
        )
    return ExtractedText(text=text, notes=notes, meta={"pages": len(pages)})


# --------------------------------------------------------------------------- #
# Uploaded documents
# --------------------------------------------------------------------------- #


def looks_like_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def decode_upload(content_base64: str, *, max_bytes: int) -> bytes:
    """Decode a base64 upload, refusing anything over the cap.

    The cap is checked on the *decoded* length as well as the encoded one: a
    client that lies about the size in a filename does not get a free pass.
    """
    if not isinstance(content_base64, str) or not content_base64.strip():
        raise ExtractionError("the upload carried no content")
    try:
        data = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ExtractionError(f"the upload is not valid base64: {exc}") from exc
    if len(data) > max_bytes:
        raise ExtractionError(
            f"the upload is {len(data)} bytes; the limit is {max_bytes}"
        )
    return data


def document_to_text(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ExtractedText:
    """Turn an uploaded document into text: PDF by its magic bytes, else text."""
    if looks_like_pdf(data) or (content_type or "").lower().startswith("application/pdf"):
        result = pdf_to_text(data, max_chars=max_chars)
        if filename:
            result.notes.insert(0, f"uploaded file: {filename}")
        return result

    text = decode_text(data, content_type)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[...truncated]"
    notes = [f"uploaded file: {filename}"] if filename else []
    return ExtractedText(text=text.strip(), notes=notes, meta={"bytes": len(data)})


# --------------------------------------------------------------------------- #
# YouTube
# --------------------------------------------------------------------------- #


def youtube_video_id(url: str) -> str | None:
    """The 11-character video id from any of YouTube's URL shapes."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate if _VIDEO_ID_RE.match(candidate) else None
    # Exact hosts, not a suffix: ``endswith("youtube.com")`` accepted
    # ``notyoutube.com``, which is a different registrable domain.
    if host in YOUTUBE_HOSTS or host.endswith(".youtube-nocookie.com"):
        if parsed.path.rstrip("/") == "/watch":
            from urllib.parse import parse_qs

            values = parse_qs(parsed.query).get("v") or []
            candidate = values[0] if values else ""
            return candidate if _VIDEO_ID_RE.match(candidate) else None
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            candidate = parts[1]
            return candidate if _VIDEO_ID_RE.match(candidate) else None
    return None


def is_youtube_url(url: str) -> bool:
    try:
        host = (urlparse((url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in YOUTUBE_HOSTS


def parse_caption_track(data: bytes) -> str:
    """Read a caption file as plain text. Handles json3 and WebVTT."""
    raw = decode_text(data).strip()
    if not raw:
        return ""
    if raw.startswith("{") or raw.startswith("["):
        try:
            document = json.loads(raw)
        except ValueError:
            document = None
        if isinstance(document, dict) and "events" in document:
            lines: list[str] = []
            for event in document.get("events") or []:
                if not isinstance(event, dict):
                    continue
                segment_text = "".join(
                    str(seg.get("utf8", ""))
                    for seg in (event.get("segs") or [])
                    if isinstance(seg, dict)
                )
                segment_text = " ".join(segment_text.split())
                # json3 repeats the previous line while it is on screen; keeping
                # every repeat would triple the transcript.
                if segment_text and (not lines or lines[-1] != segment_text):
                    lines.append(segment_text)
            return "\n".join(lines)
    return _parse_vtt(raw)


_VTT_TAG_RE = re.compile(r"<[^>]+>")
_VTT_TIMESTAMP_RE = re.compile(r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->")
_VTT_CUE_RE = re.compile(r"^[A-Za-z0-9-]+/\d+$")


def _parse_vtt(raw: str) -> str:
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "WEBVTT":
            continue
        if stripped.startswith(("NOTE", "STYLE", "REGION", "Kind:", "Language:")):
            continue
        if _VTT_TIMESTAMP_RE.match(stripped):
            continue
        if _VTT_CUE_RE.match(stripped):
            continue
        cleaned = " ".join(_VTT_TAG_RE.sub("", stripped).split())
        if cleaned and (not lines or lines[-1] != cleaned):
            lines.append(cleaned)
    return "\n".join(lines)


def youtube_to_text(
    url: str,
    *,
    languages: tuple[str, ...] = ("en", "en-US", "en-GB", "en-orig"),
    max_chars: int = DEFAULT_MAX_CHARS,
    socket_timeout: float = 20.0,
    out_dir: str | None = None,
) -> ExtractedText:
    """Title, description and, when one exists, the caption track.

    **What this can and cannot get.** YouTube publishes no official transcript
    API. ``yt-dlp`` is used, because it is the only maintained way to reach the
    caption tracks, and it is an *optional* dependency: without it this returns
    the title and description and says so. With it, the caption track is used
    when one exists, and the notes say which kind it was (the video's own
    captions, or the auto-generated ones), because the two are different
    evidence. When no caption track exists at all, the description is returned
    as a description and the notes say it is not a transcript.
    """
    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError:
        return ExtractedText(
            notes=[
                "yt-dlp is not installed, so only the video page could be read; "
                "no transcript is available",
            ],
            meta={"yt_dlp": False},
        )

    notes: list[str] = []
    title: str | None = None
    description: str | None = None
    meta: dict[str, Any] = {"yt_dlp": True}
    transcript = ""
    transcript_kind: str | None = None

    with tempfile.TemporaryDirectory(prefix="synthsim-yt-") as workdir:
        options = {
            # No video or audio is ever downloaded: only the caption track.
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            # Named tracks rather than a wildcard: a wildcard here made yt-dlp
            # fetch several overlapping tracks for one video, which is how a run
            # of unrelated requests turns into an HTTP 429 from YouTube.
            "subtitleslangs": list(languages),
            "subtitlesformat": "json3/vtt/best",
            "outtmpl": os.path.join(workdir, "%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": socket_timeout,
            "retries": 1,
            "extract_flat": False,
        }
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
        except Exception as exc:  # noqa: BLE001 - yt-dlp raises its own hierarchy
            notes.append(
                f"yt-dlp could not read the video ({type(exc).__name__}); only "
                "the title and description, if any, are available"
            )
            info = None
            error = f"{type(exc).__name__}: {exc}"
            meta["yt_dlp_error"] = error
        if isinstance(info, dict):
            title = info.get("title")
            description = info.get("description")
            meta.update(
                {
                    "video_id": info.get("id"),
                    "duration_seconds": info.get("duration"),
                    "channel": info.get("channel") or info.get("uploader"),
                    "upload_date": info.get("upload_date"),
                    "view_count": info.get("view_count"),
                }
            )
            requested = info.get("requested_subtitles") or {}
            manual = {lang.split("-")[0] for lang in (info.get("subtitles") or {})}
            for name in sorted(os.listdir(workdir)):
                extension = name.rsplit(".", 1)[-1].lower()
                if extension not in ("json3", "vtt", "srv3", "ttml", "srt"):
                    continue
                parts = name.split(".")
                language = parts[1] if len(parts) > 2 else ""
                try:
                    with open(os.path.join(workdir, name), "rb") as handle:
                        candidate = parse_caption_track(handle.read())
                except OSError as exc:  # pragma: no cover - temp dir read
                    log.warning("could not read caption track %s: %s", name, exc)
                    continue
                if candidate:
                    transcript = candidate
                    is_manual = language.split("-")[0] in manual
                    transcript_kind = (
                        "the video's own caption track"
                        if is_manual
                        else "auto-generated captions"
                    )
                    meta["transcript_language"] = language
                    meta["transcript_source"] = "manual" if is_manual else "auto"
                    break

            if not transcript:
                available = set((info.get("subtitles") or {})) | set(
                    (info.get("automatic_captions") or {})
                )
                if available and not requested:
                    notes.append(
                        "caption tracks exist for this video but none of them "
                        f"could be retrieved (wanted {', '.join(languages) or 'en'}; "
                        f"the video offers {', '.join(sorted(available))[:120]})"
                    )
                elif not available:
                    notes.append(
                        "no caption track exists for this video, so there is no "
                        "transcript to retrieve"
                    )

    if transcript:
        text = f"{title or ''}\n\n{transcript}".strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "\n[...truncated]"
        notes.insert(
            0,
            f"transcript retrieved from {transcript_kind}"
            + (f" (language {meta.get('transcript_language')})" if meta.get("transcript_language") else ""),
        )
        return ExtractedText(
            text=text,
            title=title,
            description=description,
            notes=notes,
            meta=meta,
        )

    # No transcript. Say exactly what this is, so a description is never read as
    # a transcript by the panel or by the person looking at the source list.
    body = "\n\n".join(
        part
        for part in [
            title or "",
            f"Channel: {meta.get('channel')}" if meta.get("channel") else "",
            description or "",
        ]
        if part
    ).strip()
    if not body:
        # Nothing at all came back: not even the page's title or description.
        # Saying "only the title and description were retrieved" here would
        # claim something that did not happen.
        notes.append(
            "nothing could be retrieved from this video: no transcript, and no "
            "title or description either, so this source contributes no text"
        )
    else:
        notes.append(
            "only the title and description were retrieved; the description is not "
            "a transcript of what is said in the video"
        )
    if len(body) > max_chars:
        body = body[:max_chars].rstrip() + "\n[...truncated]"
    return ExtractedText(
        text=body, title=title, description=description, notes=notes, meta=meta
    )
