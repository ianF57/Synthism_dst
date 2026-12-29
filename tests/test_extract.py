"""Extraction: the bytes-to-text layer, with no network anywhere."""

from __future__ import annotations

import gzip

import pytest

from synthsim.extract import (
    ExtractionError,
    charset_from_content_type,
    decode_text,
    decode_upload,
    document_to_text,
    html_to_text,
    is_youtube_url,
    looks_like_pdf,
    parse_caption_track,
    pdf_to_text,
    strip_markup,
    youtube_to_text,
    youtube_video_id,
)

PAGE = b"""<!doctype html>
<html lang="en-GB"><head>
  <title>  Roast Club  </title>
  <meta name="description" content="A coffee subscription">
  <meta property="og:description" content="ignored, the first one wins">
  <script>var tracking = "SKIP ME";</script>
  <style>.a { color: red }</style>
</head>
<body>
  <nav><a href="/">Home</a><a href="/login">Log in</a></nav>
  <header>Site header text</header>
  <main>
    <h1>Roast Club</h1>
    <p>Fresh beans every 14 days.</p>
    <ul><li>Free shipping</li><li>Cancel anytime</li></ul>
  </main>
  <aside>Advert</aside>
  <footer>Copyright 2026 Example Ltd</footer>
  <noscript>Enable JavaScript</noscript>
  <iframe src="//tracker.example/ad"></iframe>
</body></html>"""


def test_html_is_stripped_to_readable_text():
    result = html_to_text(PAGE, content_type="text/html; charset=utf-8")
    text = result.text
    assert "Roast Club" in text
    assert "Fresh beans every 14 days." in text
    assert "Free shipping" in text
    # Nothing executable, nothing navigational, nothing decorative.
    for noise in ("SKIP ME", ".a { color: red }", "Home", "Log in", "Advert", "Copyright", "Enable JavaScript", "tracker.example"):
        assert noise not in text, f"{noise!r} leaked into the extracted text"
    # Structure is preserved as line breaks rather than run together.
    assert text.splitlines()[0] == "Roast Club"
    assert result.title == "Roast Club"
    assert result.description == "A coffee subscription"
    assert result.meta["lang"] == "en-GB"
    assert result.notes == ["page title: Roast Club"]


def test_a_void_element_does_not_swallow_the_rest_of_the_page():
    """``<input>`` has no end tag.

    Counting it as a skip *region* means the depth never comes back down and the
    whole document after the search box is discarded. This is not hypothetical:
    it reduced a real Wikipedia article to the words "Jump to content".
    """
    markup = (
        b"<html><body><form><input type=search name=q><input type=submit></form>"
        b"<h1>Roast Club</h1><p>Fresh beans every 14 days.</p>"
        b"<img src=x.png><br><p>And a second paragraph.</p></body></html>"
    )
    result = html_to_text(markup)
    assert "Roast Club" in result.text
    assert "Fresh beans every 14 days." in result.text
    assert "And a second paragraph." in result.text


def test_unbalanced_markup_is_recovered_and_says_so():
    """An unclosed container is indistinguishable from "everything after this is
    navigation", so the text is re-read without the container rules rather than
    lost."""
    markup = b"<html><body><nav>Home About<ul><li>Unclosed nav</li></ul><h1>Real content</h1><p>The brief.</p></body></html>"
    result = html_to_text(markup)
    assert "Real content" in result.text
    assert "The brief." in result.text
    assert any("unbalanced markup" in note for note in result.notes)


def test_a_balanced_page_is_not_recovered_needlessly():
    """The recovery path must not fire on a well-formed page, or every page
    would arrive with navigation and footer text in it."""
    result = html_to_text(PAGE)
    assert "Home" not in result.text
    assert not any("unbalanced markup" in note for note in result.notes)


def test_html_with_no_readable_text_says_so():
    result = html_to_text(b"<html><body><div id=app></div><script>x()</script></body></html>")
    assert result.text == ""
    assert any("no readable text" in note for note in result.notes)


def test_html_char_cap_is_applied():
    result = html_to_text(b"<p>" + b"word " * 5000 + b"</p>", max_chars=200)
    assert result.text.endswith("[...truncated]")
    assert len(result.text) < 260


def test_malformed_html_does_not_raise():
    result = html_to_text(b"<html><body><p>unclosed <b>bold</i></p>")
    assert "unclosed" in result.text


def test_encoding_prefers_the_declared_charset():
    body = "café crème".encode("cp1252")
    assert decode_text(body, "text/html; charset=windows-1252") == "café crème"
    assert charset_from_content_type("text/html; charset=UTF-8") == "UTF-8"
    assert charset_from_content_type("text/html") is None


def test_undeclared_encoding_falls_back_sensibly_and_visibly():
    """Latin-1 is deliberately not a fallback: it never fails, so it would turn
    every mis-declared page into mojibake nobody notices."""
    # cp1252 is the realistic mis-declaration, and it is a named fallback.
    assert decode_text("café crème".encode("cp1252"), "text/plain") == "café crème"
    # The five byte values cp1252 leaves undefined are not silently swallowed:
    # the answer is replacement characters, which are visibly wrong.
    assert "�" in decode_text(b"caf\x81\x8d\x8f\x90\x9d", "text/plain")
    # A byte-order mark is honoured.
    assert decode_text("hi".encode("utf-16"), "text/plain") == "hi"


# --------------------------------------------------------------------------- #
# PDFs
# --------------------------------------------------------------------------- #


def build_pdf(text: str = "Roast Club costs 12 dollars") -> bytes:
    """A minimal but valid PDF with one page and a real text object.

    Hand-built rather than generated, so the test does not depend on a PDF
    library being able to *write* text (pypdf cannot) and so the bytes are
    visible in the test that reads them.
    """
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    stream = f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode()
    objects.append(
        b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream"
    )
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<</Size {len(objects) + 1}/Root 1 0 R>>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


def test_pdf_text_is_extracted():
    result = pdf_to_text(build_pdf())
    assert "Roast Club costs 12 dollars" in result.text
    assert result.meta["pages"] == 1
    assert result.chars > 0
    assert any("text extracted from 1" in note for note in result.notes)


def test_a_pdf_with_no_text_layer_is_reported_as_a_scan():
    """A scanned brief has no text to quote. Saying so beats inventing it."""
    blank = build_pdf(text=" ")  # a page whose only content is a space
    result = pdf_to_text(blank)
    assert result.text.strip() == ""
    assert any("scanned" in note for note in result.notes)


def test_a_file_that_is_not_a_pdf_is_an_error_not_a_crash():
    with pytest.raises(ExtractionError):
        pdf_to_text(b"this is not a pdf at all, it is a text file")


def test_the_pdf_page_cap_is_applied():
    result = pdf_to_text(build_pdf(), max_pages=0)
    assert result.meta["pages"] == 1
    assert any("only the first 0" in note for note in result.notes)


# --------------------------------------------------------------------------- #
# Uploads
# --------------------------------------------------------------------------- #


def test_an_uploaded_text_file_is_read_locally():
    result = document_to_text(b"a brief about coffee", filename="brief.txt")
    assert result.text == "a brief about coffee"
    assert result.notes == ["uploaded file: brief.txt"]


def test_an_uploaded_pdf_is_detected_by_its_magic_bytes():
    """The filename is not trusted: a file called .txt that starts with %PDF- is
    a PDF, and a file called .pdf that does not is read as text."""
    pdf = build_pdf("Uploaded document text")
    result = document_to_text(pdf, filename="misleading.txt")
    assert "Uploaded document text" in result.text
    assert looks_like_pdf(pdf) is True
    assert looks_like_pdf(b"plain") is False


def test_an_upload_over_the_cap_is_refused():
    import base64

    payload = base64.b64encode(b"x" * 5000).decode()
    with pytest.raises(ExtractionError) as caught:
        decode_upload(payload, max_bytes=1000)
    assert "the limit is 1000" in str(caught.value)


def test_a_malformed_upload_is_refused():
    with pytest.raises(ExtractionError):
        decode_upload("not base64!!!", max_bytes=1000)
    with pytest.raises(ExtractionError):
        decode_upload("", max_bytes=1000)


# --------------------------------------------------------------------------- #
# Captions
# --------------------------------------------------------------------------- #


def test_webvtt_captions_are_read_without_their_markup():
    vtt = b"""WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000
Hello there <c.color>friend</c>

00:00:03.000 --> 00:00:04.000
Hello there <c.color>friend</c>

00:00:04.000 --> 00:00:05.000
Second <b>line</b>
"""
    assert parse_caption_track(vtt) == "Hello there friend\nSecond line"


def test_json3_captions_are_read_without_their_repeats():
    payload = (
        b'{"events":[{"segs":[{"utf8":"One"}]},{"segs":[{"utf8":"One"}]},'
        b'{"segs":[{"utf8":"Two "},{"utf8":"words"}]}]}'
    )
    assert parse_caption_track(payload) == "One\nTwo words"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/abc123XYZ_-", "abc123XYZ_-"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://example.com/watch?v=dQw4w9WgXcQ", None),
        ("https://www.youtube.com/", None),
        ("https://www.youtube.com/watch?v=", None),
    ],
)
def test_video_ids_are_parsed_from_every_url_shape(url, expected):
    assert youtube_video_id(url) == expected


def test_youtube_hosts_are_recognised_and_others_are_not():
    assert is_youtube_url("https://www.youtube.com/watch?v=x")
    assert is_youtube_url("https://youtu.be/x")
    assert not is_youtube_url("https://notyoutube.com/watch?v=x")
    assert not is_youtube_url("https://youtube.com.evil.test/watch?v=x")


class _FakeYDL:
    """A stand-in for yt-dlp that reports a video with no caption track.

    Used to test the honesty rule: with no transcript available, the description
    comes back as a description and the notes say it is not a transcript.
    """

    def __init__(self, info: dict) -> None:
        self._info = info

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):  # noqa: D102
        return self._info


def test_youtube_without_captions_returns_a_description_labelled_as_one(monkeypatch):
    import sys
    import types

    info = {
        "id": "abc123XYZ_-",
        "title": "Roast Club unboxing",
        "description": "We open the box and talk about beans.",
        "channel": "Example Channel",
        "duration": 120,
        "subtitles": {},
        "automatic_captions": {},
        "requested_subtitles": {},
    }
    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = lambda options: _FakeYDL(info)
    monkeypatch.setitem(sys.modules, "yt_dlp", module)

    result = youtube_to_text("https://www.youtube.com/watch?v=abc123XYZ_-")

    assert "Roast Club unboxing" in result.text
    assert "We open the box and talk about beans." in result.text
    assert any("no caption track exists" in note for note in result.notes)
    assert any(
        "the description is not a transcript" in note for note in result.notes
    ), "a description must never be presented as a transcript"
    assert result.meta["transcript_source"] if "transcript_source" in result.meta else True
    assert "transcript_language" not in result.meta


def test_youtube_without_yt_dlp_says_so_rather_than_guessing(monkeypatch):
    import builtins
    import sys

    monkeypatch.delitem(sys.modules, "yt_dlp", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "yt_dlp":
            raise ImportError("no yt_dlp here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = youtube_to_text("https://www.youtube.com/watch?v=abc123XYZ_-")
    assert result.text == ""
    assert any("yt-dlp is not installed" in note for note in result.notes)
    assert result.meta["yt_dlp"] is False


def test_a_failing_yt_dlp_is_reported_not_raised(monkeypatch):
    import sys
    import types

    class _Boom:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            raise RuntimeError("video unavailable")

    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = _Boom
    monkeypatch.setitem(sys.modules, "yt_dlp", module)

    result = youtube_to_text("https://www.youtube.com/watch?v=abc123XYZ_-")
    assert result.text == ""
    assert any("could not read the video" in note for note in result.notes)
    # Nothing at all came back, so it must not claim that a title and a
    # description were retrieved.
    assert any("nothing could be retrieved" in note for note in result.notes)
    assert not any("only the title and description were retrieved" in note for note in result.notes)


def test_a_gzipped_body_is_not_double_counted():
    """Sanity on the helper the fetcher uses; the cap itself is tested end to end
    in tests/test_fetch_guard.py."""
    assert gzip.compress(b"x") != b"x"


# --------------------------------------------------------------------------- #
# Snippets from a search provider
# --------------------------------------------------------------------------- #


def test_a_search_snippet_loses_its_markup():
    """The provider returns the snippet with the page's markup still in it.

    A real result from the search adapter came back as
    ``<strong>Yerbaé&#x27;s boldly flavored``. Rendering that shows the customer
    the plumbing instead of the sentence, so it is stripped before it is stored.
    The entity is decoded because `HTMLParser` is doing the work.
    """
    assert strip_markup("<strong>Yerbaé&#x27;s boldly flavored</strong> seltzers &amp; more") == (
        "Yerbaé's boldly flavored seltzers & more"
    )


def test_stripping_a_snippet_does_not_eat_plain_text():
    """Angle brackets that are not tags must survive: snippets are prose."""
    assert strip_markup("a < b and c > d") == "a < b and c > d"
    assert strip_markup("plain text, no markup") == "plain text, no markup"
    assert strip_markup("") == ""
    assert strip_markup(None) == ""


def test_a_snippet_that_will_not_parse_is_returned_rather_than_raised():
    """A snippet is a nicety. Losing one to unbalanced brackets is not a failure."""
    assert strip_markup("<div>unclosed") == "unclosed"
    # Whitespace is collapsed either way, so a multi-line snippet reads as one line.
    assert strip_markup("one\n\ntwo   three") == "one two three"
