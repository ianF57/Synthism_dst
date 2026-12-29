"""Input size limits.

Every one of these is enforced **before** anything is written, and every one
raises a structured 413 rather than a generic validation error, because "this
file is too big" is a different thing for a client to handle than "field X is
malformed".

The limits are configuration, not constants, so a deployment can raise them
without a code change. The defaults are deliberately conservative: a seed text
of 200 KB is already a very long product brief, and a 1 MB upload is a generous
product sheet.

A note on what these are **not**: they are not a defence against a determined
attacker. A request that streams 10 GB with no ``Content-Length`` still reaches
the application. Real protection is a reverse proxy with a body limit, which is
why ``docs/frontend_gaps.md`` records it as a deployment requirement rather than
claiming this module provides it.
"""

from __future__ import annotations

from . import config as config_module
from .errors import TooLarge, ValidationFailed

#: URL schemes a seed URL may use. ``javascript:`` and ``data:`` are refused so
#: that a stored URL is never a script when a UI renders it as a link.
ALLOWED_URL_SCHEMES = ("http", "https")


def check_text(text: str, *, field: str, settings: config_module.Settings) -> None:
    """Reject a text field over the configured byte limit."""
    size = len(text.encode("utf-8"))
    if size > settings.max_seed_text_bytes:
        raise TooLarge(
            f"{field} is {size} bytes; the limit is {settings.max_seed_text_bytes}",
            {"field": field, "bytes": size, "limit": settings.max_seed_text_bytes},
        )


def check_url(url: str, *, field: str, settings: config_module.Settings) -> None:
    """Reject a malformed, over-long, or non-HTTP seed URL.

    The scheme check is now the *first* of two that a fetched URL has to pass:
    this one keeps a ``javascript:`` or ``data:`` URL out of the stored record,
    and :func:`synthsim.fetcher.resolve_and_validate` refuses anything that is
    not ``http``/``https`` again before a connection is opened, along with every
    address that is not globally routable. Neither is redundant with the other:
    this runs where the URL is accepted, and that runs where it is fetched, which
    are different moments and different processes.
    """
    if len(url) > settings.max_url_length:
        raise TooLarge(
            f"{field} is {len(url)} characters; the limit is {settings.max_url_length}",
            {"field": field, "length": len(url), "limit": settings.max_url_length},
        )

    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES:
        raise ValidationFailed(
            f"{field} must be an http or https URL, got scheme "
            f"{parsed.scheme or '(none)'!r}",
            {"field": field, "allowed_schemes": list(ALLOWED_URL_SCHEMES)},
        )
    if not parsed.netloc:
        raise ValidationFailed(f"{field} has no host", {"field": field})


def check_seed_payload(payload: dict, settings: config_module.Settings) -> None:
    """Validate the whole ``seeds`` object of a run-creation payload.

    Called before anything is planned or fetched, so an oversized payload is
    rejected without a single outbound request. The URL checks here are the
    cheap ones; the address allowlist is applied later, by the fetcher, to each
    URL that is actually enabled.
    """
    if not isinstance(payload, dict):
        raise ValidationFailed("seeds must be an object")

    texts = payload.get("texts") or []
    sheets = payload.get("product_sheets") or []
    urls = payload.get("urls") or []
    youtube = payload.get("youtube") or []
    documents = payload.get("documents") or []

    if not all(isinstance(v, list) for v in (texts, sheets, urls, youtube, documents)):
        raise ValidationFailed(
            "seeds.texts, seeds.product_sheets, seeds.urls, seeds.youtube and "
            "seeds.documents must each be lists"
        )

    total_items = len(texts) + len(sheets) + len(urls) + len(youtube) + len(documents)
    if total_items > settings.max_seed_items:
        raise TooLarge(
            f"{total_items} seed items supplied; the limit is {settings.max_seed_items}",
            {"items": total_items, "limit": settings.max_seed_items},
        )

    for index, entry in enumerate(texts):
        if isinstance(entry, str):
            check_text(entry, field=f"seeds.texts[{index}]", settings=settings)
            continue
        # The ingest layer accepts ``{"text": ..., "label": ...}``; the boundary
        # has to accept the same shape or a payload the rest of the pipeline is
        # written to handle is rejected before it gets there.
        if isinstance(entry, dict) and isinstance(entry.get("text"), str):
            label = entry.get("label")
            if label is not None and not isinstance(label, str):
                raise ValidationFailed(f"seeds.texts[{index}].label must be a string")
            check_text(entry["text"], field=f"seeds.texts[{index}].text", settings=settings)
            continue
        raise ValidationFailed(
            f"seeds.texts[{index}] must be a string or {{text, label}}"
        )

    for index, sheet in enumerate(sheets):
        if not isinstance(sheet, dict) or not sheet:
            raise ValidationFailed(
                f"seeds.product_sheets[{index}] must be a non-empty object"
            )
        label = sheet.get("label")
        if label is not None and not isinstance(label, str):
            raise ValidationFailed(
                f"seeds.product_sheets[{index}].label must be a string"
            )
        # The sheet is rendered into the prompt as JSON, so its rendered size is
        # what the text limit is about. It used to be counted as one item and
        # never measured, which let a 250 KB sheet through a 200 KB limit.
        import json as _json

        try:
            rendered = _json.dumps(sheet, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValidationFailed(
                f"seeds.product_sheets[{index}] is not JSON-serialisable"
            ) from exc
        check_text(
            rendered, field=f"seeds.product_sheets[{index}]", settings=settings
        )

    for index, url in enumerate(urls):
        if not isinstance(url, str):
            raise ValidationFailed(f"seeds.urls[{index}] must be a string")
        check_url(url, field=f"seeds.urls[{index}]", settings=settings)

    for index, entry in enumerate(youtube):
        if isinstance(entry, str):
            url = entry
        elif isinstance(entry, dict):
            url = entry.get("url")
            label = entry.get("label")
            if label is not None and not isinstance(label, str):
                raise ValidationFailed(
                    f"seeds.youtube[{index}].label must be a string"
                )
        else:
            # ``entry or {}`` used to be applied to any non-string, so an
            # integer entry raised AttributeError and became a 500.
            url = None
        if not isinstance(url, str) or not url:
            raise ValidationFailed(f"seeds.youtube[{index}] must be a URL or {{url, label}}")
        check_url(url, field=f"seeds.youtube[{index}]", settings=settings)

    for index, entry in enumerate(documents):
        if not isinstance(entry, dict):
            raise ValidationFailed(f"seeds.documents[{index}] must be an object")
        content_type = entry.get("content_type")
        if content_type is not None and not isinstance(content_type, str):
            raise ValidationFailed(
                f"seeds.documents[{index}].content_type must be a string"
            )
        inline = entry.get("content_base64")
        if inline is not None:
            if not isinstance(inline, str):
                raise ValidationFailed(
                    f"seeds.documents[{index}].content_base64 must be a string"
                )
            # 4 base64 characters carry 3 bytes; anything larger than this
            # cannot decode to a permitted document, so it is refused before it
            # is decoded.
            encoded_limit = (settings.max_document_bytes // 3 + 1) * 4
            if len(inline) > encoded_limit:
                raise TooLarge(
                    f"seeds.documents[{index}] is {len(inline)} base64 characters; "
                    f"the limit is {encoded_limit}",
                    {
                        "field": f"seeds.documents[{index}]",
                        "encoded_length": len(inline),
                        "encoded_limit": encoded_limit,
                        "decoded_limit": settings.max_document_bytes,
                    },
                )
        text = entry.get("text")
        if isinstance(text, str):
            check_text(text, field=f"seeds.documents[{index}].text", settings=settings)


def check_personas_and_rounds(
    persona_count: int, rounds: int, settings: config_module.Settings
) -> None:
    """Reject a run shape outside the configured bounds.

    Checked here as well as in the schema, because the schema's bounds come from
    the request and these come from the deployment.
    """
    if persona_count > settings.max_persona_count:
        raise ValidationFailed(
            f"persona_count {persona_count} exceeds the limit of "
            f"{settings.max_persona_count}",
            {"persona_count": persona_count, "limit": settings.max_persona_count},
        )
    if rounds > settings.max_round_count:
        raise ValidationFailed(
            f"rounds {rounds} exceeds the limit of {settings.max_round_count}",
            {"rounds": rounds, "limit": settings.max_round_count},
        )
    if persona_count < 1 or rounds < 1:
        raise ValidationFailed("persona_count and rounds must each be at least 1")
