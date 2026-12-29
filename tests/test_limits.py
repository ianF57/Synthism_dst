"""Seed-payload limits: the shapes that used to become 500s."""

from __future__ import annotations

import pytest

from synthsim.errors import TooLarge, ValidationFailed
from synthsim.limits import check_seed_payload


def test_a_non_mapping_youtube_entry_is_a_validation_error(settings):
    with pytest.raises(ValidationFailed):
        check_seed_payload({"youtube": [123]}, settings)


def test_a_text_mapping_is_accepted(settings):
    """The ingest layer supports ``{text, label}``; the boundary must too."""
    check_seed_payload(
        {"texts": [{"text": "a brief", "label": "brief"}]}, settings
    )


def test_a_non_string_text_label_is_refused(settings):
    with pytest.raises(ValidationFailed):
        check_seed_payload(
            {"texts": [{"text": "a brief", "label": 123}]}, settings
        )


def test_a_product_sheet_is_measured_by_its_rendered_size(settings):
    # Counted as one item and never measured before, so a sheet far over the
    # text limit passed the boundary.
    big = {"name": "x", "body": "z" * (settings.max_seed_text_bytes + 1)}
    with pytest.raises(TooLarge):
        check_seed_payload({"product_sheets": [big]}, settings)


def test_a_document_content_type_must_be_a_string(settings):
    with pytest.raises(ValidationFailed):
        check_seed_payload(
            {"documents": [{"content_base64": "eA==", "content_type": 1}]},
            settings,
        )
