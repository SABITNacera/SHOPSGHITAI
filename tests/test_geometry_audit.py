"""Tests headless du pack d'audit géométrique des segments de rayonnage.

Aucune vidéo ni image de terrain n'est nécessaire : seules les fonctions pures
de parsing, de tolérance et de recadrage sont vérifiées.
"""

from __future__ import annotations

import math

import pytest
from scripts.audit_shelf_segment_geometry import (
    AUDIT_COLUMNS,
    crop_window,
    parse_frame_indices,
    tolerance_px,
)


def test_parse_frame_indices_dedup_and_order() -> None:
    assert parse_frame_indices("26, 213, 26, 656") == [26, 213, 656]


def test_parse_frame_indices_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        parse_frame_indices("")
    with pytest.raises(ValueError):
        parse_frame_indices("-1")
    with pytest.raises(ValueError):
        parse_frame_indices("abc")
    with pytest.raises(ValueError):
        parse_frame_indices("10", frame_count=10)


def test_tolerance_px_is_a_diagonal_ratio() -> None:
    expected = math.hypot(634, 360) * 0.02
    assert tolerance_px(634, 360, 0.02) == pytest.approx(expected)
    with pytest.raises(ValueError):
        tolerance_px(0, 360, 0.02)
    with pytest.raises(ValueError):
        tolerance_px(634, 360, 0.0)
    with pytest.raises(ValueError):
        tolerance_px(634, 360, 0.6)


def test_crop_window_contains_segment_and_stays_in_image() -> None:
    window = crop_window(57.0, 12.0, 135.0, 40.0, 634, 360)
    cx1, cy1, cx2, cy2 = window
    assert 0 <= cx1 < 57.0
    assert 0 <= cy1 <= 12.0
    assert 135.0 < cx2 <= 634
    assert 40.0 < cy2 <= 360
    assert cx2 - cx1 >= 2 and cy2 - cy1 >= 2


def test_crop_window_clamps_at_borders() -> None:
    cx1, cy1, cx2, cy2 = crop_window(1.0, 2.0, 10.0, 12.0, 20, 20)
    assert (cx1, cy1) == (0, 0)
    assert cx2 == 20 and cy2 == 20


def test_audit_columns_keep_human_fields_empty_by_contract() -> None:
    for name in (
        "endpoint_error_px",
        "within_tolerance",
        "decision",
        "reviewer",
        "review_date",
        "note",
    ):
        assert name in AUDIT_COLUMNS
