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
from scripts.review_shelf_segment_geometry import (
    _video_size,
    dashed_segments,
    fit_scale,
    group_by_segment,
    to_display,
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


def test_group_by_segment_preserves_order_and_skips_blank_ids() -> None:
    rows = [
        {"segment_id": "Reyon_c", "frame_idx": "26"},
        {"segment_id": "Reyon_D", "frame_idx": "26"},
        {"segment_id": "", "frame_idx": "26"},
        {"segment_id": "Reyon_c", "frame_idx": "213"},
    ]
    grouped = group_by_segment(rows)
    assert [segment_id for segment_id, _ in grouped] == ["Reyon_c", "Reyon_D"]
    assert len(grouped[0][1]) == 2
    assert len(grouped[1][1]) == 1


def test_fit_scale_fits_both_dimensions() -> None:
    assert fit_scale(582, 297, max_width=900, max_height=650) == pytest.approx(900 / 582)
    assert fit_scale(100, 1000, max_width=900, max_height=650) == pytest.approx(0.65)
    with pytest.raises(ValueError):
        fit_scale(0, 10)
    with pytest.raises(ValueError):
        fit_scale(10, 10, max_width=0)


def test_dashed_segments_cover_the_line_and_reject_degenerate_input() -> None:
    pieces = dashed_segments((0.0, 0.0), (100.0, 0.0), dash=10.0, gap=5.0)
    assert len(pieces) == 7
    assert pieces[0][0] == (0, 0)
    assert pieces[-1][1] == (100, 0)
    assert dashed_segments((5.0, 5.0), (5.0, 5.0)) == []
    with pytest.raises(ValueError):
        dashed_segments((0.0, 0.0), (10.0, 0.0), dash=0.0)


def test_to_display_maps_and_clamps_to_the_window() -> None:
    assert to_display(
        50.0, 25.0,
        crop_x1=0, crop_y1=0, crop_x2=100, crop_y2=50,
        display_width=200, display_height=100,
    ) == (100, 50)
    assert to_display(
        -10.0, 999.0,
        crop_x1=0, crop_y1=0, crop_x2=100, crop_y2=50,
        display_width=200, display_height=100,
    ) == (0, 99)


def test_video_size_falls_back_when_frames_are_missing(tmp_path) -> None:
    rows = [{"full_image_path": str(tmp_path / "absent.png")}]
    assert _video_size(rows) == (634, 360)
    assert _video_size(rows, fallback=(1280, 720)) == (1280, 720)
