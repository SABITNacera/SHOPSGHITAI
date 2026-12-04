"""Distance diagnostic bbox -> segment rayonnage (pixels)."""

from __future__ import annotations

import math

import pytest

from shopsight.geometry import (
    BBoxShelfDistanceResult,
    ShelfSegmentGeometry,
    compute_bbox_shelf_distance,
    distance_bbox_to_segment,
)

WIDTH, HEIGHT = 100, 100


def _segment(
    segment_id: str,
    *,
    zone_id: int = 0,
    layer: str = "commercial",
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confirmed: bool = True,
    geometry_valid: bool = True,
) -> ShelfSegmentGeometry:
    return ShelfSegmentGeometry.model_validate(
        {
            "segment_id": segment_id,
            "zone_layer": layer,
            "zone_id": zone_id,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "geometry_valid": geometry_valid,
            "visual_confirmed": confirmed,
            "visual_evidence_ref": "fixture-evidence.png" if confirmed else None,
            "visual_confirmation_note": "fixture de test" if confirmed else None,
        }
    )


def test_bbox_distance_uses_closest_rectangle_point() -> None:
    # bbox top-left corner area; closest rectangle point to segment is (10,10)
    segment = _segment("s", x1=0.2, y1=0.2, x2=0.3, y2=0.2)  # (20,20)-(30,20)
    distance, bbox_point, seg_point = distance_bbox_to_segment(
        (0.0, 0.0, 10.0, 10.0), segment, width=WIDTH, height=HEIGHT
    )
    assert distance == pytest.approx(math.hypot(10.0, 10.0))
    assert bbox_point == pytest.approx((10.0, 10.0))
    assert seg_point == pytest.approx((20.0, 20.0))


def test_bbox_distance_picks_nearest_active_segment_across_all_zones() -> None:
    segments = [
        _segment("far", zone_id=0, x1=0.0, y1=0.8, x2=1.0, y2=0.8),
        _segment("near_other_zone", zone_id=1, x1=0.0, y1=0.3, x2=1.0, y2=0.3),
    ]
    result = compute_bbox_shelf_distance(
        (10.0, 10.0, 20.0, 20.0), segments, width=WIDTH, height=HEIGHT
    )
    assert isinstance(result, BBoxShelfDistanceResult)
    assert result.shelf_nearest_id == "near_other_zone"
    assert result.distance_px == pytest.approx(10.0)
    assert result.bbox_point_y == pytest.approx(20.0)
    assert result.segment_point_y == pytest.approx(30.0)
    assert result.shelf_segments_count == 2
    assert result.shelf_geometry_valid is True
    assert result.distance_unit == "pixels"


def test_bbox_distance_ignores_unpublishable_segments_by_default() -> None:
    segments = [
        _segment("draft", confirmed=False, x1=0.0, y1=0.21, x2=1.0, y2=0.21),
        _segment("published", confirmed=True, x1=0.0, y1=0.8, x2=1.0, y2=0.8),
    ]
    result = compute_bbox_shelf_distance(
        (10.0, 10.0, 20.0, 20.0), segments, width=WIDTH, height=HEIGHT
    )
    assert result.shelf_nearest_id == "published"
    assert result.shelf_segments_count == 1


def test_bbox_distance_returns_null_when_no_usable_segment() -> None:
    segments = [_segment("draft", confirmed=False, x1=0.0, y1=0.2, x2=1.0, y2=0.2)]
    result = compute_bbox_shelf_distance(
        (10.0, 10.0, 20.0, 20.0), segments, width=WIDTH, height=HEIGHT
    )
    assert result.distance_px is None
    assert result.shelf_nearest_id is None
    assert result.shelf_geometry_valid is False


def test_bbox_distance_zero_when_segment_crosses_rectangle() -> None:
    segment = _segment("cross", x1=0.0, y1=0.15, x2=1.0, y2=0.15)  # y=15 crosses bbox y 10..20
    distance, bbox_point, seg_point = distance_bbox_to_segment(
        (10.0, 10.0, 20.0, 20.0), segment, width=WIDTH, height=HEIGHT
    )
    assert distance == pytest.approx(0.0)
    assert 10.0 <= bbox_point[0] <= 20.0
    assert 10.0 <= bbox_point[1] <= 20.0
    assert 0.0 <= seg_point[0] <= 100.0
