"""Tests de la distance du point de pied au trait d'etagere (V1 en pixels)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from shopsight.shelf_distance import (
    SHELF_DISTANCE_COLUMNS,
    ShelfSegment,
    compute_shelf_distances,
    load_shelf_segment,
    point_to_segment_distance,
    summarize_shelf_distances,
)
from shopsight.spatial.distance import TrackPoint


def test_point_to_segment_distance_is_perpendicular_and_clamped() -> None:
    segment = ShelfSegment(x1=10.0, y1=20.0, x2=110.0, y2=20.0)

    distance, t = point_to_segment_distance(60.0, 50.0, segment)
    assert distance == pytest.approx(30.0)
    assert t == pytest.approx(0.5)

    assert point_to_segment_distance(60.0, 20.0, segment) == pytest.approx((0.0, 0.5))
    assert point_to_segment_distance(0.0, 20.0, segment) == pytest.approx((10.0, 0.0))
    assert point_to_segment_distance(120.0, 20.0, segment) == pytest.approx((10.0, 1.0))


def test_point_to_segment_distance_handles_diagonal_segment() -> None:
    segment = ShelfSegment(x1=0.0, y1=0.0, x2=30.0, y2=40.0)

    distance, t = point_to_segment_distance(30.0, 0.0, segment)

    assert distance == pytest.approx(24.0)
    assert t == pytest.approx(0.36)


def test_load_shelf_segment_from_json(tmp_path: Path) -> None:
    config = tmp_path / "shelf_line.json"
    config.write_text(
        json.dumps({"x1": 10.5, "y1": 20.0, "x2": 110.5, "y2": 20.0}),
        encoding="utf-8",
    )

    segment = load_shelf_segment(config, width=634, height=360)

    assert segment.x1 == pytest.approx(10.5)
    assert segment.length_px == pytest.approx(100.0)


@pytest.mark.parametrize(
    "payload",
    [
        {"x1": 10, "y1": 20, "x2": 110},
        {"x1": 10, "y1": 20, "x2": 110, "y2": 20, "label": "shelf"},
        {"x1": 10, "y1": 20, "x2": 10, "y2": 20},
        {"x1": -1, "y1": 20, "x2": 110, "y2": 20},
        {"x1": 10, "y1": 400, "x2": 110, "y2": 20},
    ],
)
def test_load_shelf_segment_rejects_invalid_geometry(tmp_path: Path, payload: dict) -> None:
    config = tmp_path / "shelf_line.json"
    config.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_shelf_segment(config, width=634, height=360)


def test_compute_shelf_distances_uses_foot_and_normalizes_by_diagonal() -> None:
    segment = ShelfSegment(x1=10.0, y1=20.0, x2=110.0, y2=20.0)
    points = [
        TrackPoint(frame_idx=1, track_id=2, x=60.0, y=50.0, bbox_height=40.0),
        TrackPoint(frame_idx=0, track_id=1, x=0.0, y=20.0, bbox_height=30.0),
    ]

    frame = compute_shelf_distances(points, segment, width=300, height=400)

    assert list(frame.columns) == SHELF_DISTANCE_COLUMNS
    assert frame["frame_idx"].tolist() == [0, 1]
    assert frame["track_id"].tolist() == [1, 2]
    assert frame["point_x"].tolist() == pytest.approx([0.0, 60.0])
    assert frame["point_y"].tolist() == pytest.approx([20.0, 50.0])
    diagonal = (300.0**2 + 400.0**2) ** 0.5
    assert frame["distance_px"].tolist() == pytest.approx([10.0, 30.0])
    assert frame["distance_norm_diag"].tolist() == pytest.approx([10.0 / diagonal, 30.0 / diagonal])
    assert "distance_m" not in frame.columns


def test_compute_shelf_distances_without_points_keeps_stable_schema() -> None:
    segment = ShelfSegment(x1=10.0, y1=20.0, x2=110.0, y2=20.0)

    frame = compute_shelf_distances([], segment, width=634, height=360)

    assert frame.empty
    assert list(frame.columns) == SHELF_DISTANCE_COLUMNS


def test_summarize_shelf_distances_never_invents_values() -> None:
    empty = summarize_shelf_distances(pd.DataFrame(columns=SHELF_DISTANCE_COLUMNS))
    assert empty["n_observations"] == 0
    assert empty["n_tracks"] == 0
    assert empty["mean_distance_px"] is None
    assert empty["min_distance_px"] is None

    segment = ShelfSegment(x1=10.0, y1=20.0, x2=110.0, y2=20.0)
    frame = compute_shelf_distances(
        [
            TrackPoint(frame_idx=0, track_id=1, x=60.0, y=50.0, bbox_height=40.0),
            TrackPoint(frame_idx=1, track_id=1, x=60.0, y=25.0, bbox_height=40.0),
        ],
        segment,
        width=300,
        height=400,
    )
    summary = summarize_shelf_distances(frame)
    assert summary["n_observations"] == 2
    assert summary["n_tracks"] == 1
    assert summary["mean_distance_px"] == pytest.approx(17.5)
    assert summary["min_distance_px"] == pytest.approx(5.0)
    assert summary["max_distance_px"] == pytest.approx(30.0)
