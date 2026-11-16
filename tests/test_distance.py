"""Tests du chemin parcouru : pixels toujours, metres seulement si calibre."""

from __future__ import annotations

import pytest

from shopsight.spatial.distance import TrackDistance, TrackPoint, track_distances


def _point(
    frame: int,
    x: float,
    y: float = 0.0,
    track_id: int = 1,
    bbox_height: float = 50.0,
) -> TrackPoint:
    return TrackPoint(frame_idx=frame, track_id=track_id, x=x, y=y, bbox_height=bbox_height)


def test_uncalibrated_output_has_no_distance_m() -> None:
    points = [_point(0, 0.0), _point(1, 3.0), _point(2, 6.0)]
    (result,) = track_distances(points, min_step_px=1.0)

    assert isinstance(result, TrackDistance)
    assert result.distance_px == pytest.approx(6.0)
    assert result.n_steps == 2
    assert result.calibrated is False
    row = result.to_dict()
    assert "distance_m" not in row
    assert row["distance_px"] == pytest.approx(6.0)
    assert row["pixels_per_meter"] is None


def test_calibrated_output_adds_metres() -> None:
    points = [_point(0, 0.0), _point(1, 30.0)]
    (result,) = track_distances(points, min_step_px=1.0, pixels_per_meter=10.0)

    assert result.calibrated is True
    row = result.to_dict()
    assert row["distance_m"] == pytest.approx(3.0)
    assert row["distance_px"] == pytest.approx(30.0)


def test_noise_below_threshold_is_ignored() -> None:
    points = [_point(0, 0.0), _point(1, 1.0), _point(2, 2.0)]
    (result,) = track_distances(points, min_step_px=2.0)

    assert result.distance_px == pytest.approx(0.0)
    assert result.n_noise_ignored == 2
    assert result.n_steps == 0


def test_identity_jump_is_ignored() -> None:
    points = [_point(0, 0.0, bbox_height=10.0), _point(1, 100.0, bbox_height=10.0)]
    (result,) = track_distances(points, min_step_px=1.0, max_step_bbox_heights=2.0)

    assert result.distance_px == pytest.approx(0.0)
    assert result.n_jumps_ignored == 1
    assert result.n_steps == 0


def test_tracking_gap_is_not_bridged() -> None:
    points = [_point(0, 0.0), _point(5, 30.0)]
    (result,) = track_distances(points, min_step_px=1.0, max_frame_gap=1)

    assert result.distance_px == pytest.approx(0.0)
    assert result.n_gaps_skipped == 1


def test_tracks_are_independent_and_sorted() -> None:
    points = [
        _point(0, 0.0, track_id=2),
        _point(1, 4.0, track_id=2),
        _point(0, 10.0, track_id=1),
        _point(1, 10.0, track_id=1),
        _point(2, 10.0, track_id=1),
    ]
    first, second = track_distances(points, min_step_px=1.0)

    assert first.track_id == 1
    assert first.distance_px == pytest.approx(0.0)
    assert first.n_noise_ignored == 2
    assert second.track_id == 2
    assert second.distance_px == pytest.approx(4.0)


def test_duplicate_frame_does_not_double_count() -> None:
    points = [_point(0, 0.0), _point(0, 50.0), _point(1, 52.0)]
    (result,) = track_distances(points, min_step_px=1.0)

    # La position retenue pour la frame 0 est la derniere observee.
    assert result.distance_px == pytest.approx(2.0)
    assert result.n_points == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_step_px": -1.0},
        {"max_step_bbox_heights": 0.0},
        {"max_frame_gap": 0},
        {"pixels_per_meter": 0.0},
        {"pixels_per_meter": -5.0},
    ],
)
def test_invalid_parameters_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        track_distances([_point(0, 0.0)], **kwargs)
