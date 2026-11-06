"""Tests des observations, segments, indicateurs et transitions."""

from __future__ import annotations

import pytest

from shopsight.spatial import (
    Observation,
    assign_zones,
    build_segments,
    segment_evidence,
    total_tracks,
    zone_metrics,
    zone_transitions,
)
from shopsight.zones import ZoneSet


def test_assign_zones_basic(zone_set: ZoneSet) -> None:
    frames = [
        (0, 0.0, [(1, 10.0, 50.0)]),
        (1, 0.1, [(1, 90.0, 50.0)]),
        (2, 0.2, [(1, 50.0, 50.0)]),
    ]
    observations = assign_zones(frames, zone_set, hysteresis_px=0.0)
    assert [obs.functional_zone_id for obs in observations] == [0, 1, None]
    # La couche commerciale couvre tout le cadre dans cette fixture : la
    # frontiere x=50 appartient aux deux polygones, cv2 la considere dedans.
    assert [obs.commercial_zone_id for obs in observations] == [0, 1, 1]


def test_assign_zones_hysteresis(zone_set: ZoneSet) -> None:
    frames = [
        (0, 0.0, [(1, 39.0, 50.0)]),
        (1, 0.1, [(1, 41.0, 50.0)]),
    ]
    with_hysteresis = assign_zones(frames, zone_set, hysteresis_px=2.0)
    assert with_hysteresis[1].functional_zone_id == 0
    without = assign_zones(frames, zone_set, hysteresis_px=0.0)
    assert without[1].functional_zone_id is None


def test_build_segments_splits_on_zone_change(observations, zone_set: ZoneSet) -> None:
    segments = build_segments(observations, zone_set, "functional", fps_effective=10.0)
    assert len(segments) == 2
    assert segments[0].zone_id == 0
    assert segments[0].n_frames == 4
    assert segments[0].dwell_s == pytest.approx(0.4)
    assert segments[1].zone_id == 1
    assert segments[1].n_frames == 2


def test_build_segments_gap_splits(zone_set: ZoneSet) -> None:
    items = [
        Observation(0, 0.0, 1, 10.0, 50.0, 0, 0),
        Observation(1, 0.1, 1, 10.0, 50.0, 0, 0),
        Observation(10, 1.0, 1, 10.0, 50.0, 0, 0),
        Observation(11, 1.1, 1, 10.0, 50.0, 0, 0),
    ]
    joined = build_segments(items, zone_set, "functional", 10.0, max_gap_frames=10)
    assert len(joined) == 1
    split = build_segments(items, zone_set, "functional", 10.0, max_gap_frames=1)
    assert len(split) == 2


def test_zone_metrics_consistency(observations, zone_set: ZoneSet) -> None:
    segments = build_segments(observations, zone_set, "functional", fps_effective=10.0)
    metrics = zone_metrics(observations, segments, zone_set, "functional", n_frames_processed=8)
    by_id = {row["zone_id"]: row for row in metrics}

    assert by_id[0]["n_tracks"] == 1
    assert by_id[0]["n_visits"] == 1
    assert by_id[0]["total_dwell_s"] == pytest.approx(0.4)
    assert by_id[0]["presence_rate"] == pytest.approx(4 / 8)
    assert by_id[1]["total_dwell_s"] == pytest.approx(0.2)

    total_dwell = sum(row["total_dwell_s"] for row in metrics)
    assert total_dwell == pytest.approx(0.6)


def test_zone_metrics_revisits(zone_set: ZoneSet) -> None:
    items = [
        Observation(0, 0.0, 1, 10.0, 50.0, 0, 0),
        Observation(1, 0.1, 1, 90.0, 50.0, 1, 1),
        Observation(2, 0.2, 1, 10.0, 50.0, 0, 0),
    ]
    segments = build_segments(items, zone_set, "functional", 10.0)
    metrics = zone_metrics(items, segments, zone_set, "functional", n_frames_processed=3)
    by_id = {row["zone_id"]: row for row in metrics}
    assert by_id[0]["n_visits"] == 2
    assert by_id[0]["revisits"] == 1


def test_zone_transitions(observations, zone_set: ZoneSet) -> None:
    segments = build_segments(observations, zone_set, "functional", fps_effective=10.0)
    transitions = zone_transitions(segments, "functional")
    pairs = {(row["from_zone"], row["to_zone"]): row["count"] for row in transitions}
    assert pairs[(None, 0)] == 1
    assert pairs[(0, 1)] == 1


def test_segment_evidence_values(zone_set: ZoneSet) -> None:
    items = [
        Observation(0, 0.0, 1, 50.0, 10.0, 0, 0),
        Observation(1, 0.1, 1, 50.0, 10.0, 0, 0),
    ]
    segments = build_segments(items, zone_set, "functional", 10.0)
    rows = segment_evidence(segments, zone_set, "functional", tau_dwell_s=0.2, reach_k=1.0)
    assert len(rows) == 1
    row = rows[0]
    assert 0.0 <= row["v_T"] <= 1.0
    assert 0.0 <= row["v_D"] <= 1.0
    assert row["v_V"] == pytest.approx(0.0)
    assert row["dwell_s"] == pytest.approx(0.2)
    assert row["v_T"] == pytest.approx(0.5)


def test_total_tracks(observations) -> None:
    assert total_tracks(observations) == 1


def test_invalid_fps_rejected(observations, zone_set: ZoneSet) -> None:
    with pytest.raises(ValueError):
        build_segments(observations, zone_set, "functional", fps_effective=0.0)
