"""Tests des observations, segments, indicateurs et transitions."""

from __future__ import annotations

import pytest

from shopsight.spatial import (
    Observation,
    assign_zones,
    build_segments,
    flow_matrix,
    segment_evidence,
    total_tracks,
    zone_events,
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


def test_point_on_polygon_edge_is_inside(zone_set: ZoneSet) -> None:
    observations = assign_zones(
        [
            (0, 0.0, [(1, 40.0, 50.0)]),
            (1, 0.1, [(1, 60.0, 50.0)]),
        ],
        zone_set,
    )

    assert [obs.functional_zone_id for obs in observations] == [0, 1]


def test_overlapping_layers_resolve_independently(zone_set: ZoneSet) -> None:
    observations = assign_zones([(0, 0.0, [(1, 45.0, 50.0)])], zone_set)

    # x=45 est dans le vide fonctionnel [40, 60] mais dans la zone commerciale
    # gauche : les deux couches ne se contaminent pas.
    assert observations[0].functional_zone_id is None
    assert observations[0].commercial_zone_id == 0


def test_track_lost_at_end_of_clip_is_not_an_exit(observations, zone_set: ZoneSet) -> None:
    segments = build_segments(observations, zone_set, "functional", fps_effective=10.0)

    events = zone_events(observations, segments, zone_set, "functional")
    pairs = [(row["zone_id"], row["event"], row["frame_idx"]) for row in events]

    assert pairs == [
        (0, "enter", 0),
        (0, "exit", 3),
        (1, "enter", 6),
        (1, "end_of_clip", 7),
    ]


def test_gap_in_same_zone_is_not_an_exit(zone_set: ZoneSet) -> None:
    items = [
        Observation(0, 0.0, 1, 10.0, 50.0, 0, 0),
        Observation(1, 0.1, 1, 10.0, 50.0, 0, 0),
        Observation(10, 1.0, 1, 10.0, 50.0, 0, 0),
        Observation(11, 1.1, 1, 10.0, 50.0, 0, 0),
    ]
    segments = build_segments(items, zone_set, "functional", 10.0, max_gap_frames=1)
    assert len(segments) == 2

    events = zone_events(items, segments, zone_set, "functional")
    kinds = [(row["event"], row["frame_idx"]) for row in events]

    assert kinds == [("enter", 0), ("gap", 1), ("enter", 10), ("end_of_clip", 11)]
    assert all(row["event"] != "exit" for row in events)


def test_dwell_sum_never_exceeds_track_duration(observations, zone_set: ZoneSet) -> None:
    fps = 10.0
    segments = build_segments(observations, zone_set, "functional", fps_effective=fps)
    frames = [obs.frame_idx for obs in observations]
    duration_s = (max(frames) - min(frames) + 1) / fps
    total_dwell_s = sum(segment.dwell_s for segment in segments)

    assert total_dwell_s == pytest.approx(0.6)
    assert total_dwell_s <= duration_s + 1 / fps + 1e-9


def test_flow_matrix_names_and_shares(observations, zone_set: ZoneSet) -> None:
    segments = build_segments(observations, zone_set, "functional", fps_effective=10.0)

    rows = flow_matrix(segments, "functional", zone_set)
    by_edge = {(row["from_zone"], row["to_zone"]): row for row in rows}

    outside_to_left = by_edge[(None, 0)]
    assert outside_to_left["from_zone_name"] == "OUTSIDE"
    assert outside_to_left["to_zone_name"] == "gauche"
    assert outside_to_left["count"] == 1
    assert outside_to_left["share_from_origin"] == pytest.approx(1.0)

    left_to_right = by_edge[(0, 1)]
    assert left_to_right["from_zone_name"] == "gauche"
    assert left_to_right["to_zone_name"] == "droite"
    assert left_to_right["share_from_origin"] == pytest.approx(1.0)


def test_enter_events_match_zone_visits(observations, zone_set: ZoneSet) -> None:
    segments = build_segments(observations, zone_set, "functional", fps_effective=10.0)
    metrics = zone_metrics(observations, segments, zone_set, "functional", n_frames_processed=8)
    events = zone_events(observations, segments, zone_set, "functional")

    entries_by_zone: dict[int, int] = {}
    for row in events:
        if row["event"] == "enter":
            entries_by_zone[int(row["zone_id"])] = entries_by_zone.get(int(row["zone_id"]), 0) + 1

    for metric in metrics:
        assert entries_by_zone.get(int(metric["zone_id"]), 0) == metric["n_visits"]


def test_temporal_hysteresis_ignores_border_flicker(zone_set: ZoneSet) -> None:
    frames = [
        (0, 0.0, [(1, 20.0, 50.0)]),
        (1, 0.1, [(1, 20.0, 50.0)]),
        (2, 0.2, [(1, 20.0, 50.0)]),
        (3, 0.3, [(1, 50.0, 50.0)]),  # unique frame dans le couloir : bruit
        (4, 0.4, [(1, 20.0, 50.0)]),
        (5, 0.5, [(1, 20.0, 50.0)]),
    ]
    observations = assign_zones(
        frames, zone_set, hysteresis_px=0.0, enter_frames=3, exit_frames=3
    )

    # L'entree n'est publiee qu'apres 3 observations consecutives ; une sortie
    # d'une seule frame ne la retire pas.
    assert [obs.functional_zone_id for obs in observations] == [None, None, 0, 0, 0, 0]


def test_temporal_hysteresis_rejects_short_entry(zone_set: ZoneSet) -> None:
    frames = [
        (0, 0.0, [(1, 50.0, 50.0)]),
        (1, 0.1, [(1, 50.0, 50.0)]),
        (2, 0.2, [(1, 50.0, 50.0)]),
        (3, 0.3, [(1, 20.0, 50.0)]),  # une seule observation dans la zone
        (4, 0.4, [(1, 50.0, 50.0)]),
        (5, 0.5, [(1, 50.0, 50.0)]),
    ]
    observations = assign_zones(
        frames, zone_set, hysteresis_px=0.0, enter_frames=3, exit_frames=3
    )

    assert all(obs.functional_zone_id is None for obs in observations)


def test_temporal_hysteresis_rejects_invalid_parameters(zone_set: ZoneSet) -> None:
    with pytest.raises(ValueError):
        assign_zones([], zone_set, enter_frames=0)
    with pytest.raises(ValueError):
        assign_zones([], zone_set, exit_frames=0)
    with pytest.raises(ValueError):
        assign_zones([], zone_set, hysteresis_px=-1.0)


def _zone_observations(frames: list[tuple[int, int | None]]) -> list[Observation]:
    return [
        Observation(frame, frame / 10.0, 1, 10.0, 50.0, zone, zone)
        for frame, zone in frames
    ]


def test_revisit_requires_minimum_absence(zone_set: ZoneSet) -> None:
    items = _zone_observations(
        [(0, 0), (1, 0), (2, 0), (3, None), (4, None), (5, None), (6, None),
         (7, 0), (8, 0)]
    )

    short = build_segments(
        items, zone_set, "functional", 10.0, min_revisit_absence_s=0.5
    )
    long_enough = build_segments(
        items, zone_set, "functional", 10.0, min_revisit_absence_s=0.2
    )

    assert [segment.revisit for segment in short] == [False, False]
    assert [segment.revisit for segment in long_enough] == [False, True]

    metrics = zone_metrics(items, long_enough, zone_set, "functional", n_frames_processed=9)
    left = next(row for row in metrics if row["zone_id"] == 0)
    assert left["n_visits"] == 2
    assert left["revisits"] == 1


def test_revisit_zero_threshold_counts_every_return(zone_set: ZoneSet) -> None:
    items = _zone_observations([(0, 0), (1, 0), (2, None), (3, 0), (4, 0)])
    segments = build_segments(
        items, zone_set, "functional", 10.0, min_revisit_absence_s=0.0
    )

    assert [segment.revisit for segment in segments] == [False, True]


def test_hysteresis_keeps_zone_dwell_within_track_duration(zone_set: ZoneSet) -> None:
    frames = [(frame, frame / 10.0, [(1, 20.0, 50.0)]) for frame in range(6)]
    observations = assign_zones(
        frames, zone_set, hysteresis_px=0.0, enter_frames=3, exit_frames=3
    )
    segments = build_segments(observations, zone_set, "functional", 10.0)
    total_dwell = sum(segment.dwell_s for segment in segments)

    track_duration = (5 - 0 + 1) / 10.0
    assert total_dwell == pytest.approx(4 / 10.0)  # frames 2 a 5 confirmees
    assert total_dwell <= track_duration + 1e-9
