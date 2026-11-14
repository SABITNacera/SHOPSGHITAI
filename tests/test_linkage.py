"""Tests du linkage post-hoc same-camera (MS5)."""

from __future__ import annotations

import numpy as np
import pytest

from shopsight.perception.linkage import (
    LINK_METHOD_RAW,
    LINK_METHOD_REID,
    build_tracklets,
    build_visits,
    candidate_links,
    select_links,
)
from shopsight.perception.reid import TrackDescriptor
from shopsight.spatial import Observation, Segment

FPS = 10.0
DIAG = 100.0


def _obs(frame: int, track_id: int, x: float = 10.0, zone: int | None = 0) -> Observation:
    return Observation(
        frame_idx=frame,
        ts=frame / FPS,
        track_id=track_id,
        x=x,
        y=50.0,
        functional_zone_id=zone,
        commercial_zone_id=zone,
    )


def _descriptor(track_id: int, slot: int, dims: int = 8) -> TrackDescriptor:
    vector = np.zeros(dims, dtype=float)
    vector[slot] = 1.0
    return TrackDescriptor(
        track_id=track_id,
        backend="hsv_histogram",
        vector=vector,
        n_crops=5,
    )


def _segment(
    track_id: int,
    zone_id: int,
    start: int,
    end: int,
    name: str = "ignored",
) -> Segment:
    return Segment(
        layer="functional",
        zone_id=zone_id,
        track_id=track_id,
        start_frame=start,
        end_frame=end,
        start_ts=start / FPS,
        end_ts=end / FPS,
        n_frames=end - start + 1,
        dwell_s=(end - start + 1) / FPS,
        mean_dist_norm=0.1,
    )


def test_build_tracklets_resumes_tracks_and_descriptors() -> None:
    observations = [
        _obs(frame, 1) for frame in range(4)
    ] + [
        _obs(frame, 2, x=20.0) for frame in range(10, 14)
    ]
    descriptors = {1: _descriptor(1, 0), 2: _descriptor(2, 1)}

    tracklets = build_tracklets(observations, descriptors, camera_id="V01")
    by_id = {tracklet.track_id: tracklet for tracklet in tracklets}

    assert set(by_id) == {1, 2}
    assert by_id[1].start_frame == 0
    assert by_id[1].end_frame == 3
    assert by_id[1].n_observations == 4
    assert by_id[1].first_x == 10.0
    assert by_id[1].last_x == 10.0
    assert by_id[1].descriptor is not None
    assert by_id[1].n_descriptor_crops == 5
    assert by_id[1].camera_id == "V01"
    assert by_id[2].start_frame == 10
    assert by_id[2].descriptor is not None


def test_missing_descriptor_leaves_tracklet_unlinkable() -> None:
    tracklets = build_tracklets([_obs(frame, 4) for frame in range(3)], {})

    assert tracklets[0].descriptor is None
    assert tracklets[0].n_descriptor_crops == 0


def test_candidate_requires_temporal_order_and_auditable_fields() -> None:
    observations = [_obs(frame, 1) for frame in range(4)] + [
        _obs(frame, 2, x=12.0) for frame in range(20, 24)
    ]
    descriptors = {1: _descriptor(1, 0), 2: _descriptor(2, 0)}
    tracklets = build_tracklets(observations, descriptors)

    candidates = candidate_links(
        tracklets,
        FPS,
        DIAG,
        similarity_threshold=0.75,
        min_gap_s=0.5,
        max_gap_s=600.0,
        max_distance_norm=0.5,
        time_tau_s=60.0,
    )

    assert len(candidates) == 1
    link = candidates[0]
    assert link["from_track"] == 1
    assert link["to_track"] == 2
    assert link["similarity"] == pytest.approx(1.0)
    assert link["gap_frames"] == 16
    assert link["gap_s"] == pytest.approx(1.6)
    assert link["distance_px"] == pytest.approx(2.0)
    assert link["distance_norm"] == pytest.approx(0.02)
    assert 0.0 < link["score"] <= 1.0
    assert link["method"] == LINK_METHOD_REID


def test_candidate_rejects_overlap_gap_distance_and_appearance() -> None:
    descriptors = {1: _descriptor(1, 0), 2: _descriptor(2, 0), 3: _descriptor(3, 1)}

    overlap = build_tracklets(
        [_obs(frame, 1) for frame in range(6)] + [_obs(frame, 2) for frame in range(4, 8)],
        descriptors,
    )
    assert candidate_links(overlap, FPS, DIAG) == []

    short_gap = build_tracklets(
        [_obs(frame, 1) for frame in range(4)] + [_obs(frame, 2) for frame in range(5, 9)],
        descriptors,
    )
    assert candidate_links(short_gap, FPS, DIAG, min_gap_s=0.5) == []

    far = build_tracklets(
        [_obs(frame, 1) for frame in range(4)]
        + [_obs(frame, 2, x=300.0) for frame in range(20, 24)],
        descriptors,
    )
    assert candidate_links(far, FPS, DIAG, max_distance_norm=0.5) == []

    different = build_tracklets(
        [_obs(frame, 1) for frame in range(4)]
        + [_obs(frame, 3, x=12.0) for frame in range(20, 24)],
        descriptors,
    )
    assert candidate_links(different, FPS, DIAG, similarity_threshold=0.75) == []


def test_greedy_selection_enforces_one_successor_and_one_predecessor() -> None:
    candidates = [
        {
            "camera_id": "V01",
            "from_track": 1,
            "to_track": 3,
            "from_start_frame": 0,
            "from_end_frame": 3,
            "to_start_frame": 20,
            "to_end_frame": 23,
            "similarity": 0.95,
            "gap_frames": 16,
            "gap_s": 1.6,
            "distance_px": 1.0,
            "distance_norm": 0.01,
            "time_score": 0.9,
            "space_score": 0.99,
            "score": 0.95,
            "from_zone_id": 0,
            "to_zone_id": 1,
            "method": LINK_METHOD_REID,
        },
        {
            "camera_id": "V01",
            "from_track": 1,
            "to_track": 2,
            "from_start_frame": 0,
            "from_end_frame": 3,
            "to_start_frame": 10,
            "to_end_frame": 13,
            "similarity": 0.90,
            "gap_frames": 6,
            "gap_s": 0.6,
            "distance_px": 2.0,
            "distance_norm": 0.02,
            "time_score": 0.9,
            "space_score": 0.98,
            "score": 0.90,
            "from_zone_id": 0,
            "to_zone_id": 0,
            "method": LINK_METHOD_REID,
        },
        {
            "camera_id": "V01",
            "from_track": 2,
            "to_track": 3,
            "from_start_frame": 10,
            "from_end_frame": 13,
            "to_start_frame": 20,
            "to_end_frame": 23,
            "similarity": 0.92,
            "gap_frames": 6,
            "gap_s": 0.6,
            "distance_px": 2.0,
            "distance_norm": 0.02,
            "time_score": 0.9,
            "space_score": 0.98,
            "score": 0.92,
            "from_zone_id": 0,
            "to_zone_id": 1,
            "method": LINK_METHOD_REID,
        },
    ]

    links = select_links(candidates, zone_names={0: "gauche", 1: "droite"})

    assert [(row["from_track"], row["to_track"]) for row in links] == [(1, 3)]
    assert links[0]["link_id"] == "L0001"
    assert links[0]["from_zone_name"] == "gauche"
    assert links[0]["to_zone_name"] == "droite"


def test_select_links_names_outside_zone() -> None:
    candidate = {
        "camera_id": "V01",
        "from_track": 1,
        "to_track": 2,
        "from_start_frame": 0,
        "from_end_frame": 3,
        "to_start_frame": 10,
        "to_end_frame": 13,
        "similarity": 0.9,
        "gap_frames": 6,
        "gap_s": 0.6,
        "distance_px": 1.0,
        "distance_norm": 0.01,
        "time_score": 0.9,
        "space_score": 0.99,
        "score": 0.9,
        "from_zone_id": None,
        "to_zone_id": 0,
        "method": LINK_METHOD_REID,
    }

    links = select_links([candidate], zone_names={0: "gauche"})

    assert links[0]["from_zone_name"] == "OUTSIDE"
    assert links[0]["to_zone_name"] == "gauche"


def test_build_visits_chains_and_audits_links() -> None:
    observations = (
        [_obs(frame, 1) for frame in range(4)]
        + [_obs(frame, 2, x=12.0) for frame in range(10, 14)]
        + [_obs(frame, 3, x=20.0) for frame in range(20, 24)]
    )
    descriptors = {1: _descriptor(1, 0), 2: _descriptor(2, 0)}
    tracklets = build_tracklets(observations, descriptors)
    candidates = candidate_links(tracklets, FPS, DIAG)
    links = select_links(candidates, zone_names={0: "gauche"})
    segments = [
        _segment(1, 0, 0, 3),
        _segment(2, 0, 10, 13),
        _segment(3, 0, 20, 23),
    ]

    visits = build_visits(
        tracklets,
        links,
        segments,
        camera_id="V01",
        zone_names={0: "gauche"},
    )

    assert len(visits) == 2
    linked = visits[0]
    assert linked["track_uids"] == [1, 2]
    assert linked["n_tracklets"] == 2
    assert linked["n_observations"] == 8
    assert linked["start_frame"] == 0
    assert linked["end_frame"] == 13
    assert linked["start_ts_ms"] == 0
    assert linked["zone_sequence"] == ["gauche", "gauche"]
    assert linked["revisit_count"] == 1
    assert linked["link_method"] == LINK_METHOD_REID
    assert linked["link_confidence"] == pytest.approx(links[0]["score"])

    isolated = visits[1]
    assert isolated["track_uids"] == [3]
    assert isolated["link_method"] == LINK_METHOD_RAW
    assert isolated["link_confidence"] is None


def test_build_visits_rejects_overlap_and_multiple_edges() -> None:
    observations = (
        [_obs(frame, 1) for frame in range(4)]
        + [_obs(frame, 2, x=12.0) for frame in range(3, 7)]
        + [_obs(frame, 3, x=20.0) for frame in range(20, 24)]
    )
    tracklets = build_tracklets(
        observations,
        {1: _descriptor(1, 0), 2: _descriptor(2, 0), 3: _descriptor(3, 0)},
    )
    overlapping_link = {
        "from_track": 1,
        "to_track": 2,
        "score": 0.9,
    }
    with pytest.raises(ValueError):
        build_visits(tracklets, [overlapping_link], [], zone_names={})

    links = [
        {"from_track": 1, "to_track": 2, "score": 0.9},
        {"from_track": 1, "to_track": 3, "score": 0.8},
    ]
    with pytest.raises(ValueError):
        build_visits(tracklets, links, [], zone_names={})
