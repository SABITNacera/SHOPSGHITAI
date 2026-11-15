"""Tests de coherence des metriques du prototype legacy.

Le legacy ne doit jamais produire un dwell superieur a la duree observee, une
distance de plusieurs kilometres sur un clip de quelques metres, ni compter une
seule frame plusieurs fois. Ces tests chargent ``core/metrics_DST.py`` par
chemin pour eviter de modifier le ``sys.path`` global avec le nom generique
``core``.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "legacy"
    / "cctv_heatmap"
    / "core"
    / "metrics_DST.py"
)
SPEC = importlib.util.spec_from_file_location("legacy_metrics_dst", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
legacy_metrics = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = legacy_metrics
SPEC.loader.exec_module(legacy_metrics)

MetricsEngine = legacy_metrics.MetricsEngine
dedupe_detections = legacy_metrics.dedupe_detections

ZONES = [
    {"name": "A", "polygon": [[0, 0], [100, 0], [100, 200], [0, 200]]},
    {"name": "B", "polygon": [[100, 0], [200, 0], [200, 200], [100, 200]]},
]


@dataclass
class FakeDetection:
    """Detection minimale : centroide et point de pied confondus."""

    track_id: int
    x: float
    y: float = 100.0
    confidence: float = 0.9
    height: float = 100.0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x - 10.0, self.y - self.height, self.x + 10.0, self.y)

    @property
    def centroid(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def foot_point(self) -> tuple[float, float]:
        return (self.x, self.y)


def make_engine(fps: float = 10.0) -> object:
    return MetricsEngine(zones=ZONES, fps=fps, pixels_per_meter=100.0)


def feed(engine: object, x: float, frames: int = 1, track_id: int = 1) -> None:
    for _ in range(frames):
        engine.update([FakeDetection(track_id=track_id, x=x)])


def test_dedupe_keeps_highest_confidence_once_per_track() -> None:
    low = FakeDetection(track_id=1, x=10.0, confidence=0.4)
    high = FakeDetection(track_id=1, x=90.0, confidence=0.9)
    other = FakeDetection(track_id=2, x=20.0, confidence=0.5)

    kept = dedupe_detections([low, high, other])

    assert [det.track_id for det in kept] == [1, 2]
    assert kept[0] is high


def test_duplicate_detections_do_not_inflate_dwell() -> None:
    engine = make_engine()
    detections = [
        FakeDetection(track_id=1, x=10.0, confidence=0.4),
        FakeDetection(track_id=1, x=50.0, confidence=0.9),
        FakeDetection(track_id=1, x=90.0, confidence=0.6),
    ]

    tracks = engine.update(detections)

    assert tracks[1].frame_count == 1
    assert tracks[1].dwell_time_seconds == pytest.approx(0.1)


def test_dwell_never_exceeds_observed_span_with_duplicates() -> None:
    engine = make_engine()
    frames = 50
    for _ in range(frames):
        engine.update(
            [
                FakeDetection(track_id=1, x=10.0),
                FakeDetection(track_id=1, x=12.0, confidence=0.5),
                FakeDetection(track_id=1, x=14.0, confidence=0.4),
            ]
        )

    track = engine.get_all_tracks()[1]

    assert track.dwell_time_seconds == pytest.approx(frames / 10.0)
    assert track.dwell_time_seconds <= frames / 10.0


def test_distance_accumulates_between_consecutive_frames() -> None:
    engine = make_engine()
    for x in (10.0, 20.0, 30.0):
        engine.update([FakeDetection(track_id=1, x=x)])

    track = engine.get_all_tracks()[1]

    assert track.total_distance_px == pytest.approx(20.0)


def test_distance_ignores_gap_after_occlusion() -> None:
    engine = make_engine()
    engine.update([FakeDetection(track_id=1, x=10.0)])
    engine.update([])  # aucune detection : la piste est vue frame 1 puis frame 3
    engine.update([FakeDetection(track_id=1, x=500.0)])

    track = engine.get_all_tracks()[1]

    assert track.total_distance_px == pytest.approx(0.0)


def test_distance_ignores_impossible_step() -> None:
    engine = make_engine()
    engine.update([FakeDetection(track_id=1, x=10.0)])
    engine.update([FakeDetection(track_id=1, x=510.0)])

    track = engine.get_all_tracks()[1]

    assert track.total_distance_px == pytest.approx(0.0)


def test_distance_accepts_plausible_step() -> None:
    engine = make_engine()
    engine.update([FakeDetection(track_id=1, x=10.0)])
    engine.update([FakeDetection(track_id=1, x=150.0)])

    track = engine.get_all_tracks()[1]

    assert track.total_distance_px == pytest.approx(140.0)


def test_first_entry_is_not_a_revisit() -> None:
    engine = make_engine()
    for _ in range(3):
        engine.update([FakeDetection(track_id=1, x=10.0)])

    assert engine.get_all_tracks()[1].revisit_count == 0


def test_revisit_counts_reentry_into_a_zone() -> None:
    engine = make_engine()
    feed(engine, x=10.0, frames=6)    # A
    feed(engine, x=120.0, frames=6)   # B
    feed(engine, x=10.0)              # A, deja vue

    assert engine.get_all_tracks()[1].revisit_count == 1


def test_boundary_flicker_is_not_a_revisit() -> None:
    engine = make_engine()
    feed(engine, x=10.0, frames=10)   # A
    feed(engine, x=120.0, frames=2)   # B, clignotement sur la frontiere
    feed(engine, x=10.0, frames=2)    # A

    assert engine.get_all_tracks()[1].revisit_count == 0


def test_zone_change_is_not_a_revisit() -> None:
    engine = make_engine()
    engine.update([FakeDetection(track_id=1, x=10.0)])   # A
    engine.update([FakeDetection(track_id=1, x=120.0)])  # B
    engine.update([FakeDetection(track_id=1, x=130.0)])  # B

    assert engine.get_all_tracks()[1].revisit_count == 0


def test_reentry_after_leaving_all_zones_is_a_revisit() -> None:
    engine = make_engine()
    feed(engine, x=10.0, frames=6)    # A
    feed(engine, x=300.0, frames=6)   # hors zones
    feed(engine, x=10.0)              # A

    assert engine.get_all_tracks()[1].revisit_count == 1


def test_zone_dwell_counts_each_frame_once() -> None:
    engine = make_engine()
    engine.update(
        [
            FakeDetection(track_id=1, x=10.0),
            FakeDetection(track_id=1, x=12.0, confidence=0.5),
        ]
    )

    track = engine.get_all_tracks()[1]

    assert track.zone_dwells["A"] == pytest.approx(0.1)


def test_zone_counts_only_visible_tracks() -> None:
    engine = make_engine()
    engine.update([FakeDetection(track_id=1, x=10.0), FakeDetection(track_id=2, x=20.0)])
    assert engine.zone_counts() == {"A": 2}

    engine.update([FakeDetection(track_id=1, x=10.0)])
    assert engine.zone_counts() == {"A": 1}


def test_zone_dwell_never_exceeds_track_dwell() -> None:
    engine = make_engine()
    for _ in range(20):
        engine.update(
            [
                FakeDetection(track_id=1, x=10.0),
                FakeDetection(track_id=1, x=11.0, confidence=0.5),
            ]
        )

    track = engine.get_all_tracks()[1]

    assert sum(track.zone_dwells.values()) == pytest.approx(track.dwell_time_seconds)
