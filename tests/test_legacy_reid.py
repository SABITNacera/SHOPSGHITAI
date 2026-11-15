"""Tests de reproductibilite du Re-ID legacy.

Le Re-ID ne doit jamais dependre de l'horloge murale : la fenetre de
recuperation est exprimee en frames et un meme scenario doit produire
exactement le meme mapping. Le module est charge par chemin pour ne pas
polluer ``sys.path`` avec le nom generique ``core``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "legacy"
    / "cctv_heatmap"
    / "core"
    / "reid.py"
)
SPEC = importlib.util.spec_from_file_location("legacy_reid", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
legacy_reid = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = legacy_reid
SPEC.loader.exec_module(legacy_reid)

ReIDManager = legacy_reid.ReIDManager

BBOX = (60, 40, 100, 120)  # hauteur 80 px, point de pied (80, 120)


def make_frame() -> np.ndarray:
    """Frame synthetique deterministe et texturee (histogramme non plat)."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(160, 240, 3), dtype=np.uint8)


def make_manager(fps: float = 10.0, max_lost: float = 3.0) -> object:
    return ReIDManager(
        fps=fps,
        max_lost_age_seconds=max_lost,
        match_threshold=0.55,
        max_distance_px=150.0,
    )


def prepare_lost_track(fps: float = 10.0, max_lost: float = 3.0):
    """Cree une piste 1 vue frame 0 puis perdue frame 1."""
    manager = make_manager(fps=fps, max_lost=max_lost)
    frame = make_frame()
    manager.update_active({1}, 0)
    assert manager.resolve(1, BBOX, frame) == 1
    manager.update_active(set(), 1)
    assert manager.lost_count == 1
    return manager, frame


def test_module_does_not_import_wall_clock() -> None:
    assert not hasattr(legacy_reid, "time")


def test_identical_scenarios_produce_identical_mappings() -> None:
    def scenario():
        manager = make_manager()
        frame = make_frame()
        resolved = []
        for frame_idx in range(1, 11):
            manager.update_active({1}, frame_idx)
            resolved.append(manager.resolve(1, BBOX, frame))
        for frame_idx in range(11, 15):
            manager.update_active(set(), frame_idx)
        manager.update_active({2}, 15)
        resolved.append(manager.resolve(2, BBOX, frame))
        return resolved, manager

    first, first_manager = scenario()
    second, second_manager = scenario()

    assert first == second
    assert first[-1] == 1  # piste perdue depuis 4 frames : recuperee
    assert first_manager._id_map == second_manager._id_map
    assert first_manager.get_resolved_id(2) == second_manager.get_resolved_id(2) == 1


def test_lost_track_expires_after_max_age_frames() -> None:
    assert make_manager(fps=10.0, max_lost=3.0).max_age_frames == 30

    kept, frame = prepare_lost_track()
    for frame_idx in range(2, 32):  # derniere frame 31 : ecart 30 <= 30
        kept.update_active(set(), frame_idx)
    assert kept.lost_count == 1
    assert kept.resolve(2, BBOX, frame) == 1

    expired, frame = prepare_lost_track()
    for frame_idx in range(2, 33):  # derniere frame 32 : ecart 31 > 30
        expired.update_active(set(), frame_idx)
    assert expired.lost_count == 0
    assert expired.resolve(3, BBOX, frame) == 3


def test_recovery_window_scales_with_fps() -> None:
    slow = make_manager(fps=10.0, max_lost=3.0)
    fast = make_manager(fps=100.0, max_lost=3.0)

    assert slow.max_age_frames == 30
    assert fast.max_age_frames == 300

    for manager in (slow, fast):
        frame = make_frame()
        manager.update_active({1}, 0)
        manager.resolve(1, BBOX, frame)
        manager.update_active(set(), 1)
        for frame_idx in range(2, 33):
            manager.update_active(set(), frame_idx)

    assert slow.lost_count == 0   # 30 frames a 10 fps = 3 s
    assert fast.lost_count == 1   # 30 frames a 100 fps = 0,3 s


def test_explicit_and_implicit_frame_indices_are_equivalent() -> None:
    explicit = make_manager()
    implicit = make_manager()
    frame = make_frame()

    for frame_idx in range(0, 12):
        explicit.update_active({1}, frame_idx)
        implicit.update_active({1})
        assert explicit.resolve(1, BBOX, frame) == 1
        assert implicit.resolve(1, BBOX, frame) == 1

    for _ in range(4):
        explicit.update_active(set())
        implicit.update_active(set())

    assert explicit.resolve(2, BBOX, frame) == 1
    assert implicit.resolve(2, BBOX, frame) == 1
    assert explicit.lost_count == implicit.lost_count == 0
    assert explicit._id_map == implicit._id_map
