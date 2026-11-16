"""Tests de la demo live separee (aucun artefact, aucune metrique produit)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.live_preview import (
    WATERMARK,
    LiveStats,
    draw_detections,
    draw_hud,
    hud_lines,
    parse_source,
    run_preview,
    source_label,
    validate_frame_size,
)

from shopsight.perception import Detection


def _write_video(path: Path, width: int = 64, height: int = 36, frames: int = 4) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height)
    )
    if not writer.isOpened():
        pytest.skip("codec mp4v indisponible sur cette machine")
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), index * 20 % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


class FakeTracker:
    """Doublure de detecteur : aucune dependance torch pour tester la boucle."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        self.calls.append((frame_idx, ts))
        return [
            Detection(
                frame_idx=frame_idx,
                ts=ts,
                track_id=1,
                bbox=(8.0, 8.0, 32.0, 28.0),
                conf=0.9,
            )
        ]


def test_parse_source_distinguishes_webcam_and_stream() -> None:
    assert parse_source("0") == 0
    assert parse_source(" 2 ") == 2
    assert parse_source("videos/V01.mp4") == "videos/V01.mp4"
    assert parse_source("rtsp://camera/live") == "rtsp://camera/live"
    with pytest.raises(ValueError):
        parse_source("   ")


def test_source_label_hides_rtsp_credentials() -> None:
    assert source_label(0) == "webcam 0"
    assert source_label("videos/V01.mp4") == "V01.mp4"
    label = source_label("rtsp://user:secret@camera.local:554/live")
    assert "secret" not in label
    assert "user" not in label
    assert label == "rtsp://camera.local:554/live"


def test_live_stats_computes_fps_latency_and_percentile() -> None:
    stats = LiveStats()
    stats.record(10.0, 10_000_000)
    stats.record(20.0, 40_000_000)

    assert stats.frames == 2
    assert stats.elapsed_s == pytest.approx(0.04)
    assert stats.average_fps == pytest.approx(50.0)
    assert stats.recent_fps == pytest.approx(33.333, rel=1e-3)
    assert stats.latency_last_ms == pytest.approx(20.0)
    assert stats.latency_mean_ms == pytest.approx(15.0)
    assert stats.latency_p95_ms == pytest.approx(20.0)


def test_live_stats_rejects_negative_measurements() -> None:
    stats = LiveStats()
    with pytest.raises(ValueError):
        stats.record(-1.0, 10)
    with pytest.raises(ValueError):
        stats.record(1.0, -1)


def test_hud_lines_expose_demo_status_and_zone_semantics() -> None:
    stats = LiveStats()
    stats.record(12.0, 10_000_000)
    stats.record(18.0, 40_000_000)

    lines = hud_lines(
        stats,
        source="rtsp://user:secret@camera/live",
        model_path="models/best.pt",
        device="cpu",
        source_fps=30.0,
        zones_enabled=True,
        layer="functional",
    )

    assert lines[0] == WATERMARK
    assert any("source: rtsp://camera/live" in line for line in lines)
    assert any("source: 30.0 fps" in line for line in lines)
    assert any("functional (instantanee)" in line for line in lines)
    assert any("best.pt" in line for line in lines)
    assert not any("secret" in line for line in lines)


def test_draw_hud_and_detections_modify_the_frame(zone_set) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    original = frame.copy()
    draw_hud(frame, [WATERMARK, "source: webcam 0"])
    draw_detections(
        frame,
        [
            Detection(
                frame_idx=0,
                ts=0.0,
                track_id=7,
                bbox=(10.0, 10.0, 40.0, 80.0),
                conf=0.8,
            )
        ],
        zone_set=zone_set,
    )
    assert not np.array_equal(frame, original)


def test_validate_frame_size_rejects_mismatched_zones(zone_set) -> None:
    validate_frame_size(zone_set, 100, 100)
    with pytest.raises(ValueError, match="resolution source"):
        validate_frame_size(zone_set, 64, 36)


def test_run_preview_processes_frames_without_display(tmp_path) -> None:
    video = _write_video(tmp_path / "clip.mp4", frames=4)
    tracker = FakeTracker()

    stats = run_preview(str(video), tracker, display=False, max_frames=3)

    assert stats.frames == 3
    assert [call[0] for call in tracker.calls] == [0, 1, 2]
    assert all(call[1] == pytest.approx(call[0] / 10.0) for call in tracker.calls)


def test_run_preview_rejects_zone_resolution_mismatch(tmp_path, zone_set) -> None:
    video = _write_video(tmp_path / "clip.mp4", frames=2)
    tracker = FakeTracker()

    with pytest.raises(ValueError, match="resolution source"):
        run_preview(str(video), tracker, zone_set=zone_set, display=False)

    assert tracker.calls == []


def test_run_preview_rejects_invalid_inputs(tmp_path) -> None:
    with pytest.raises(ValueError, match="impossible d'ouvrir"):
        run_preview(str(tmp_path / "absent.mp4"), FakeTracker(), display=False)

    video = _write_video(tmp_path / "clip.mp4", frames=1)
    with pytest.raises(ValueError, match="max_frames"):
        run_preview(str(video), FakeTracker(), display=False, max_frames=0)
