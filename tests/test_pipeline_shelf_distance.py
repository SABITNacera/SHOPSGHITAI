"""Integration du trait d'etagere optionnel dans un run complet simule."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from shopsight import pipeline
from shopsight.config import DetectorConfig, PipelineConfig, ReidConfig
from shopsight.perception import Detection

WIDTH, HEIGHT, FPS, FRAMES = 160, 100, 10.0, 6


def _write_video(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("codec mp4v indisponible")
    try:
        for index in range(FRAMES):
            writer.write(np.full((HEIGHT, WIDTH, 3), 40 + index, dtype=np.uint8))
    finally:
        writer.release()
    return path


def _write_zones(path: Path) -> Path:
    payload = {
        "version": 2,
        "video_width": WIDTH,
        "video_height": HEIGHT,
        "source": "test",
        "zones": [
            {
                "zone_id": 0, "name": "zone", "layer": "functional",
                "category": "test", "polygon": [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]],
            },
            {
                "zone_id": 0, "name": "shelf", "layer": "commercial",
                "category": "test", "polygon": [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class FakeDetector:
    """Une piste dont le pied est a (60, 90) : a 40 px du trait y = 50."""

    def __init__(self, config: DetectorConfig, logger=None) -> None:
        self.config = config
        self.model_path = "fake"

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        return [Detection(frame_idx, ts, 1, (40.0, 20.0, 80.0, 90.0), 0.9)]


def _run(tmp_path: Path, monkeypatch, shelf_line: Path | None) -> tuple[dict, Path]:
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(max_frames=3, log_level="WARNING", reid=ReidConfig(min_width_px=8)),
        run_id="test_shelf",
        shelf_line_path=shelf_line,
    )
    return manifest, tmp_path / "runs" / "test_shelf"


def test_pipeline_without_segment_reports_pending_without_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    manifest, run_dir = _run(tmp_path, monkeypatch, None)

    block = manifest["shelf_line_distance"]
    assert block["status"] == "PENDING"
    assert block["reason"]
    assert block["artifact"] is None
    assert block["evaluation_scope"] == "same_clip"
    assert manifest["artifacts"]["shelf_distance"] is None
    assert not (run_dir / "shelf_distance.parquet").exists()
    assert (run_dir / "tracks.parquet").is_file()


def test_pipeline_with_segment_writes_per_observation_distances(
    tmp_path: Path, monkeypatch
) -> None:
    shelf_line = tmp_path / "shelf_line.json"
    shelf_line.write_text(
        json.dumps({"x1": 0.0, "y1": 50.0, "x2": 160.0, "y2": 50.0}),
        encoding="utf-8",
    )

    manifest, run_dir = _run(tmp_path, monkeypatch, shelf_line)

    block = manifest["shelf_line_distance"]
    assert block["status"] == "MEASURED"
    assert block["geometry"]["path"] == str(shelf_line)
    assert len(block["geometry"]["sha256"]) == 64
    assert block["geometry"]["length_px"] == pytest.approx(160.0)
    assert block["point"] == "bottom_center"
    assert block["normalization"] == "distance_px / hypot(video_width, video_height)"
    assert block["distance_unit"] == "pixels"
    assert block["distance_m"] is None
    assert block["calibration_status"] == "PENDING"
    assert block["n_observations"] == 3
    assert block["mean_distance_px"] == pytest.approx(40.0)
    assert manifest["artifacts"]["shelf_distance"] == "shelf_distance.parquet"

    frame = pd.read_parquet(run_dir / "shelf_distance.parquet")
    assert len(frame) == 3
    assert frame["distance_px"].tolist() == pytest.approx([40.0, 40.0, 40.0])
    assert frame["distance_norm_diag"].tolist() == pytest.approx(
        [round(40.0 / (WIDTH**2 + HEIGHT**2) ** 0.5, 6)] * 3
    )
    assert "distance_m" not in frame.columns


def test_pipeline_rejects_invalid_segment_configuration(
    tmp_path: Path, monkeypatch
) -> None:
    shelf_line = tmp_path / "shelf_line.json"
    shelf_line.write_text(
        json.dumps({"x1": 0.0, "y1": 50.0, "x2": 0.0, "y2": 50.0}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, shelf_line)
