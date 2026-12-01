"""Intégration batch du calcul multi-segments par zone et non-régression."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from shopsight import cli, pipeline
from shopsight.config import DetectorConfig, PipelineConfig, ReidConfig
from shopsight.geometry import load_shelf_segment_set
from shopsight.perception import Detection
from shopsight.pipeline import OBSERVATION_COLUMNS
from shopsight.shelf_distance import measured_segments_block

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
        "source": "test multi-segments",
        "zones": [
            {
                "zone_id": 0, "name": "zone", "layer": "functional",
                "category": "test", "polygon": [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]],
            },
            {
                "zone_id": 0, "name": "rayonnage", "layer": "commercial",
                "category": "test", "polygon": [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class FakeDetector:
    """Une piste dont le pied est à (60, 90)."""

    def __init__(self, config: DetectorConfig, logger=None) -> None:
        self.config = config
        self.model_path = "fake"

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        return [Detection(frame_idx, ts, 1, (40.0, 20.0, 80.0, 90.0), 0.9)]


def _write_segments(
    path: Path,
    evidence: Path,
    *,
    confirmed: bool = True,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> Path:
    def segment(segment_id: str, y: float) -> dict[str, object]:
        return {
            "segment_id": segment_id,
            "zone_layer": "commercial",
            "zone_id": 0,
            "x1": 0.0,
            "y1": y,
            "x2": 1.0,
            "y2": y,
            "geometry_valid": True,
            "visual_confirmed": confirmed,
            "visual_evidence_ref": str(evidence) if confirmed else None,
            "visual_confirmation_note": "fixture de test" if confirmed else None,
            "d_ref": 0.5,
        }

    payload = {
        "version": 1,
        "video_width": width,
        "video_height": height,
        "source_image": str(evidence),
        "segments": [segment("haut", 0.5), segment("bas", 0.8)],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run(tmp_path: Path, monkeypatch, segments: Path | None, **overrides) -> tuple[dict, Path]:
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    run_id = overrides.pop("run_id", "test_multi_segments")
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(
            max_frames=3,
            log_level="WARNING",
            zone_enter_frames=1,
            zone_exit_frames=1,
            reid=ReidConfig(min_width_px=8),
        ),
        run_id=run_id,
        shelf_segments_path=segments,
        **overrides,
    )
    return manifest, tmp_path / "runs" / run_id


def test_pipeline_multi_segments_writes_additive_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = tmp_path / "evidence.png"
    evidence.write_bytes(b"fixture - pas une preuve terrain")
    segments = _write_segments(tmp_path / "segments.json", evidence)

    manifest, run_dir = _run(tmp_path, monkeypatch, segments)

    block = manifest["shelf_line_distance"]
    assert block["status"] == "MEASURED"
    assert block["mode"] == "multi_segments"
    assert block["shelf_segments_count"] == 2
    assert block["shelf_visual_confirmed"] is True
    assert block["shelf_nearest_id"] == "bas"
    assert block["d_ref"] == pytest.approx(0.5)
    assert block["distance_m"] is None
    assert manifest["artifacts"]["shelf_distance"] == "shelf_distance.parquet"

    frame = pd.read_parquet(run_dir / "shelf_distance.parquet")
    for column in pipeline.SHELF_DISTANCE_COLUMNS:
        assert column in frame.columns
    assert len(frame) == 3
    assert frame["shelf_nearest_id"].tolist() == ["bas"] * 3
    assert frame["shelf_segments_count"].tolist() == [2] * 3
    assert frame["shelf_visual_confirmed"].tolist() == [True] * 3
    assert frame["zone_layer"].tolist() == ["commercial"] * 3
    assert frame["zone_id"].tolist() == [0] * 3
    assert frame["distance_px"].tolist() == pytest.approx([10.0] * 3)
    assert "distance_m" not in frame.columns


def test_measured_block_skips_nan_when_reporting_nearest_segment(tmp_path) -> None:
    """Un NaN en tête de frame ne doit pas devenir le `shelf_nearest_id` du manifeste."""
    evidence = tmp_path / "evidence.png"
    evidence.write_bytes(b"fixture")
    segments = _write_segments(tmp_path / "segments.json", evidence)
    segment_set = load_shelf_segment_set(segments, width=WIDTH, height=HEIGHT)
    frame = pd.DataFrame({
        "distance_px": [float("nan"), 10.0],
        "distance_norm_diag": [float("nan"), 0.1],
        "shelf_distance_norm": [float("nan"), 0.1],
        "shelf_proximity_score": [None, None],
        "shelf_nearest_id": [float("nan"), "bas"],
        "track_id": [1, 1],
    })

    block = measured_segments_block(
        segment_set, segments, frame, width=WIDTH, height=HEIGHT
    )
    assert block["shelf_nearest_id"] == "bas"
    assert block["shelf_line_id"] == "bas"


def test_pipeline_without_visual_confirmation_stays_pending(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = tmp_path / "evidence.png"
    evidence.write_bytes(b"fixture")
    segments = _write_segments(tmp_path / "segments.json", evidence, confirmed=False)

    manifest, run_dir = _run(tmp_path, monkeypatch, segments)

    block = manifest["shelf_line_distance"]
    assert block["status"] == "PENDING"
    assert "confirmation visuelle" in block["reason"]
    assert block["shelf_nearest_id"] is None
    assert block["shelf_segments_count"] == 0
    assert block["shelf_visual_confirmed"] is False
    assert manifest["artifacts"]["shelf_distance"] is None
    assert not (run_dir / "shelf_distance.parquet").exists()


def test_pipeline_rejects_resolution_mismatch(tmp_path: Path, monkeypatch) -> None:
    evidence = tmp_path / "evidence.png"
    evidence.write_bytes(b"fixture")
    segments = _write_segments(
        tmp_path / "segments.json", evidence, width=640, height=360
    )
    with pytest.raises(ValueError, match="multi-segments"):
        _run(tmp_path, monkeypatch, segments)


def test_pipeline_multi_segments_is_deterministic(tmp_path: Path, monkeypatch) -> None:
    evidence = tmp_path / "evidence.png"
    evidence.write_bytes(b"fixture")
    segments = _write_segments(tmp_path / "segments.json", evidence)

    first_manifest, first_dir = _run(tmp_path, monkeypatch, segments, run_id="run_a")
    second_manifest, second_dir = _run(tmp_path, monkeypatch, segments, run_id="run_b")

    first = pd.read_parquet(first_dir / "shelf_distance.parquet")
    second = pd.read_parquet(second_dir / "shelf_distance.parquet")
    pd.testing.assert_frame_equal(first, second)
    assert first_manifest["shelf_line_distance"]["shelf_nearest_id"] == (
        second_manifest["shelf_line_distance"]["shelf_nearest_id"]
    )


def test_multi_segments_do_not_change_legacy_dst_and_v_d(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = tmp_path / "evidence.png"
    evidence.write_bytes(b"fixture")
    segments = _write_segments(tmp_path / "segments.json", evidence)

    manifest, run_dir = _run(tmp_path, monkeypatch, segments)

    observations = pd.read_parquet(run_dir / "observations.parquet")
    assert list(observations.columns) == OBSERVATION_COLUMNS
    assert "shelf_proximity_score" not in observations.columns
    assert "shelf_distance_norm" not in observations.columns
    reach_k = manifest["config"]["fusion"]["reach_k"]
    for row in observations.itertuples(index=False):
        assert row.v_D == pytest.approx(math.exp(-reach_k * row.mean_dist_norm))
    assert "v_D_semantics" in manifest["shelf_line_distance"]


def test_cli_exposes_multi_segment_option() -> None:
    args = cli._build_parser().parse_args(
        [
            "run", "--video", "clip.mp4", "--zones", "zones.json",
            "--shelf-segments", "segments.json", "--shelf-d-ref", "0.5",
        ]
    )
    assert args.shelf_segments == Path("segments.json")
    assert args.shelf_d_ref == pytest.approx(0.5)
