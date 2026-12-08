"""Intégration batch : garde-fou, artefact dédié et non-régression DST/M3."""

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
from shopsight.perception import Detection
from shopsight.pipeline import OBSERVATION_COLUMNS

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


def _write_evidence(path: Path) -> Path:
    path.write_bytes(b"fixture de test - pas une preuve terrain")
    return path


def _write_shelf_line(
    path: Path,
    evidence: Path,
    *,
    validated: bool,
    d_ref: float | None = 0.5,
    degenerate: bool = False,
) -> Path:
    payload: dict[str, object] = {
        "line_id": "fixture_test",
        "x1": 0.0,
        "y1": 50.0,
        "x2": 0.0 if degenerate else float(WIDTH),
        "y2": 50.0,
        "validated": validated,
        "visual_evidence_ref": str(evidence),
        "d_ref": d_ref,
    }
    if not validated:
        payload = {"line_id": "fixture_test", "x1": 0.0, "y1": 50.0,
                   "x2": float(WIDTH), "y2": 50.0}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class FakeDetector:
    """Une piste dont le pied est à (60, 90) : à 40 px du trait y = 50."""

    def __init__(self, config: DetectorConfig, logger=None) -> None:
        self.config = config
        self.model_path = "fake"

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        return [Detection(frame_idx, ts, 1, (40.0, 20.0, 80.0, 90.0), 0.9)]


def _run(
    tmp_path: Path,
    monkeypatch,
    shelf_line: Path | None,
    *,
    shelf_d_ref: float | None = None,
) -> tuple[dict, Path]:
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
        shelf_d_ref=shelf_d_ref,
    )
    return manifest, tmp_path / "runs" / "test_shelf"


def test_pipeline_without_geometry_reports_pending_without_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    manifest, run_dir = _run(tmp_path, monkeypatch, None)
    block = manifest["shelf_line_distance"]
    assert block["status"] == "PENDING"
    assert block["reason"]
    assert block["shelf_geometry_valid"] is False
    assert block["shelf_distance_norm"] is None
    assert block["shelf_proximity_score"] is None
    assert all(value is None for value in block["coordinates"].values())
    assert block["distance_m"] is None
    assert block["artifact"] is None
    assert manifest["artifacts"]["shelf_distance"] is None
    assert not (run_dir / "shelf_distance.parquet").exists()
    assert (run_dir / "tracks.parquet").is_file()


def test_pipeline_with_unvalidated_geometry_still_pending(tmp_path: Path, monkeypatch) -> None:
    """Sans preuve visuelle, des coordonnées fournies ne suffisent pas."""
    shelf_line = _write_shelf_line(
        tmp_path / "shelf_line.json", _write_evidence(tmp_path / "evidence.png"),
        validated=False,
    )
    manifest, run_dir = _run(tmp_path, monkeypatch, shelf_line)
    block = manifest["shelf_line_distance"]
    assert block["status"] == "PENDING"
    assert "preuve visuelle" in block["reason"]
    assert block["shelf_proximity_score"] is None
    assert block["artifact"] is None
    assert not (run_dir / "shelf_distance.parquet").exists()


def test_pipeline_with_validated_geometry_writes_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = _write_evidence(tmp_path / "evidence.png")
    shelf_line = _write_shelf_line(tmp_path / "shelf_line.json", evidence, validated=True)

    manifest, run_dir = _run(tmp_path, monkeypatch, shelf_line)

    block = manifest["shelf_line_distance"]
    assert block["status"] == "MEASURED"
    assert block["geometry"]["path"] == str(shelf_line)
    assert len(block["geometry"]["sha256"]) == 64
    assert block["shelf_line_id"] == "fixture_test"
    assert block["shelf_geometry_valid"] is True
    assert block["point"] == "bottom_center"
    assert block["normalization"] == "distance_px / hypot(video_width, video_height)"
    assert block["distance_unit"] == "pixels"
    assert block["distance_m"] is None
    assert block["calibration_status"] == "PENDING"
    assert block["d_ref"] == pytest.approx(0.5)
    assert block["n_observations"] == 3
    assert block["mean_distance_px"] == pytest.approx(40.0)
    assert manifest["artifacts"]["shelf_distance"] == "shelf_distance.parquet"

    expected_norm = round(40.0 / math.hypot(WIDTH, HEIGHT), 6)
    expected_score = round(math.exp(-expected_norm / 0.5), 6)
    assert block["shelf_distance_norm"] == pytest.approx(expected_norm)
    assert block["shelf_proximity_score"] == pytest.approx(expected_score)

    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    # Tracking au centre de la boite (60, 55) ; distance au sol au pied (60, 90).
    assert tracks["x"].tolist() == pytest.approx([60.0, 60.0, 60.0])
    assert tracks["y"].tolist() == pytest.approx([55.0, 55.0, 55.0])

    frame = pd.read_parquet(run_dir / "shelf_distance.parquet")
    assert len(frame) == 3
    assert frame["point_x"].tolist() == pytest.approx([60.0, 60.0, 60.0])
    assert frame["point_y"].tolist() == pytest.approx([90.0, 90.0, 90.0])
    assert frame["distance_px"].tolist() == pytest.approx([40.0, 40.0, 40.0])
    assert frame["shelf_distance_norm"].tolist() == pytest.approx([expected_norm] * 3)
    assert frame["shelf_proximity_score"].tolist() == pytest.approx([expected_score] * 3)
    assert frame["shelf_geometry_valid"].tolist() == [True, True, True]
    assert frame["shelf_line_id"].tolist() == ["fixture_test"] * 3
    assert "distance_m" not in frame.columns


def test_pipeline_cli_d_ref_override_and_without_d_ref(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = _write_evidence(tmp_path / "evidence.png")
    shelf_line = _write_shelf_line(
        tmp_path / "shelf_line.json", evidence, validated=True, d_ref=None
    )

    manifest, run_dir = _run(tmp_path, monkeypatch, shelf_line, shelf_d_ref=0.25)
    block = manifest["shelf_line_distance"]
    assert block["d_ref"] == pytest.approx(0.25)
    assert block["shelf_proximity_score"] is not None
    assert (run_dir / "shelf_distance.parquet").is_file()

    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, shelf_line, shelf_d_ref=0.0)


def test_pipeline_rejects_invalid_validated_geometry(tmp_path: Path, monkeypatch) -> None:
    shelf_line = _write_shelf_line(
        tmp_path / "shelf_line.json",
        _write_evidence(tmp_path / "evidence.png"),
        validated=True,
        degenerate=True,
    )
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, shelf_line)


def test_pipeline_legacy_dst_columns_and_v_d_unchanged(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = _write_evidence(tmp_path / "evidence.png")
    shelf_line = _write_shelf_line(tmp_path / "shelf_line.json", evidence, validated=True)
    manifest, run_dir = _run(tmp_path, monkeypatch, shelf_line)

    observations = pd.read_parquet(run_dir / "observations.parquet")
    assert list(observations.columns) == OBSERVATION_COLUMNS
    assert "shelf_proximity_score" not in observations.columns
    assert "shelf_distance_norm" not in observations.columns
    reach_k = manifest["config"]["fusion"]["reach_k"]
    for row in observations.itertuples(index=False):
        assert row.v_D == pytest.approx(math.exp(-reach_k * row.mean_dist_norm))
    assert "v_D_semantics" in manifest["shelf_line_distance"]


def test_cli_exposes_shelf_geometry_options() -> None:
    args = cli._build_parser().parse_args(
        [
            "run", "--video", "clip.mp4", "--zones", "zones.json",
            "--shelf-line", "shelf_line.json", "--shelf-d-ref", "0.5",
        ]
    )
    assert args.shelf_line == Path("shelf_line.json")
    assert args.shelf_d_ref == pytest.approx(0.5)
