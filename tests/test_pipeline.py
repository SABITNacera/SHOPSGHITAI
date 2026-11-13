"""Test d'integration du pipeline complet avec un detecteur simule.

Le detecteur simule rend le test deterministe et rapide : il verifie le cablage
(video -> zones -> segments -> fusion -> artefacts), pas la qualite du modele.
Le smoke test avec le vrai modele YOLO est execute separement en CLI.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from shopsight import pipeline
from shopsight.config import DetectorConfig, PipelineConfig
from shopsight.perception import Detection

WIDTH, HEIGHT, FPS, FRAMES = 160, 100, 10.0, 24


def _write_video(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("codec mp4v indisponible")
    try:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 40 + index, dtype=np.uint8)
            writer.write(frame)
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
                "zone_id": 0, "name": "gauche", "layer": "functional",
                "category": "test", "polygon": [[0, 0], [80, 0], [80, 100], [0, 100]],
            },
            {
                "zone_id": 1, "name": "droite", "layer": "functional",
                "category": "test", "polygon": [[80, 0], [160, 0], [160, 100], [80, 100]],
            },
            {
                "zone_id": 0, "name": "facing", "layer": "commercial",
                "category": "test", "polygon": [[0, 0], [80, 0], [80, 100], [0, 100]],
            },
            {
                "zone_id": 1, "name": "shelf", "layer": "commercial",
                "category": "test", "polygon": [[80, 0], [160, 0], [160, 100], [80, 100]],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class FakeDetector:
    """Deux tracks : l'un traverse gauche -> droite, l'autre reste a gauche."""

    instances: list[FakeDetector] = []

    def __init__(self, config: DetectorConfig, logger=None) -> None:
        self.config = config
        self.model_path = "fake"
        self.calls = 0
        FakeDetector.instances.append(self)

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        self.calls += 1
        shift = frame_idx * 3
        detections = [
            Detection(frame_idx, ts, 1, (10.0, 20.0, 30.0 + shift, 90.0), 0.9),
            Detection(frame_idx, ts, 2, (40.0, 20.0, 70.0, 90.0), 0.8),
        ]
        return detections


@pytest.fixture
def run_artifacts(tmp_path, monkeypatch) -> tuple[dict, Path]:
    FakeDetector.instances.clear()
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(max_gap_frames=2, log_level="WARNING"),
        run_id="test_run",
    )
    return manifest, tmp_path / "runs" / "test_run"


def test_manifest_is_complete(run_artifacts) -> None:
    manifest, _ = run_artifacts
    assert manifest["run_id"] == "test_run"
    assert manifest["summary"]["n_tracks"] == 2
    assert 0.0 <= manifest["summary"]["engagement_rate"] <= 1.0
    assert manifest["processing"]["n_frames_processed"] == FRAMES
    assert manifest["processing"]["fps_effective"] == pytest.approx(FPS)
    assert manifest["evaluation_scope"] == "same_clip"
    assert manifest["limitations"]
    assert manifest["zones"]["n_zones"] == 4
    assert manifest["config_sha256"]
    assert len(manifest["zones"]["sha256"]) == 64
    tracking = manifest["tracking"]
    assert tracking["tracker_type"] == "bytetrack"
    assert tracking["path"] == "config/bytetrack.yaml"
    assert len(tracking["sha256"]) == 64
    assert tracking["parameters"]["track_buffer"] == 26
    assert tracking["track_buffer_frames"] == 26
    assert tracking["track_buffer_s"] == pytest.approx(26 / FPS)
    assert tracking["metrics_status"] == "PENDING"


def test_all_declared_artifacts_exist(run_artifacts) -> None:
    manifest, run_dir = run_artifacts
    for key, name in manifest["artifacts"].items():
        if name is None:
            continue
        assert (run_dir / name).is_file(), f"artefact manquant : {key} -> {name}"
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "run.log").is_file()


def test_tables_are_consistent(run_artifacts) -> None:
    import pandas as pd

    _, run_dir = run_artifacts
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    segments = pd.read_parquet(run_dir / "segments.parquet")
    metrics = pd.read_parquet(run_dir / "zone_metrics.parquet")
    engagement = pd.read_parquet(run_dir / "engagement.parquet")
    events = pd.read_parquet(run_dir / "events.parquet")
    flow = pd.read_parquet(run_dir / "flow_matrix.parquet")
    zone_engagement = pd.read_csv(run_dir / "zone_engagement.csv")

    assert len(tracks) == 2 * FRAMES
    assert set(tracks["track_id"].unique()) == {1, 2}
    assert not tracks[["functional_zone_id", "commercial_zone_id"]].isna().all().all()

    assert set(segments["layer"].unique()) == {"functional", "commercial"}
    assert (segments["dwell_s"] >= 0).all()
    assert set(metrics["layer"].unique()) == {"functional", "commercial"}
    assert (metrics["total_dwell_s"] >= 0).all()

    # MS4 : un evenement enter par segment, aucune sortie inventee en fin de clip.
    assert set(events["event"]) <= {"enter", "gap", "exit", "end_of_clip"}
    for layer in ("functional", "commercial"):
        n_segments = int((segments["layer"] == layer).sum())
        assert int(((events["layer"] == layer) & (events["event"] == "enter")).sum()) == n_segments
        # une transition par segment, y compris l'entree depuis l'exterieur
        assert int(flow.loc[flow["layer"] == layer, "count"].sum()) == n_segments
    assert (flow["share_from_origin"].between(0, 1)).all()

    # MS4 : la somme des dwell d'un track ne depasse jamais sa duree (+1 frame).
    for (track_id, _layer), group in segments.groupby(["track_id", "layer"]):
        track_frames = tracks.loc[tracks["track_id"] == track_id, "frame_idx"]
        track_duration = (int(track_frames.max()) - int(track_frames.min()) + 1) / FPS
        assert group["dwell_s"].sum() <= track_duration + 1 / FPS + 1e-9

    assert {"weighted_score", "belief_e", "plausibility_e", "decision"} <= set(engagement.columns)
    assert set(engagement["decision"]) <= {"engaged", "not_engaged", "undecided"}
    assert set(zone_engagement["layer"].unique()) == {"functional", "commercial"}
    assert "engagement_rate" in zone_engagement.columns
    assert zone_engagement["engagement_rate"].between(0, 1).all()
    for column in ("belief_e", "plausibility_e", "uncertainty"):
        assert ((engagement[column] >= 0) & (engagement[column] <= 1)).all()
    assert (engagement["plausibility_e"] >= engagement["belief_e"]).all()


def test_heatmap_counts_all_detections(run_artifacts) -> None:
    from shopsight.heatmap import load_heatmap

    _, run_dir = run_artifacts
    raw, n_points = load_heatmap(run_dir / "heatmap.npz")
    assert n_points == 2 * FRAMES
    assert raw.sum() == pytest.approx(2 * FRAMES)


def test_detector_was_called_once_per_frame(run_artifacts) -> None:
    assert len(FakeDetector.instances) == 1
    assert FakeDetector.instances[0].calls == FRAMES


def test_zones_video_mismatch_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    payload = json.loads(zones.read_text(encoding="utf-8"))
    payload["video_width"] = 320
    zones.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="zones ne correspondent pas"):
        pipeline.run(
            video_path=video,
            zones_path=zones,
            out_root=tmp_path / "runs",
            config=PipelineConfig(save_overlay=False),
            run_id="mismatch",
        )


def test_max_frames_limits_processing(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "PersonDetector", FakeDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(max_frames=5, save_overlay=False, log_level="WARNING"),
        run_id="short",
    )
    assert manifest["processing"]["n_frames_processed"] == 5
    assert manifest["processing"]["duration_processed_s"] == pytest.approx(0.5)
