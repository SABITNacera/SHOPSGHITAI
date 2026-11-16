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
from shopsight.config import DetectorConfig, PipelineConfig, ReidConfig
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
        config=PipelineConfig(
            max_gap_frames=2,
            log_level="WARNING",
            reid=ReidConfig(min_width_px=8),
        ),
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

    reid = manifest["reid"]
    assert reid["backend"] == "hsv_histogram"
    assert reid["enabled"] is True
    assert reid["descriptor_dims"] == 1152
    assert reid["n_tracklets"] == 2
    assert reid["n_tracks_with_descriptor"] == 2
    assert reid["n_links"] == 0
    assert reid["n_visits"] == 2
    assert reid["link_rate"] == 0.0
    assert reid["metrics_status"] == "PENDING"
    assert reid["cross_camera_status"] == "PENDING"
    assert reid["evaluation_scope"] == "same_clip"

    m3 = manifest["m3"]
    assert m3["u_max"] == pytest.approx(0.50)
    assert m3["evaluation_scope"] == "same_clip"
    assert m3["calibration_status"] == "PENDING"
    assert m3["n_observations"] == manifest["summary"]["m3_observations"]
    assert m3["n_observations"] > 0
    assert m3["n_high_uncertainty"] == 0
    assert 0.0 <= m3["agreement_rate"] <= 1.0
    assert 0.0 <= m3["indeterminacy_rate"] <= 1.0


def test_coverage_and_hysteresis_are_audited(run_artifacts) -> None:
    manifest, _ = run_artifacts
    coverage = manifest["coverage"]
    assert coverage["enabled"] is False
    assert coverage["path"] is None
    assert coverage["sha256"] is None
    assert coverage["n_points_retained"] == coverage["n_points_attempted"]
    assert coverage["n_points_rejected"] == 0
    assert coverage["covered_fraction"] == pytest.approx(1.0)

    hysteresis = manifest["zone_hysteresis"]
    assert hysteresis["enter_frames"] == 3
    assert hysteresis["exit_frames"] == 3
    assert hysteresis["min_revisit_absence_s"] == pytest.approx(3.0)
    assert hysteresis["counted_on"] == "processed_observations"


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
    observations = pd.read_parquet(run_dir / "observations.parquet")
    visits = pd.read_parquet(run_dir / "visits.parquet")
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

    # MS6 : observations.parquet est le contrat M3 canonique, aligne sur engagement.
    from shopsight.fusion import agreement, short_decision, weighted_decision

    assert len(observations) == len(engagement)
    assert set(observations["decision"]) <= {"E", "not_E", "undecided"}
    assert set(observations["weighted_decision"]) <= {"E", "not_E", "undecided"}
    assert set(observations["agreement"]) <= {"agree", "partial", "disagree"}
    assert not observations["observation_id"].duplicated().any()
    assert observations["visit_id"].notna().all()
    assert set(observations["visit_id"]) <= set(visits["visit_id"])
    assert (
        observations["m_e"] + observations["m_n"] + observations["m_u"]
    ).sub(1.0).abs().max() < 1e-9
    assert (observations["dst_plausibility"] >= observations["dst_belief"]).all()
    assert (observations["dst_conflict"].between(0, 1)).all()
    # Aucune decision E au-dela de u_max.
    assert not (
        (observations["decision"] == "E") & (observations["dst_uncertainty"] > 0.50)
    ).any()

    # Les deux artefacts portent exactement les memes decisions, aux codes pres.
    merged = observations.merge(
        engagement,
        left_on=["layer", "zone_id", "track_uid"],
        right_on=["layer", "zone_id", "track_id"],
        suffixes=("_obs", "_eng"),
    )
    assert len(merged) == len(observations)
    assert (merged["decision_obs"] == merged["decision_eng"].map(short_decision)).all()
    expected_weighted = merged["weighted_score_obs"].map(weighted_decision)
    assert (
        merged["weighted_decision"].astype(str).tolist()
        == expected_weighted.map(short_decision).astype(str).tolist()
    )
    assert (
        merged["agreement"].astype(str).tolist()
        == [
            agreement(weighted, dst)
            for weighted, dst in zip(
                expected_weighted, merged["decision_eng"], strict=True
            )
        ]
    )


def test_stage_timings_are_disjoint_and_reported(run_artifacts) -> None:
    manifest, _ = run_artifacts
    stage = manifest["processing"]["stage_seconds"]

    assert set(stage) == {
        "inputs_and_model",
        "detection_tracking",
        "spatial",
        "reid_linkage",
        "fusion",
        "artifacts",
    }
    assert all(value >= 0.0 for value in stage.values())
    # Chaque etape a son propre chrono : leur somme ne peut pas depasser le
    # temps mural du run. Un chrono partage ferait compter la Re-ID deux fois.
    assert sum(stage.values()) <= manifest["processing"]["wall_time_s"] + 1e-6


def test_reid_and_visit_tables_are_consistent(run_artifacts) -> None:
    import pandas as pd

    _, run_dir = run_artifacts
    reid = pd.read_parquet(run_dir / "reid.parquet")
    links = pd.read_parquet(run_dir / "links.parquet")
    visits = pd.read_parquet(run_dir / "visits.parquet")

    assert set(reid["track_id"]) == {1, 2}
    assert (reid["n_crops"] == FRAMES).all()
    assert set(reid["descriptor_dims"]) == {1152}
    assert (reid["descriptor"].map(len) == 1152).all()

    # Les deux tracks se chevauchent : aucune liaison n'est possible.
    assert links.empty
    assert set(links.columns) == {
        "link_id", "camera_id", "from_track", "to_track", "score", "similarity",
        "gap_frames", "gap_s", "distance_px", "distance_norm", "time_score",
        "space_score", "from_zone_id", "from_zone_name", "to_zone_id",
        "to_zone_name", "method",
    }
    assert len(visits) == 2
    assert set(visits["link_method"]) == {"raw"}
    assert visits["link_confidence"].isna().all()
    assert sorted(visits["track_uids"].map(tuple)) == [(1,), (2,)]
    assert visits["n_tracklets"].eq(1).all()
    assert visits["n_observations"].sum() == 2 * FRAMES


class FragmentingDetector:
    """Un seul track, perdu 6 frames puis retrouve sous un autre identifiant."""

    def __init__(self, config: DetectorConfig, logger=None) -> None:
        self.config = config
        self.model_path = "fake"

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        if 6 <= frame_idx < 12:
            return []
        track_id = 1 if frame_idx < 6 else 2
        return [Detection(frame_idx, ts, track_id, (10.0, 20.0, 100.0, 90.0), 0.95)]


def test_pipeline_links_fragmented_tracklets(tmp_path, monkeypatch) -> None:
    import pandas as pd

    monkeypatch.setattr(pipeline, "PersonDetector", FragmentingDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(
            save_overlay=False,
            log_level="WARNING",
            reid=ReidConfig(min_width_px=8, min_gap_s=0.5),
        ),
        run_id="fragmented",
    )
    run_dir = tmp_path / "runs" / "fragmented"
    links = pd.read_parquet(run_dir / "links.parquet")
    visits = pd.read_parquet(run_dir / "visits.parquet")

    assert manifest["summary"]["n_tracklets"] == 2
    assert manifest["summary"]["n_links"] == 1
    assert manifest["summary"]["n_visits"] == 1
    assert manifest["reid"]["link_rate"] == pytest.approx(0.5)

    assert len(links) == 1
    link = links.iloc[0]
    assert (int(link["from_track"]), int(link["to_track"])) == (1, 2)
    assert float(link["similarity"]) == pytest.approx(1.0)
    assert int(link["gap_frames"]) == 6
    assert float(link["gap_s"]) == pytest.approx(0.6)
    assert 0.0 < float(link["score"]) <= 1.0
    assert link["method"] == "reid_gates"

    assert len(visits) == 1
    visit = visits.iloc[0]
    assert tuple(visit["track_uids"]) == (1, 2)
    assert int(visit["n_tracklets"]) == 2
    assert visit["link_method"] == "reid_gates"
    assert float(visit["link_confidence"]) == pytest.approx(float(link["score"]))
    assert int(visit["start_frame"]) == 0
    assert int(visit["end_frame"]) == FRAMES - 1
    # Un seul track logique : aucun chevauchement temporel entre les tracklets.
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    first_end = int(tracks.loc[tracks["track_id"] == 1, "frame_idx"].max())
    second_start = int(tracks.loc[tracks["track_id"] == 2, "frame_idx"].min())
    assert first_end < second_start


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


class MovingDetector:
    """Un seul track qui avance de 2 px par frame (pas mesurable)."""

    def __init__(self, config: DetectorConfig, logger=None) -> None:
        self.config = config
        self.model_path = "fake"

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        shift = frame_idx * 4
        return [Detection(frame_idx, ts, 1, (10.0, 20.0, 30.0 + shift, 90.0), 0.9)]


def _write_coverage(path: Path) -> Path:
    path.write_text(json.dumps([[0, 0], [39, 0], [39, 100], [0, 100]]), encoding="utf-8")
    return path


def _run_moving(tmp_path, monkeypatch, **config_kwargs) -> tuple[dict, Path]:
    monkeypatch.setattr(pipeline, "PersonDetector", MovingDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    config_kwargs.setdefault("save_overlay", False)
    config_kwargs.setdefault("log_level", "WARNING")
    config_kwargs.setdefault("reid", ReidConfig(min_width_px=8))
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(**config_kwargs),
        run_id="moving",
    )
    return manifest, tmp_path / "runs" / "moving"


def test_track_metrics_stay_uncalibrated_by_default(run_artifacts) -> None:
    import pandas as pd

    manifest, run_dir = run_artifacts
    metrics = pd.read_parquet(run_dir / "track_metrics.parquet")

    assert "distance_m" not in metrics.columns
    assert not metrics["calibrated"].any()
    assert metrics["pixels_per_meter"].isna().all()
    assert manifest["calibration"]["calibrated"] is False
    assert manifest["calibration"]["metric_distance_available"] is False
    assert manifest["calibration"]["distance_unit"] == "pixels"


def test_pipeline_applies_coverage_to_heatmap(tmp_path, monkeypatch) -> None:
    from shopsight.heatmap import load_heatmap_audit

    coverage = _write_coverage(tmp_path / "coverage.json")
    monkeypatch.setattr(pipeline, "PersonDetector", MovingDetector)
    video = _write_video(tmp_path / "clip.mp4")
    zones = _write_zones(tmp_path / "zones.json")
    manifest = pipeline.run(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(save_overlay=False, log_level="WARNING"),
        coverage_path=coverage,
        run_id="covered",
    )
    run_dir = tmp_path / "runs" / "covered"
    audit = load_heatmap_audit(run_dir / "heatmap.npz")

    # Un seul point par frame, x = 20 + 2 * frame : 10 frames sous x<=38.
    assert manifest["coverage"]["enabled"] is True
    assert manifest["coverage"]["n_points_attempted"] == FRAMES
    assert manifest["coverage"]["n_points_retained"] == 10
    assert manifest["coverage"]["n_points_rejected"] == FRAMES - 10
    assert len(manifest["coverage"]["sha256"]) == 64
    assert manifest["coverage"]["mask_artifact"] == "heatmap.npz:coverage"

    assert audit["n_points"] == 10
    assert audit["n_points_rejected"] == FRAMES - 10
    assert audit["coverage_enabled"] is True


def test_pipeline_reports_metres_only_with_ppm(tmp_path, monkeypatch) -> None:
    import pandas as pd

    manifest, run_dir = _run_moving(tmp_path, monkeypatch, pixels_per_meter=10.0)
    metrics = pd.read_parquet(run_dir / "track_metrics.parquet")

    assert "distance_m" in metrics.columns
    assert metrics["calibrated"].all()
    assert metrics["pixels_per_meter"].eq(10.0).all()
    assert metrics["distance_px"].iloc[0] == pytest.approx(46.0)
    assert metrics["distance_m"].iloc[0] == pytest.approx(4.6)

    calibration = manifest["calibration"]
    assert calibration["calibrated"] is True
    assert calibration["metric_distance_available"] is True
    assert calibration["distance_unit"] == "meters"
    assert calibration["pixels_per_meter"] == pytest.approx(10.0)
    assert "perspective" in calibration["warning"]
