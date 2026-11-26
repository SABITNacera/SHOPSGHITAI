"""Règle supprimée : plus de classification, colonne ou artefact « employé ».

Ces tests verrouillent la suppression complète (D-40) : configuration, calcul,
artefacts, dashboard, legacy et runs existants. Aucune piste n'est exclue d'un
compteur ; toutes les observations sont comptées.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from shopsight.config import PipelineConfig
from shopsight.dashboard.data import load_run, tracking_boxes
from shopsight.perception import Detection
from shopsight.pipeline import run as run_pipeline
from shopsight.zones import Zone

ROOT = Path(__file__).resolve().parents[1]
RUN_IDS = (
    "20261105T090422Z_171ff1",
    "20261105T091145Z_974a7f",
    "20261120T073221Z_208a94",
    "20261120T082434Z_5f8da7",
)
WIDTH, HEIGHT, FPS, FRAMES = 160, 100, 10.0, 8


def test_shipped_zone_configs_have_no_employee_flag() -> None:
    for relative in (
        "config/zones.json",
        "config/zones_V02.json",
        "legacy/cctv_heatmap/zones.json",
    ):
        assert "employee_zone" not in (ROOT / relative).read_text(encoding="utf-8")


def test_zone_model_rejects_employee_flag() -> None:
    with pytest.raises(ValidationError):
        Zone(
            zone_id=0,
            name="caisse",
            layer="functional",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            employee_zone=True,
        )


def test_employee_modules_are_removed() -> None:
    assert not (ROOT / "src" / "shopsight" / "employee.py").exists()
    assert not (ROOT / "legacy" / "cctv_heatmap" / "core" / "employee.py").exists()


def test_dashboard_and_legacy_sources_have_no_employee_rule() -> None:
    for relative in (
        "src/shopsight/dashboard/app.py",
        "src/shopsight/dashboard/data.py",
        "legacy/cctv_heatmap/main.py",
        "legacy/cctv_heatmap/core/zone_manager.py",
        "legacy/cctv_heatmap/utils/dashboard.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8").lower()
        assert "employee" not in source
        assert "employé" not in source
        assert "employe" not in source


class _FixedDetector:
    """Deux pistes, dont une dans la zone fonctionnelle `caisse`."""

    def __init__(self, config, logger=None) -> None:
        self.config = config
        self.model_path = "fake"

    def load(self) -> None:
        return None

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        return [
            Detection(frame_idx, ts, 1, (0.0, 0.0, 30.0, 90.0), 0.9),
            Detection(frame_idx, ts, 2, (120.0, 0.0, 150.0, 90.0), 0.8),
        ]


@pytest.fixture
def full_count_run(tmp_path: Path, monkeypatch):
    from shopsight import pipeline

    monkeypatch.setattr(pipeline, "PersonDetector", _FixedDetector)
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    assert writer.isOpened()
    try:
        for index in range(FRAMES):
            writer.write(np.full((HEIGHT, WIDTH, 3), 40 + index, dtype=np.uint8))
    finally:
        writer.release()

    zones = tmp_path / "zones.json"
    zones.write_text(
        json.dumps(
            {
                "version": 2,
                "video_width": WIDTH,
                "video_height": HEIGHT,
                "source": "test comptage complet",
                "zones": [
                    {
                        "zone_id": 0,
                        "name": "caisse",
                        "layer": "functional",
                        "category": "checkout",
                        "polygon": [[0, 0], [80, 0], [80, 100], [0, 100]],
                    },
                    {
                        "zone_id": 1,
                        "name": "centre",
                        "layer": "functional",
                        "category": "aisle",
                        "polygon": [[80, 0], [160, 0], [160, 100], [80, 100]],
                    },
                    {
                        "zone_id": 0,
                        "name": "vitrine",
                        "layer": "commercial",
                        "category": "product_area",
                        "polygon": [[0, 0], [160, 0], [160, 100], [0, 100]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = run_pipeline(
        video_path=video,
        zones_path=zones,
        out_root=tmp_path / "runs",
        config=PipelineConfig(max_gap_frames=2, log_level="WARNING"),
        run_id="full_count_run",
    )
    return manifest, tmp_path / "runs" / "full_count_run"


def test_pipeline_writes_no_employee_artifact_and_counts_every_track(full_count_run) -> None:
    manifest, run_dir = full_count_run

    assert "employee_zone" not in manifest
    assert "n_employees" not in manifest["summary"]
    assert "n_customer_tracks" not in manifest["summary"]
    assert not [key for key in manifest["artifacts"] if "employee" in key or "customer" in key]
    assert not [limitation for limitation in manifest["limitations"] if "zone" in limitation and "caisse" in limitation]
    assert not (run_dir / "employee_tracks.parquet").exists()
    assert not (run_dir / "zone_metrics_customer.parquet").exists()

    observations = pd.read_parquet(run_dir / "observations.parquet")
    assert "is_employee" not in observations.columns
    assert "is_employee" not in pd.read_parquet(run_dir / "tracks.parquet").columns
    assert "is_employee" not in pd.read_parquet(run_dir / "engagement.parquet").columns

    zone_metrics = pd.read_parquet(run_dir / "zone_metrics.parquet")
    caisse = zone_metrics[
        (zone_metrics["layer"] == "functional") & (zone_metrics["zone_name"] == "caisse")
    ].iloc[0]
    assert int(caisse["n_tracks"]) == 1
    assert manifest["summary"]["m3_observations"] == len(observations)


def test_dashboard_reads_all_tracks_without_employee_filter(full_count_run) -> None:
    _, run_dir = full_count_run
    data = load_run(run_dir)

    metrics = data.table("zone_metrics")
    caisse = metrics[
        (metrics["layer"] == "functional") & (metrics["zone_name"] == "caisse")
    ].iloc[0]
    assert int(caisse["n_tracks"]) == 1
    assert set(data.table("observations")["track_uid"]) == {1, 2}

    boxes = tracking_boxes(data.table("tracks"), 0)
    assert boxes
    assert all("is_employee" not in box for box in boxes)


def test_existing_runs_have_no_employee_columns_or_artifacts() -> None:
    for run_id in RUN_IDS:
        run_dir = ROOT / "runs" / run_id
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

        assert "employee_zone" not in manifest
        assert "n_employees" not in manifest["summary"]
        assert "n_customer_tracks" not in manifest["summary"]
        assert not [
            key for key in manifest["artifacts"] if "employee" in key or "customer" in key
        ]
        assert not [
            limitation
            for limitation in manifest["limitations"]
            if "employee_zone" in limitation or "ersonnel" in limitation
        ]
        assert not (run_dir / "employee_tracks.parquet").exists()
        assert not (run_dir / "zone_metrics_customer.parquet").exists()
        for name in ("tracks", "observations", "engagement"):
            path = run_dir / f"{name}.parquet"
            if path.is_file():
                assert "is_employee" not in pd.read_parquet(path).columns
