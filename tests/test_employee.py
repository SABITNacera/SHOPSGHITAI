"""Tests du decoupage personnel / clients par zone designee."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from shopsight.config import PipelineConfig
from shopsight.dashboard.data import (
    customer_engagement_rate,
    customer_observations,
    customer_zone_metrics,
    employee_summary,
    load_run,
    tracks_in_zones,
)
from shopsight.employee import (
    customer_frame,
    employee_track_ids,
    employee_track_ids_from_frame,
    employee_zone_refs,
    employee_zones,
)
from shopsight.employee import employee_summary as build_employee_summary
from shopsight.perception import Detection
from shopsight.pipeline import run as run_pipeline
from shopsight.spatial import Observation
from shopsight.zones import ZoneSet, load_zone_set

WIDTH, HEIGHT, FPS, FRAMES = 160, 100, 10.0, 8


def _zone_set_with_employee(zone_set: ZoneSet) -> ZoneSet:
    zones = [
        zone.model_copy(update={"employee_zone": zone.name == "gauche"})
        for zone in zone_set.zones
    ]
    return zone_set.model_copy(update={"zones": zones})


def _observations() -> list[Observation]:
    return [
        Observation(
            frame_idx=frame,
            ts=frame / FPS,
            track_id=1,
            x=10.0,
            y=50.0,
            functional_zone_id=0,
            commercial_zone_id=0,
        )
        for frame in range(4)
    ] + [
        Observation(
            frame_idx=frame,
            ts=frame / FPS,
            track_id=2,
            x=80.0,
            y=50.0,
            functional_zone_id=1,
            commercial_zone_id=1,
        )
        for frame in range(4)
    ]


def test_zone_flag_defaults_to_false_and_is_loadable(zone_set: ZoneSet) -> None:
    assert all(not zone.employee_zone for zone in zone_set.zones)
    flagged = _zone_set_with_employee(zone_set)
    assert [zone.name for zone in employee_zones(flagged)] == ["gauche"]
    assert employee_zone_refs(flagged) == {("functional", 0): "gauche"}


def test_old_zone_files_without_flag_remain_valid(tmp_path: Path) -> None:
    payload = {
        "version": 2,
        "video_width": 100,
        "video_height": 100,
        "source": "ancien",
        "zones": [
            {
                "zone_id": 0,
                "name": "caisse",
                "layer": "functional",
                "category": "checkout",
                "polygon": [[0, 0], [40, 0], [40, 100], [0, 100]],
            },
            {
                "zone_id": 0,
                "name": "vitrine",
                "layer": "commercial",
                "category": "product_area",
                "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
            },
        ],
    }
    path = tmp_path / "zones.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_zone_set(path)

    assert loaded.zones[0].employee_zone is False
    assert employee_track_ids(_observations(), loaded) == set()


def test_employee_classification_uses_flagged_zone_only(zone_set: ZoneSet) -> None:
    assert employee_track_ids(_observations(), _zone_set_with_employee(zone_set)) == {1}
    assert employee_track_ids(_observations(), zone_set) == set()


def test_customer_frame_and_frame_based_classification(zone_set: ZoneSet) -> None:
    refs = employee_zone_refs(_zone_set_with_employee(zone_set))
    frame = pd.DataFrame(
        {
            "layer": ["functional", "functional", "commercial"],
            "zone_id": [0, 1, 0],
            "track_uid": [1, 2, 1],
        }
    )

    assert employee_track_ids_from_frame(frame, refs) == {1}
    assert customer_frame(frame, {1})["track_uid"].tolist() == [2]
    assert employee_track_ids_from_frame(frame, {}) == set()


def test_employee_summary_reports_one_row_per_zone_and_track(zone_set: ZoneSet) -> None:
    refs = employee_zone_refs(_zone_set_with_employee(zone_set))
    frame = pd.DataFrame(
        {
            "layer": ["functional", "functional"],
            "zone_id": [0, 0],
            "zone_name": ["gauche", "gauche"],
            "track_uid": [1, 1],
            "dwell_s": [0.1, 0.2],
            "weighted_score": [0.6, 0.8],
            "dst_belief": [0.5, 0.7],
            "dst_uncertainty": [0.1, 0.1],
            "decision": ["E", "undecided"],
        }
    )

    summary = build_employee_summary(frame, refs, {1})

    assert len(summary) == 1
    assert summary.iloc[0]["employee_zone_name"] == "gauche"
    assert summary.iloc[0]["track_uid"] == 1
    assert summary.iloc[0]["mean_weighted_score"] == pytest.approx(0.7)
    assert summary.iloc[0]["decision"] == "E"
    assert summary.iloc[0]["dwell_s"] == pytest.approx(0.3)


class _FixedDetector:
    """Deux pistes : une en zone employe, une en zone client."""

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
def employee_run(tmp_path: Path, monkeypatch) -> tuple[dict, Path]:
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
                "source": "test employe",
                "zones": [
                    {
                        "zone_id": 0,
                        "name": "caisse",
                        "layer": "functional",
                        "category": "checkout",
                        "polygon": [[0, 0], [80, 0], [80, 100], [0, 100]],
                        "employee_zone": True,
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
        run_id="employee_run",
    )
    return manifest, tmp_path / "runs" / "employee_run"


def test_pipeline_reports_employee_counter_without_changing_tracks_kpi(employee_run) -> None:
    manifest, run_dir = employee_run

    assert manifest["summary"]["n_tracks"] == 2
    assert manifest["summary"]["n_employees"] == 1
    assert manifest["summary"]["n_customer_tracks"] == 1
    assert manifest["employee_zone"]["enabled"] is True
    assert manifest["employee_zone"]["status"] == "heuristic"
    assert manifest["employee_zone"]["ground_truth"] is False
    assert manifest["employee_zone"]["zones"][0]["name"] == "caisse"
    assert manifest["employee_zone"]["n_tracks"] == 1

    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    by_track = tracks.groupby("track_id")["is_employee"].all().to_dict()
    assert by_track == {1: True, 2: False}
    observations = pd.read_parquet(run_dir / "observations.parquet")
    assert set(observations.loc[observations["is_employee"], "track_uid"]) == {1}


def test_pipeline_writes_customer_zone_metrics_and_employee_scores(employee_run) -> None:
    _, run_dir = employee_run

    employees = pd.read_parquet(run_dir / "employee_tracks.parquet")
    assert set(employees["track_uid"]) == {1}
    assert set(employees["employee_zone_name"]) == {"caisse"}
    assert (employees["mean_weighted_score"] >= 0).all()

    customer = pd.read_parquet(run_dir / "zone_metrics_customer.parquet")
    caisse = customer[
        (customer["layer"] == "functional") & (customer["zone_name"] == "caisse")
    ].iloc[0]
    centre = customer[
        (customer["layer"] == "functional") & (customer["zone_name"] == "centre")
    ].iloc[0]
    assert int(caisse["n_tracks"]) == 0
    assert int(centre["n_tracks"]) == 1


def test_dashboard_reads_employee_counter_and_customer_views(employee_run) -> None:
    _, run_dir = employee_run

    data = load_run(run_dir)
    summary = employee_summary(data)

    assert summary["n_tracks"] == 1
    assert summary["zones"][0]["zone_name"] == "caisse"
    assert summary["mean_score"] is not None
    assert set(customer_observations(data)["track_uid"]) == {2}
    assert tracks_in_zones(data.table("observations")) == 1
    assert customer_engagement_rate(data) is not None
    customer_metrics, source = customer_zone_metrics(data)
    assert source == "artifact"
    assert int(customer_metrics[customer_metrics["zone_name"] == "caisse"]["n_tracks"].iloc[0]) == 0
