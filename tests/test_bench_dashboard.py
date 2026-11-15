"""Tests du banc d'essai MS7 (tuilage 1 h, verdict, rapport)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from scripts.bench_dashboard import (
    build_report,
    build_synthetic_run,
    required_factor,
    scale_table,
    summarize_timings,
    tile_table,
)

from shopsight.artifacts import read_json, write_json


def _tracks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3],
            "ts": [0.0, 0.1, 0.2, 0.3],
            "track_id": [1, 1, 2, 2],
            "x": [10.0, 11.0, 20.0, 21.0],
            "y": [10.0, 11.0, 20.0, 21.0],
        }
    )


def _observations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_id": ["o1", "o2"],
            "layer": ["functional", "functional"],
            "zone_id": [0, 1],
            "zone_name": ["entree", "caisse"],
            "track_uid": [1, 2],
            "visit_id": ["V1", "V2"],
            "weighted_decision": ["not_E", "E"],
            "decision": ["not_E", "E"],
            "dst_uncertainty": [0.1, 0.2],
        }
    )


def _source_run(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    root.mkdir()
    write_json(
        {
            "run_id": "src",
            "video": {"path": "V01.mp4", "duration_s": 100.0, "frame_count": 10, "fps": 10.0},
            "processing": {
                "n_frames_processed": 10,
                "duration_processed_s": 100.0,
                "wall_time_s": 5.0,
                "stage_seconds": {"detection_tracking": 4.0},
            },
            "summary": {"n_tracks": 2, "n_observations": 2, "n_segments": {"functional": 2}},
            "limitations": ["source courte"],
            "evaluation_scope": "same_clip",
        },
        root / "manifest.json",
    )
    _tracks().to_parquet(root / "tracks.parquet", index=False)
    _observations().to_parquet(root / "observations.parquet", index=False)
    pd.DataFrame(
        {
            "layer": ["functional"],
            "zone_id": [0],
            "zone_name": ["entree"],
            "category": ["entrance"],
            "n_tracks": [2],
            "n_visits": [2],
            "total_dwell_s": [5.0],
            "mean_dwell_s": [2.5],
            "revisits": [0],
        }
    ).to_parquet(root / "zone_metrics.parquet", index=False)
    return root


def test_required_factor_rounds_up_and_never_zero() -> None:
    assert required_factor(100.0, 3600.0) == 36
    assert required_factor(100.0, 150.0) == 2
    assert required_factor(4000.0, 3600.0) == 1
    with pytest.raises(ValueError):
        required_factor(0.0)
    with pytest.raises(ValueError):
        required_factor(10.0, 0.0)


def test_tile_table_makes_ids_frames_and_times_unique() -> None:
    tiled = tile_table(
        _tracks(),
        2,
        id_columns=("track_id",),
        frame_columns=("frame_idx",),
        time_columns=("ts",),
        frame_span=4,
        time_span_s=0.4,
    )
    assert len(tiled) == 8
    assert sorted(tiled["track_id"].unique()) == [1, 2, 4, 5]
    assert tiled["frame_idx"].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert tiled["ts"].tolist() == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])


def test_tile_table_suffixes_identifiers_and_keeps_single_copy() -> None:
    tiled = tile_table(_observations(), 2, suffix_columns=("observation_id", "visit_id"))
    assert tiled["observation_id"].tolist() == ["o1:t0", "o2:t0", "o1:t1", "o2:t1"]
    assert tiled["visit_id"].tolist() == ["V1:t0", "V2:t0", "V1:t1", "V2:t1"]

    same = tile_table(_observations(), 1)
    assert same.equals(_observations())
    assert same is not _observations()


def test_scale_table_multiplies_only_requested_columns() -> None:
    scaled = scale_table(pd.DataFrame({"n_tracks": [2], "mean_dwell_s": [2.5]}), 3, ("n_tracks",))
    assert scaled["n_tracks"].tolist() == [6]
    assert scaled["mean_dwell_s"].tolist() == [2.5]


def test_build_synthetic_run_scales_tables_and_manifest(tmp_path) -> None:
    source = _source_run(tmp_path)

    info = build_synthetic_run(source, tmp_path / "synthetic", factor=2, target_s=150.0)

    assert info["factor"] == 2
    assert info["synthetic_duration_s"] == pytest.approx(200.0)
    assert info["rows"]["tracks"] == 8
    assert info["rows"]["observations"] == 4

    manifest = read_json(tmp_path / "synthetic" / "manifest.json")
    assert manifest["run_id"] == "synthetic_1h_src"
    assert manifest["video"]["duration_s"] == pytest.approx(200.0)
    assert manifest["video"]["frame_count"] == 20
    assert manifest["summary"]["n_tracks"] == 4
    assert manifest["summary"]["n_observations"] == 4
    assert manifest["summary"]["n_segments"] == {"functional": 4}
    assert manifest["processing"]["n_frames_processed"] == 20
    assert "synthetiques" in manifest["limitations"][-1]
    assert manifest["evaluation_scope"] == "same_clip"

    tracks = pd.read_parquet(tmp_path / "synthetic" / "tracks.parquet")
    assert sorted(tracks["track_id"].unique()) == [1, 2, 4, 5]
    observations = pd.read_parquet(tmp_path / "synthetic" / "observations.parquet")
    assert observations["observation_id"].tolist() == ["o1:t0", "o2:t0", "o1:t1", "o2:t1"]
    zone_metrics = pd.read_parquet(tmp_path / "synthetic" / "zone_metrics.parquet")
    assert zone_metrics["n_tracks"].tolist() == [4]
    assert zone_metrics["total_dwell_s"].tolist() == [10.0]


def test_build_synthetic_run_refuses_insufficient_factor(tmp_path) -> None:
    source = _source_run(tmp_path)
    with pytest.raises(ValueError, match="insuffisant"):
        build_synthetic_run(source, tmp_path / "synthetic", factor=1, target_s=150.0)


def test_summarize_timings_verdict() -> None:
    passing = summarize_timings([0.5, 0.7, 0.6])
    assert passing["status"] == "PASS"
    assert passing["warm_median_s"] == pytest.approx(0.6)
    assert passing["warm_max_s"] == pytest.approx(0.7)

    failing = summarize_timings([1.9, 2.1])
    assert failing["status"] == "FAIL"
    with pytest.raises(ValueError):
        summarize_timings([])


def test_build_report_marks_limits_pending(tmp_path) -> None:
    synthetic = {
        "source_run": "runs/source",
        "source_duration_s": 98.0,
        "synthetic_duration_s": 3626.0,
        "factor": 37,
        "rows": {"tracks": 100},
    }
    app = {
        "views_declared": ["Synthese"],
        "views_expected": ["Synthese"],
        "views_match": True,
        "status": "PASS",
    }
    report = build_report(Path("runs/source"), synthetic, app)
    assert report["scope"] == "synthetic_1h_scale"
    assert report["status"] == "PASS"
    assert report["limits"]["real_1h_video"] == "PENDING"
    assert report["limits"]["browser_render"] == "PENDING"

    app["views_match"] = False
    assert build_report(Path("runs/source"), synthetic, app)["status"] == "FAIL"
