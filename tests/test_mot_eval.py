"""Tests de l'adaptateur TrackEval pour une verite terrain MOT17 publique."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from shopsight.mot_eval import (
    MOT17_SPEC,
    TRACKEVAL_VERSION,
    to_mot_challenge,
    trackeval_report,
)


def _write_gt(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_tracks(path: Path, frames: tuple[int, ...]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "frame_idx": frame_idx,
                "track_id": 5,
                "x1": 10.0,
                "y1": 20.0,
                "x2": 40.0,
                "y2": 60.0,
                "conf": 0.9,
            }
            for frame_idx in frames
        ]
    ).to_parquet(path, index=False)
    return path


def test_to_mot_challenge_uses_one_based_frames_and_pedestrian_class() -> None:
    rows = [
        {
            "frame_idx": 0,
            "track_id": 5,
            "x1": 10.0,
            "y1": 20.0,
            "x2": 40.0,
            "y2": 60.0,
            "conf": 0.9,
        }
    ]

    assert to_mot_challenge(rows) == ["1,5,10.000,20.000,30.000,40.000,0.900000,1,-1"]


def test_public_benchmark_report_on_perfect_tracks(tmp_path: Path) -> None:
    gt = _write_gt(
        tmp_path / "MOT17-04-FRCNN" / "gt" / "gt.txt",
        [
            "1,5,10,20,30,40,1,1,1",
            "2,5,10,20,30,40,1,1,1",
            "3,5,10,20,30,40,1,1,1",
        ],
    )
    tracks = _write_tracks(tmp_path / "tracks.parquet", (0, 1, 2))

    report = trackeval_report(
        gt,
        tracks,
        seq_name="MOT17-04-FRCNN",
        iou_threshold=0.5,
    )

    assert report["status"] == "MEASURED"
    assert report["backend"] == "trackeval"
    assert report["trackeval"]["version"] == TRACKEVAL_VERSION
    assert report["dataset"]["name"] == "MOT17"
    assert report["dataset"]["split"] == "train"
    assert report["dataset"]["sequence"] == "MOT17-04-FRCNN"
    assert report["evaluation_scope"] == "mot17_public_benchmark"
    assert report["parameters"]["seq_length"] == 3
    assert report["metrics"]["HOTA"] == pytest.approx(1.0)
    assert report["metrics"]["MOTA"] == pytest.approx(1.0)
    assert report["metrics"]["IDF1"] == pytest.approx(1.0)
    assert report["metrics"]["IDSW"] == 0
    assert report["annotation_spec"] == MOT17_SPEC
    assert len(report["ground_truth"]["sha256"]) == 64
    assert len(report["predictions"]["sha256"]) == 64


def test_trackeval_report_rejects_missing_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        trackeval_report(tmp_path / "absent.txt", tmp_path / "tracks.parquet")

    gt = _write_gt(tmp_path / "gt.txt", ["1,1,0,0,10,10,1,1,1"])
    with pytest.raises(FileNotFoundError):
        trackeval_report(gt, tmp_path / "absent.parquet")
