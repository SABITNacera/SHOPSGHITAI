"""Tests de l'evaluation tracking MS3 : PENDING sans GT, mesure avec GT, repro."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from scripts.evaluate_tracking import compare_reproducibility, main


def _write_gt(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_tracks(run_dir: Path, rows: list[dict[str, float]]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(run_dir / "tracks.parquet", index=False)
    return run_dir


def _track_row(frame_idx: int, track_id: int, conf: float = 0.9) -> dict[str, float]:
    return {
        "frame_idx": frame_idx,
        "track_id": track_id,
        "x1": 10.0,
        "y1": 20.0,
        "x2": 40.0,
        "y2": 60.0,
        "conf": conf,
    }


def _write_manifest(
    run_dir: Path,
    *,
    n_tracks: int = 2,
    n_engaged_visits: int = 1,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "processing": {"n_frames_processed": 10},
        "summary": {
            "n_tracks": n_tracks,
            "n_observations": 20,
            "n_segments": {"functional": 2, "commercial": 2},
            "n_engaged_visits": n_engaged_visits,
            "n_decided_visits": 2,
            "engagement_rate": 0.5,
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def test_missing_ground_truth_writes_pending_without_metrics(tmp_path: Path) -> None:
    run_dir = _write_tracks(tmp_path / "run", [_track_row(0, 1)])
    report_path = tmp_path / "tracking_metrics.json"

    code = main(
        [
            "--gt",
            str(tmp_path / "absent" / "gt.txt"),
            "--pred",
            str(run_dir),
            "--out",
            str(report_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 2
    assert report["status"] == "PENDING"
    assert report["metrics"] is None
    assert report["gate_reached"] is False
    assert report["annotation_spec"]["format"] == "MOTChallenge gt.txt"
    assert "aucune verite terrain" in report["reason"]


def test_measured_report_on_tiny_ground_truth(tmp_path: Path) -> None:
    gt = _write_gt(
        tmp_path / "annotations" / "gt.txt",
        [
            "1,5,10,20,30,40,1,0,1",
            "2,5,10,20,30,40,1,0,1",
        ],
    )
    run_dir = _write_tracks(tmp_path / "run", [_track_row(0, 1), _track_row(1, 1)])
    report_path = tmp_path / "tracking_metrics.json"

    code = main(
        [
            "--gt",
            str(gt),
            "--pred",
            str(run_dir),
            "--out",
            str(report_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 0
    assert report["status"] == "MEASURED"
    assert report["evaluation_scope"] == "same_clip"
    assert report["metrics"]["IDF1"] == pytest.approx(1.0)
    assert report["metrics"]["MOTA"] == pytest.approx(1.0)
    assert report["metrics"]["MOTP"] == pytest.approx(1.0)
    assert report["gate"]["reached"] is True
    assert report["ground_truth"]["n_boxes"] == 2
    assert len(report["ground_truth"]["sha256"]) == 64
    assert len(report["predictions"]["sha256"]) == 64


def test_empty_ground_truth_is_an_explicit_error(tmp_path: Path) -> None:
    gt = _write_gt(tmp_path / "gt.txt", ["# aucune annotation"])
    run_dir = _write_tracks(tmp_path / "run", [_track_row(0, 1)])
    report_path = tmp_path / "tracking_metrics.json"

    code = main(["--gt", str(gt), "--pred", str(run_dir), "--out", str(report_path)])

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 4
    assert report["status"] == "ERROR"
    assert report["metrics"] is None


def test_predictions_missing_is_an_explicit_error(tmp_path: Path) -> None:
    gt = _write_gt(tmp_path / "gt.txt", ["1,1,0,0,10,10,1,0,1"])
    report_path = tmp_path / "tracking_metrics.json"

    code = main(
        [
            "--gt",
            str(gt),
            "--pred",
            str(tmp_path / "empty_run"),
            "--out",
            str(report_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 3
    assert report["status"] == "ERROR"
    assert report["metrics"] is None


def test_reproducibility_passes_on_identical_counters(tmp_path: Path) -> None:
    run_a = _write_manifest(tmp_path / "a")
    run_b = _write_manifest(tmp_path / "b")
    report_path = tmp_path / "repro.json"

    code = main(
        ["--repro", str(run_a), str(run_b), "--out", str(report_path)]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 0
    assert report["status"] == "PASS"
    assert all(row["ok"] for row in report["counters"])


def test_trackeval_backend_writes_public_benchmark_report(tmp_path: Path) -> None:
    gt = _write_gt(
        tmp_path / "MOT17-04-FRCNN" / "gt" / "gt.txt",
        [
            "1,5,10,20,30,40,1,1,1",
            "2,5,10,20,30,40,1,1,1",
        ],
    )
    run_dir = _write_tracks(tmp_path / "run", [_track_row(0, 5), _track_row(1, 5)])
    report_path = tmp_path / "tracking_trackeval.json"

    code = main(
        [
            "--backend",
            "trackeval",
            "--gt",
            str(gt),
            "--pred",
            str(run_dir),
            "--out",
            str(report_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 0
    assert report["backend"] == "trackeval"
    assert report["evaluation_scope"] == "mot17_public_benchmark"
    assert report["metrics"]["MOTA"] == pytest.approx(1.0)
    assert report["metrics"]["IDF1"] == pytest.approx(1.0)
    assert report["metrics"]["HOTA"] == pytest.approx(1.0)


def test_reproducibility_fails_above_one_percent(tmp_path: Path) -> None:
    run_a = _write_manifest(tmp_path / "a", n_tracks=2)
    run_b = _write_manifest(tmp_path / "b", n_tracks=3)
    report_path = tmp_path / "repro.json"

    code = main(["--repro", str(run_a), str(run_b), "--out", str(report_path)])

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 3
    assert report["status"] == "FAIL"
    tracks = next(row for row in report["counters"] if row["counter"] == "summary.n_tracks")
    assert tracks["ok"] is False
    assert tracks["delta"] == pytest.approx(0.5)


def test_reproducibility_handles_zero_counters(tmp_path: Path) -> None:
    run_a = _write_manifest(tmp_path / "a", n_tracks=0, n_engaged_visits=0)
    run_b = _write_manifest(tmp_path / "b", n_tracks=0, n_engaged_visits=0)

    result = compare_reproducibility(run_a, run_b, report_path=tmp_path / "repro.json")

    assert result["status"] == "PASS"


def test_reproducibility_requires_manifests(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="manifeste introuvable"):
        compare_reproducibility(tmp_path / "a", tmp_path / "b")
