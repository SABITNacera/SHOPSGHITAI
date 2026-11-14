"""Tests de l'evaluation Re-ID same-camera (MS5)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scripts.evaluate_reid import main


def _write_run(root: Path, descriptors: dict[int, list[float]]) -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    frame = pd.DataFrame(
        [
            {
                "track_id": track_id,
                "camera_id": "V01",
                "backend": "hsv_histogram",
                "descriptor_dims": len(vector),
                "n_crops": 5,
                "descriptor": vector,
            }
            for track_id, vector in sorted(descriptors.items())
        ]
    )
    frame.to_parquet(run / "reid.parquet", index=False)
    return run


def _separable_descriptors() -> dict[int, list[float]]:
    descriptors: dict[int, list[float]] = {}
    for track_id in range(1, 9):
        descriptors[track_id] = [1.0, 0.0]
    for track_id in range(9, 17):
        descriptors[track_id] = [0.0, 1.0]
    return descriptors


def _all_pairs() -> list[tuple[int, int, int]]:
    rows: list[tuple[int, int, int]] = []
    for left in range(1, 17):
        for right in range(left + 1, 17):
            same_group = (left <= 8) == (right <= 8)
            rows.append((left, right, 1 if same_group else 0))
    return rows


def _write_pairs(path: Path, rows: list[tuple[int, int, int]]) -> Path:
    pd.DataFrame(rows, columns=["track_a", "track_b", "label"]).to_csv(path, index=False)
    return path


def test_missing_pairs_is_pending_without_metrics(tmp_path: Path) -> None:
    run = _write_run(tmp_path, _separable_descriptors())

    code = main(["--run", str(run), "--out", str(tmp_path / "report.json")])

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == 2
    assert report["status"] == "PENDING"
    assert report["metrics"] is None
    assert report["cross_camera"]["status"] == "PENDING"
    assert report["annotation_spec"]["minimum_pairs"] == 100


def test_too_few_pairs_is_pending(tmp_path: Path) -> None:
    run = _write_run(tmp_path, _separable_descriptors())
    pairs = _write_pairs(tmp_path / "pairs.csv", _all_pairs()[:10])

    code = main(
        [
            "--run",
            str(run),
            "--pairs",
            str(pairs),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == 2
    assert report["status"] == "PENDING"
    assert report["metrics"] is None
    assert "jeu insuffisant" in report["reason"]


def test_separable_pairs_pass_the_gate(tmp_path: Path) -> None:
    run = _write_run(tmp_path, _separable_descriptors())
    pairs = _write_pairs(tmp_path / "pairs.csv", _all_pairs())

    code = main(
        [
            "--run",
            str(run),
            "--pairs",
            str(pairs),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == 0
    assert report["status"] == "PASS"
    metrics = report["metrics"]
    assert metrics["rank1"] == 1.0
    assert metrics["map"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert report["gate"]["passed"] is True


def test_indistinguishable_descriptors_fail_the_gate(tmp_path: Path) -> None:
    descriptors = {track_id: [1.0, 0.0] for track_id in range(1, 17)}
    run = _write_run(tmp_path, descriptors)
    pairs = _write_pairs(tmp_path / "pairs.csv", _all_pairs())

    code = main(
        [
            "--run",
            str(run),
            "--pairs",
            str(pairs),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert code == 3
    assert report["status"] == "FAIL"
    assert report["metrics"]["precision"] < 0.90
    assert report["gate"]["passed"] is False


def test_missing_run_artifact_is_an_error(tmp_path: Path) -> None:
    code = main(
        [
            "--run",
            str(tmp_path / "absent"),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    assert code == 4


def test_unknown_track_is_an_error(tmp_path: Path) -> None:
    run = _write_run(tmp_path, _separable_descriptors())
    pairs = _write_pairs(tmp_path / "pairs.csv", [(1, 999, 1)])

    code = main(
        [
            "--run",
            str(run),
            "--pairs",
            str(pairs),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    assert code == 4


def test_missing_pair_columns_is_an_error(tmp_path: Path) -> None:
    run = _write_run(tmp_path, _separable_descriptors())
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("track_a,track_b\n1,2\n", encoding="utf-8")

    code = main(
        [
            "--run",
            str(run),
            "--pairs",
            str(pairs),
            "--out",
            str(tmp_path / "report.json"),
        ]
    )

    assert code == 4
