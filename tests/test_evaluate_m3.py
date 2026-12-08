"""Tests de la CLI d'evaluation M3 (statuts, calibration conditionnelle)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scripts.evaluate_m3 import build_report, default_report_path, main

from shopsight.m3_metrics import REQUIRED_COLUMNS


def _observations() -> pd.DataFrame:
    rows = []
    for index, (belief, uncertainty, weighted, decision, weighted_decision, agreement) in enumerate(
        [
            (0.90, 0.10, 0.90, "E", "E", "agree"),
            (0.10, 0.10, 0.10, "not_E", "not_E", "agree"),
            (0.45, 0.20, 0.50, "undecided", "undecided", "agree"),
            (0.45, 0.20, 0.90, "undecided", "E", "partial"),
            (0.90, 0.10, 0.10, "E", "not_E", "disagree"),
        ],
        start=1,
    ):
        rows.append(
            {
                "observation_id": f"o{index}",
                "layer": "functional",
                "zone_id": 0,
                "zone_name": "zone",
                "track_uid": index,
                "visit_id": f"V{index}",
                "n_visits": 1,
                "revisits": 0,
                "dwell_s": 5.0,
                "mean_dist_norm": 0.2,
                "v_T": 0.5,
                "v_D": 0.8,
                "v_V": 0.0,
                "weighted_score": weighted,
                "weighted_decision": weighted_decision,
                "m_e": belief,
                "m_n": round(1.0 - belief - uncertainty, 10),
                "m_u": uncertainty,
                "dst_belief": belief,
                "dst_plausibility": round(belief + uncertainty, 10),
                "dst_uncertainty": uncertainty,
                "dst_conflict": 0.10,
                "decision": decision,
                "agreement": agreement,
            }
        )
    return pd.DataFrame(rows, columns=sorted(REQUIRED_COLUMNS))


def _write_run(tmp_path: Path, *, with_manifest: bool = True) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _observations().to_parquet(run_dir / "observations.parquet", index=False)
    if with_manifest:
        (run_dir / "manifest.json").write_text(
            json.dumps({"m3": {"u_max": 0.50}}), encoding="utf-8"
        )
    return run_dir


def test_build_report_passes_and_calibration_is_pending(tmp_path) -> None:
    report = build_report(_write_run(tmp_path))
    assert report["status"] == "PASS"
    assert report["calibration"]["status"] == "PENDING"
    assert report["calibration"]["metrics"] is None
    assert report["agreement"]["n_observations"] == 5


def test_u_max_is_read_from_manifest(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _observations().to_parquet(run_dir / "observations.parquet", index=False)
    (run_dir / "manifest.json").write_text(
        json.dumps({"m3": {"u_max": 0.15}}), encoding="utf-8"
    )
    report = build_report(run_dir)
    assert report["u_max"] == 0.15
    # Les lignes 3 et 4 ont U = 0,20 > 0,15, mais seule une decision E compte.
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["no_engaged_above_u_max"]["ok"] is True


def test_cli_returns_zero_and_writes_report(tmp_path, capsys) -> None:
    run_dir = _write_run(tmp_path)
    code = main(["--run", str(run_dir)])
    assert code == 0
    report_path = default_report_path(run_dir)
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["calibration"]["status"] == "PENDING"
    assert "calibration : PENDING" in capsys.readouterr().out


def test_cli_measures_calibration_with_labels(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "observation_id,label\no1,1\no2,0\no3,1\no4,0\no5,1\n",
        encoding="utf-8",
    )
    code = main(["--run", str(run_dir), "--labels", str(labels), "--min-labels", "5"])
    assert code == 0
    payload = json.loads(default_report_path(run_dir).read_text(encoding="utf-8"))
    assert payload["calibration"]["status"] == "MEASURED"
    assert payload["calibration"]["metrics"]["auc_dst"] is not None


def test_cli_measures_inter_annotator_agreement(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels_a = tmp_path / "annotateur_a.csv"
    labels_a.write_text(
        "observation_id,label\no1,1\no2,0\no3,1\no4,0\no5,1\n",
        encoding="utf-8",
    )
    labels_b = tmp_path / "annotateur_b.csv"
    labels_b.write_text(
        "observation_id,label\no1,1\no2,0\no3,0\no4,0\no5,1\n",
        encoding="utf-8",
    )
    code = main(
        [
            "--run",
            str(run_dir),
            "--labels",
            str(labels_a),
            "--labels-b",
            str(labels_b),
            "--min-labels",
            "5",
            "--bootstrap",
            "100",
        ]
    )
    assert code == 0
    payload = json.loads(default_report_path(run_dir).read_text(encoding="utf-8"))
    assert payload["calibration"]["status"] == "MEASURED"
    agreement = payload["annotation_agreement"]
    assert agreement["n_common"] == 5
    assert agreement["n_disagreements"] == 1
    assert agreement["kappa"] is not None
    assert agreement["confidence_interval"]["method"] == "cluster_bootstrap"


def test_cli_rejects_second_annotator_without_primary_labels(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels_b = tmp_path / "annotateur_b.csv"
    labels_b.write_text("observation_id,label\no1,1\n", encoding="utf-8")
    assert main(["--run", str(run_dir), "--labels-b", str(labels_b)]) == 4


def test_cli_rejects_empty_label_sheet(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels = tmp_path / "empty.csv"
    labels.write_text("observation_id,label\no1,\no2,\n", encoding="utf-8")
    assert main(["--run", str(run_dir), "--labels", str(labels)]) == 4


def test_cli_accepts_partially_filled_label_sheet(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels = tmp_path / "partial.csv"
    labels.write_text(
        "observation_id,label\no1,1\no2,0\no3,\no4,\no5,\n",
        encoding="utf-8",
    )
    code = main(
        ["--run", str(run_dir), "--labels", str(labels), "--min-labels", "2"]
    )
    assert code == 0
    payload = json.loads(default_report_path(run_dir).read_text(encoding="utf-8"))
    assert payload["calibration"]["status"] == "MEASURED"
    assert payload["calibration"]["label_count"] == 2


def test_cli_fails_on_invariant_violation(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    frame = _observations()
    frame.loc[0, "dst_uncertainty"] = 0.90
    frame.loc[0, "m_u"] = 0.90
    frame.loc[0, "m_n"] = -0.80
    frame.to_parquet(run_dir / "observations.parquet", index=False)
    code = main(["--run", str(run_dir)])
    assert code == 3
    payload = json.loads(default_report_path(run_dir).read_text(encoding="utf-8"))
    assert payload["status"] == "FAIL"


def test_cli_returns_error_when_artifact_missing(tmp_path) -> None:
    run_dir = tmp_path / "empty"
    run_dir.mkdir()
    assert main(["--run", str(run_dir)]) == 4


def test_cli_returns_error_on_unknown_label_id(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels = tmp_path / "labels.csv"
    labels.write_text("observation_id,label\nunknown,1\n", encoding="utf-8")
    assert main(["--run", str(run_dir), "--labels", str(labels)]) == 4


def test_cli_returns_error_on_malformed_labels_file(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    labels = tmp_path / "labels.csv"
    labels.write_text("track_a,label\no1,1\n", encoding="utf-8")
    assert main(["--run", str(run_dir), "--labels", str(labels)]) == 4
