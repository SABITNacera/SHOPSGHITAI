"""Tests de l'audit spatial MS4 : invariants internes et controle manuel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scripts.audit_spatial import (
    audit_invariants,
    compare_manual_counts,
    main,
)


def _make_run(
    root: Path,
    *,
    duration_s: float = 300.0,
    enter_events: int = 1,
    visits: int = 1,
    heat_points: int = 4,
) -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    manifest = {
        "processing": {"fps_effective": 10.0, "duration_processed_s": duration_s},
        "summary": {"n_observations": heat_points},
        "evaluation_scope": "same_clip",
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3],
            "track_id": [1, 1, 1, 1],
            "x": [10.0, 10.0, 10.0, 10.0],
            "y": [50.0, 50.0, 50.0, 50.0],
        }
    ).to_parquet(run / "tracks.parquet", index=False)
    pd.DataFrame(
        {
            "layer": ["functional"],
            "zone_id": [0],
            "track_id": [1],
            "start_frame": [0],
            "end_frame": [3],
            "dwell_s": [0.4],
        }
    ).to_parquet(run / "segments.parquet", index=False)
    events = [
        {
            "layer": "functional",
            "track_id": 1,
            "zone_id": 0,
            "event": "enter",
            "frame_idx": index,
        }
        for index in range(enter_events)
    ]
    events.append(
        {
            "layer": "functional",
            "track_id": 1,
            "zone_id": 0,
            "event": "end_of_clip",
            "frame_idx": 3,
        }
    )
    pd.DataFrame(events).to_parquet(run / "events.parquet", index=False)
    pd.DataFrame(
        {
            "layer": ["functional"],
            "from_zone": [np.nan],
            "from_zone_name": ["OUTSIDE"],
            "to_zone": [0],
            "to_zone_name": ["gauche"],
            "count": [1],
            "share_from_origin": [1.0],
        }
    ).to_parquet(run / "flow_matrix.parquet", index=False)
    pd.DataFrame(
        {"layer": ["functional"], "zone_id": [0], "n_visits": [visits]}
    ).to_parquet(run / "zone_metrics.parquet", index=False)
    raw = np.zeros((10, 10), dtype=np.float32)
    raw[0, 0] = float(heat_points)
    np.savez_compressed(
        run / "heatmap.npz",
        raw=raw,
        width=np.int32(10),
        height=np.int32(10),
        n_points=np.int64(heat_points),
    )
    return run


def _write_manual(path: Path, rows: list[str]) -> Path:
    path.write_text("layer,zone_id,entries\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_invariants_pass_on_consistent_run(tmp_path: Path) -> None:
    run = _make_run(tmp_path, heat_points=4)

    checks, _ = audit_invariants(run)

    assert all(check["ok"] for check in checks), checks


def test_missing_manual_writes_pending_without_gap(tmp_path: Path) -> None:
    run = _make_run(tmp_path)

    code = main(["--run", str(run), "--out", str(tmp_path / "audit.json")])

    report = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert code == 2
    assert report["status"] == "PENDING"
    assert report["internal_invariants"] == "PASS"
    assert report["manual_control"]["status"] == "PENDING"
    assert report["manual_spec"]["minimum_duration_s"] == 300.0
    assert all(check["ok"] for check in report["internal_checks"])


def test_manual_counts_within_five_percent_pass(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    manual = _write_manual(tmp_path / "entries.csv", ["functional,0,1"])

    code = main(
        [
            "--run",
            str(run),
            "--manual",
            str(manual),
            "--out",
            str(tmp_path / "audit.json"),
        ]
    )

    report = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert code == 0
    assert report["status"] == "PASS"
    row = report["manual_control"]["rows"][0]
    assert row["relative_gap"] == 0.0
    assert row["ok"] is True


def test_manual_counts_beyond_five_percent_fail(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    manual = _write_manual(tmp_path / "entries.csv", ["functional,0,2"])

    code = main(
        ["--run", str(run), "--manual", str(manual), "--out", str(tmp_path / "audit.json")]
    )

    report = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert code == 3
    assert report["status"] == "FAIL"
    row = report["manual_control"]["rows"][0]
    assert row["relative_gap"] == 0.5
    assert row["ok"] is False


def test_too_short_clip_is_an_explicit_error(tmp_path: Path) -> None:
    run = _make_run(tmp_path, duration_s=10.0)
    manual = _write_manual(tmp_path / "entries.csv", ["functional,0,1"])

    code = main(
        ["--run", str(run), "--manual", str(manual), "--out", str(tmp_path / "audit.json")]
    )

    report = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert code == 4
    assert report["status"] == "ERROR"
    assert "clip trop court" in report["manual_control"]["reason"]


def test_internal_inconsistency_fails_even_without_manual(tmp_path: Path) -> None:
    run = _make_run(tmp_path, enter_events=2, visits=1)

    code = main(["--run", str(run), "--out", str(tmp_path / "audit.json")])

    report = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert code == 3
    assert report["status"] == "FAIL"
    assert report["internal_invariants"] == "FAIL"


def test_missing_manual_zone_is_reported(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    manual = _write_manual(tmp_path / "entries.csv", ["functional,1,1"])

    report = compare_manual_counts(run, manual)

    assert report["status"] == "FAIL"
    statuses = {(row["zone_id"], row["ok"]) for row in report["rows"]}
    assert (0, False) in statuses  # zone observee absente du comptage
    assert (1, False) in statuses  # zone manuelle inconnue du run


def test_manual_csv_requires_columns(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    manual = tmp_path / "bad.csv"
    manual.write_text("layer,zone_id\nfunctional,0\n", encoding="utf-8")

    try:
        compare_manual_counts(run, manual)
    except ValueError as error:
        assert "colonnes manquantes" in str(error)
    else:  # pragma: no cover - le test doit echouer si aucune exception
        raise AssertionError("un CSV incomplet doit etre rejete")
