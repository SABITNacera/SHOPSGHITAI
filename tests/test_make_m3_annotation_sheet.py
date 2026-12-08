"""Tests de la feuille d'annotation M3 (fenetres, aveuglement, garde-fous)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from scripts.make_m3_annotation_sheet import (
    ANNOTATION_COLUMNS,
    FORBIDDEN_COLUMNS,
    build_sheet,
    main,
)


def _observations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "observation_id": "commercial:0:1",
                "layer": "commercial",
                "zone_id": 0,
                "zone_name": "point_de_vente",
                "track_uid": 1,
                "dwell_s": 5.0,
            },
            {
                "observation_id": "functional:0:2",
                "layer": "functional",
                "zone_id": 0,
                "zone_name": "caisse",
                "track_uid": 2,
                "dwell_s": 2.0,
            },
        ]
    )


def _segments() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "layer": "commercial",
                "zone_id": 0,
                "track_id": 1,
                "start_ts": 1.0,
                "end_ts": 2.5,
                "dwell_s": 1.5,
            },
            {
                "layer": "commercial",
                "zone_id": 0,
                "track_id": 1,
                "start_ts": 4.0,
                "end_ts": 7.5,
                "dwell_s": 3.5,
            },
            {
                "layer": "functional",
                "zone_id": 0,
                "track_id": 2,
                "start_ts": 1.0,
                "end_ts": 3.0,
                "dwell_s": 2.0,
            },
        ]
    )


def _write_run(
    tmp_path: Path,
    *,
    observations: pd.DataFrame | None = None,
    segments: pd.DataFrame | None = None,
) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    (observations if observations is not None else _observations()).to_parquet(
        run_dir / "observations.parquet", index=False
    )
    (segments if segments is not None else _segments()).to_parquet(
        run_dir / "segments.parquet", index=False
    )
    return run_dir


def test_build_sheet_lists_windows_and_is_blind(tmp_path) -> None:
    sheet = build_sheet(_write_run(tmp_path), layer="commercial")
    assert list(sheet.columns) == ANNOTATION_COLUMNS
    assert FORBIDDEN_COLUMNS.isdisjoint(sheet.columns)
    assert len(sheet) == 1
    row = sheet.iloc[0]
    assert row["observation_id"] == "commercial:0:1"
    assert row["n_windows"] == 2
    assert row["first_start_s"] == 1.0
    assert row["last_end_s"] == 7.5
    assert row["visit_windows_s"] == "1.000-2.500;4.000-7.500"
    assert row["visit_windows_tc"] == "00:01.000-00:02.500;00:04.000-00:07.500"
    assert row["label"] == "" and row["notes"] == ""


def test_build_sheet_all_layers_is_sorted(tmp_path) -> None:
    sheet = build_sheet(_write_run(tmp_path), layer="all")
    assert len(sheet) == 2
    assert list(sheet["layer"]) == ["commercial", "functional"]
    assert sheet["n_windows"].tolist() == [2, 1]


def test_build_sheet_rejects_observation_without_segment(tmp_path) -> None:
    observations = pd.concat(
        [
            _observations(),
            pd.DataFrame(
                [
                    {
                        "observation_id": "commercial:0:99",
                        "layer": "commercial",
                        "zone_id": 0,
                        "zone_name": "point_de_vente",
                        "track_uid": 99,
                        "dwell_s": 1.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="sans segment"):
        build_sheet(_write_run(tmp_path, observations=observations), layer="commercial")


def test_build_sheet_rejects_dwell_mismatch(tmp_path) -> None:
    observations = _observations()
    observations.loc[0, "dwell_s"] = 5.5
    with pytest.raises(ValueError, match="incoherente"):
        build_sheet(_write_run(tmp_path, observations=observations), layer="commercial")


def test_build_sheet_rejects_duplicate_observation_id(tmp_path) -> None:
    observations = pd.concat([_observations(), _observations().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="dupliques"):
        build_sheet(_write_run(tmp_path, observations=observations), layer="commercial")


def test_build_sheet_rejects_unknown_layer(tmp_path) -> None:
    with pytest.raises(ValueError, match="couche inconnue"):
        build_sheet(_write_run(tmp_path), layer="unknown")


def test_cli_writes_sheet_and_refuses_overwrite(tmp_path) -> None:
    run_dir = _write_run(tmp_path)
    output = tmp_path / "sheet.csv"
    assert main(["--run", str(run_dir), "--out", str(output), "--layer", "all"]) == 0
    assert output.is_file()
    sheet = pd.read_csv(output)
    assert len(sheet) == 2
    assert "label" in sheet.columns

    assert main(["--run", str(run_dir), "--out", str(output)]) == 3
    assert main(["--run", str(run_dir), "--out", str(output), "--force"]) == 0


def test_cli_returns_error_when_artifacts_missing(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--run", str(empty), "--out", str(tmp_path / "sheet.csv")]) == 2
