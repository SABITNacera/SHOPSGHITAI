"""Tests de la conversion fiche CSV -> calibration sol JSON.

Les points sont synthétiques : ils vérifient la conversion et l'absence de
valeur inventée, pas une mesure terrain.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from scripts.convert_ground_plane_measurements import (
    COLUMNS,
    MeasurementError,
    build_calibration_payload,
    main,
    read_measurement_rows,
    write_calibration,
)

from shopsight.geometry import load_ground_plane

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config" / "ground_plane_measurements_template.csv"

IMAGE = [(100.0, 100.0), (300.0, 100.0), (300.0, 250.0), (100.0, 250.0)]
WORLD = [(0.0, 0.0), (2.0, 0.0), (2.0, 3.0), (0.0, 3.0)]


def _row(
    role: str,
    point_id: str,
    *,
    image_x: object = "",
    image_y: object = "",
    world_x: object = "",
    world_y: object = "",
    frame: str = "26",
    measured_by: str = "SABIT Nacera",
    measure_date: str = "2026-12-04",
    notes: str = "",
) -> dict[str, str]:
    return {
        "role": role,
        "point_id": point_id,
        "frame_idx": frame,
        "image_x_px": str(image_x),
        "image_y_px": str(image_y),
        "world_x_m": str(world_x),
        "world_y_m": str(world_y),
        "measured_by": measured_by,
        "measure_date": measure_date,
        "notes": notes,
    }


def _rows() -> list[dict[str, str]]:
    rows = [
        _row("calibration", f"P{index + 1}", image_x=image_x, image_y=image_y,
             world_x=world_x, world_y=world_y)
        for index, ((image_x, image_y), (world_x, world_y)) in enumerate(
            zip(IMAGE, WORLD, strict=True)
        )
    ]
    rows.append(
        _row("control", "C1", image_x=200.0, image_y=175.0,
             world_x=1.0, world_y=1.5)
    )
    return rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in COLUMNS})


def test_template_requires_real_measurements() -> None:
    rows = read_measurement_rows(TEMPLATE)

    assert len(rows) == 7
    assert [row["role"] for row in rows].count("calibration") == 6
    assert [row["role"] for row in rows].count("control") == 1
    assert all(row["image_x_px"] == "" for row in rows)

    with pytest.raises(MeasurementError, match="valeur manquante"):
        build_calibration_payload(
            rows, image_width=634, image_height=360
        )

    filled_metadata = [dict(row) for row in rows]
    for row in filled_metadata:
        row["frame_idx"] = "26"
        row["measured_by"] = "SABIT Nacera"
        row["measure_date"] = "2026-12-04"
    with pytest.raises(MeasurementError, match="image_x_px : valeur manquante"):
        build_calibration_payload(
            filled_metadata, image_width=634, image_height=360
        )


def test_build_write_and_reload_roundtrip(tmp_path: Path) -> None:
    payload = build_calibration_payload(
        _rows(),
        image_width=634,
        image_height=360,
        source_image="frame_26_634x360.png",
    )

    assert payload["version"] == 1
    assert payload["world_unit"] == "m"
    assert payload["image_width"] == 634
    assert payload["image_height"] == 360
    assert payload["source_image"] == "frame_26_634x360.png"
    assert [point["name"] for point in payload["points"]] == [
        "P1",
        "P2",
        "P3",
        "P4",
    ]
    assert [point["name"] for point in payload["control_points"]] == ["C1"]

    target = write_calibration(tmp_path / "ground_plane.json", payload)
    calibration = load_ground_plane(target)

    assert calibration.image_width == 634
    assert calibration.distance_m((100.0, 100.0), (300.0, 100.0)) == pytest.approx(
        2.0
    )
    assert calibration.to_world((200.0, 175.0)) == pytest.approx((1.0, 1.5))


def test_header_must_match_the_template(tmp_path: Path) -> None:
    path = tmp_path / "measurements.csv"
    path.write_text(
        "role,point_id,image_x_px\ncalibration,P1,1.0\n", encoding="utf-8"
    )

    with pytest.raises(MeasurementError, match="en-tête CSV inattendu"):
        read_measurement_rows(path)


def test_duplicate_point_id_is_rejected() -> None:
    rows = _rows()
    rows[1]["point_id"] = "P1"

    with pytest.raises(MeasurementError, match="point_id dupliqué"):
        build_calibration_payload(rows, image_width=634, image_height=360)


def test_unknown_role_is_rejected() -> None:
    rows = _rows()
    rows[0]["role"] = "estimate"

    with pytest.raises(MeasurementError, match="rôle"):
        build_calibration_payload(rows, image_width=634, image_height=360)


def test_operator_and_date_are_required() -> None:
    rows = _rows()
    rows[0]["measured_by"] = ""

    with pytest.raises(MeasurementError, match="measured_by : valeur manquante"):
        build_calibration_payload(rows, image_width=634, image_height=360)


def test_mixed_frames_are_rejected() -> None:
    rows = _rows()
    rows[2]["frame_idx"] = "27"

    with pytest.raises(MeasurementError, match="une seule frame"):
        build_calibration_payload(rows, image_width=634, image_height=360)


def test_point_outside_image_is_rejected() -> None:
    rows = _rows()
    rows[0]["image_x_px"] = "700"

    with pytest.raises(MeasurementError, match="image_x_px hors de"):
        build_calibration_payload(rows, image_width=634, image_height=360)


def test_collinear_calibration_points_are_rejected() -> None:
    rows = _rows()
    rows[2]["image_x_px"] = "150.0"
    rows[2]["image_y_px"] = "100.0"

    with pytest.raises(MeasurementError, match="alignés"):
        build_calibration_payload(rows, image_width=634, image_height=360)


def test_four_calibration_points_and_one_control_are_required() -> None:
    rows = _rows()
    with pytest.raises(MeasurementError, match="au moins 4 points de calage"):
        build_calibration_payload(rows[:3], image_width=634, image_height=360)

    without_control = [row for row in rows if row["role"] == "calibration"]
    with pytest.raises(MeasurementError, match="au moins 1 point de contrôle"):
        build_calibration_payload(
            without_control, image_width=634, image_height=360
        )


def test_lowercase_role_is_accepted() -> None:
    rows = _rows()
    for row in rows:
        row["role"] = row["role"].upper()

    payload = build_calibration_payload(
        rows, image_width=634, image_height=360
    )

    assert len(payload["points"]) == 4
    assert len(payload["control_points"]) == 1


def test_cli_writes_json_and_reports_control_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "measurements.csv"
    _write_csv(source, _rows())
    target = tmp_path / "ground_plane.json"

    code = main(
        [
            "--input",
            str(source),
            "--output",
            str(target),
            "--image-width",
            "634",
            "--image-height",
            "360",
            "--source-image",
            "frame_26_634x360.png",
        ]
    )

    assert code == 0
    assert target.is_file()
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["source_image"] == "frame_26_634x360.png"
    assert load_ground_plane(target).distance_m(
        (100.0, 100.0), (100.0, 250.0)
    ) == pytest.approx(3.0)
    output = capsys.readouterr().out
    assert "erreur contrôle" in output
    assert "0.000000 m" in output
