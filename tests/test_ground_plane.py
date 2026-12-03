"""Tests headless de la calibration du plan sol par homographie.

Les points sont synthétiques : ils vérifient la géométrie, pas une mesure
terrain. Aucune valeur métrique réelle n'est inventée.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from shopsight.geometry import (
    GroundPlaneCalibration,
    apply_homography,
    compute_homography,
    control_point_errors_m,
    load_ground_plane,
    planar_distance_m,
)

IMAGE = [(100.0, 100.0), (300.0, 100.0), (300.0, 250.0), (100.0, 250.0)]
WORLD = [(0.0, 0.0), (2.0, 0.0), (2.0, 3.0), (0.0, 3.0)]


def _homography():
    return compute_homography(IMAGE, WORLD)


def test_homography_maps_known_points() -> None:
    homography = _homography()
    for image_point, world_point in zip(IMAGE, WORLD, strict=True):
        assert apply_homography(homography, image_point) == pytest.approx(world_point)


def test_planar_distance_uses_meters_of_the_world_plane() -> None:
    homography = _homography()
    assert planar_distance_m(homography, (100.0, 100.0), (300.0, 100.0)) == pytest.approx(2.0)
    assert planar_distance_m(homography, (100.0, 100.0), (100.0, 250.0)) == pytest.approx(3.0)
    assert planar_distance_m(
        homography, (100.0, 100.0), (300.0, 250.0)
    ) == pytest.approx(math.sqrt(13.0))
    assert planar_distance_m(homography, (100.0, 100.0), (100.0, 100.0)) == pytest.approx(0.0)


def test_control_point_errors_do_not_invent_accuracy() -> None:
    homography = _homography()
    errors = control_point_errors_m(
        homography,
        [((200.0, 175.0), (1.0, 1.5)), ((150.0, 100.0), (0.5, 0.0))],
    )
    assert errors == pytest.approx([0.0, 0.0], abs=1e-9)


def test_compute_homography_rejects_degenerate_inputs() -> None:
    with pytest.raises(ValueError):
        compute_homography(IMAGE[:3], WORLD[:3])
    with pytest.raises(ValueError):
        compute_homography(IMAGE, WORLD[:3])
    collinear = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 0.0)]
    with pytest.raises(ValueError):
        compute_homography(collinear, WORLD)


def test_apply_homography_rejects_invalid_points() -> None:
    homography = _homography()
    with pytest.raises(ValueError):
        apply_homography([[1.0, 0.0], [0.0, 1.0]], (1.0, 1.0))
    with pytest.raises(ValueError):
        apply_homography(homography, (math.nan, 1.0))
    with pytest.raises(ValueError):
        apply_homography(homography, (math.inf, 1.0))


def _payload() -> dict:
    return {
        "version": 1,
        "image_width": 634,
        "image_height": 360,
        "world_unit": "m",
        "source_image": "frame_source.png",
        "points": [
            {"name": "P1", "image": [100.0, 100.0], "world": [0.0, 0.0]},
            {"name": "P2", "image": [300.0, 100.0], "world": [2.0, 0.0]},
            {"name": "P3", "image": [300.0, 250.0], "world": [2.0, 3.0]},
            {"name": "P4", "image": [100.0, 250.0], "world": [0.0, 3.0]},
        ],
        "control_points": [
            {"name": "C1", "image": [200.0, 175.0], "world": [1.0, 1.5]}
        ],
    }


def test_load_ground_plane_recomputes_the_homography(tmp_path: Path) -> None:
    path = tmp_path / "ground_plane.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    calibration = load_ground_plane(path)
    assert calibration.image_width == 634
    assert calibration.image_height == 360
    assert calibration.source == "frame_source.png"
    assert len(calibration.image_points) == 4
    assert len(calibration.control_points) == 1
    assert calibration.distance_m((100.0, 100.0), (300.0, 100.0)) == pytest.approx(2.0)
    assert calibration.to_world((200.0, 175.0)) == pytest.approx((1.0, 1.5))
    errors = control_point_errors_m(
        calibration.homography, list(calibration.control_points)
    )
    assert errors == pytest.approx([0.0], abs=1e-9)


def test_load_ground_plane_rejects_invalid_payloads(tmp_path: Path) -> None:
    path = tmp_path / "ground_plane.json"

    def write(payload: dict) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_ground_plane(tmp_path / "absent.json")

    payload = _payload()
    payload["version"] = 2
    write(payload)
    with pytest.raises(ValueError):
        load_ground_plane(path)

    payload = _payload()
    payload["world_unit"] = "px"
    write(payload)
    with pytest.raises(ValueError):
        load_ground_plane(path)

    payload = _payload()
    payload["points"] = payload["points"][:3]
    write(payload)
    with pytest.raises(ValueError):
        load_ground_plane(path)

    payload = _payload()
    payload["points"][0]["image"] = [999.0, 100.0]
    write(payload)
    with pytest.raises(ValueError):
        load_ground_plane(path)

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_ground_plane(path)


def test_calibration_rejects_invalid_dimensions() -> None:
    homography = _homography()
    with pytest.raises(ValueError):
        GroundPlaneCalibration(homography, 0, 360)
    with pytest.raises(ValueError):
        GroundPlaneCalibration(homography, 634, -1)
