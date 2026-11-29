"""T01 à T12 : géométrie du trait d'étagère et garde-fou de validation.

Les tests sont écrits avant le code de la mission. Aucun d'entre eux ne fournit
de coordonnées réelles d'étagère : les seules géométries valides sont des
fixtures de test accompagnées d'une preuve visuelle simulée.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from shopsight.config import FusionConfig
from shopsight.geometry import (
    ShelfLineGeometry,
    compute_shelf_distance_from_point,
    project_to_segment,
    shelf_proximity_vd,
    validate_shelf_line,
)
from shopsight.geometry.distance import bottom_center, normalized_distance
from shopsight.geometry.validation import GeometryValidationError
from shopsight.perception import Detection
from shopsight.pipeline import OBSERVATION_COLUMNS
from shopsight.shelf_distance import SHELF_DISTANCE_COLUMNS, pending_block
from shopsight.spatial import Observation, build_segments, segment_evidence
from shopsight.zones import ZoneSet

ROOT = Path(__file__).resolve().parents[1]


def _evidence(tmp_path: Path) -> Path:
    evidence = tmp_path / "preuve_visuelle.png"
    evidence.write_bytes(b"fixture de test - pas une preuve terrain")
    return evidence


def _valid_geometry(tmp_path: Path, *, d_ref: float | None = None) -> ShelfLineGeometry:
    return validate_shelf_line(
        {
            "line_id": "fixture_test",
            "x1": 10.0,
            "y1": 20.0,
            "x2": 110.0,
            "y2": 20.0,
            "validated": True,
            "visual_evidence_ref": str(_evidence(tmp_path)),
            "d_ref": d_ref,
        },
        width=634,
        height=360,
    )


def test_T01_zones_schema_has_no_shelf_segment() -> None:
    """T01 : zones.json reste inchangé et n'invente aucune géométrie."""
    payload = json.loads((ROOT / "config" / "zones.json").read_text(encoding="utf-8"))
    assert "shelf_segment" not in payload
    assert "shelf_line" not in payload
    zone_set = ZoneSet.model_validate(payload)
    assert len(zone_set.zones) == 6
    assert ZoneSet.model_config.get("extra") == "forbid"


def test_T02_default_geometry_is_unvalidated_with_null_coordinates() -> None:
    """T02 : géométrie par défaut non validée, coordonnées nulles, aucun résultat."""
    geometry = ShelfLineGeometry()
    assert geometry.validated is False
    assert all(value is None for value in geometry.coordinates.values())
    assert geometry.output_fields()["shelf_geometry_valid"] is False

    result = compute_shelf_distance_from_point(
        60.0, 50.0, geometry, width=634, height=360, d_ref=0.5
    )
    assert result.shelf_distance_norm is None
    assert result.shelf_proximity_score is None
    assert result.shelf_geometry_valid is False


def test_T03_bottom_center_uses_midpoint_x_and_lower_y() -> None:
    """T03 : bottom-center = milieu de l'arête basse, pour la boîte et le détecteur."""
    assert bottom_center((10.0, 20.0, 50.0, 80.0)) == pytest.approx((30.0, 80.0))
    detection = Detection(0, 0.0, 1, (10.0, 20.0, 50.0, 80.0), 0.9)
    assert detection.foot == pytest.approx((30.0, 80.0))
    with pytest.raises(GeometryValidationError):
        bottom_center((10.0, 20.0, 50.0))


def test_T04_validation_rejects_invalid_segment_geometry(tmp_path: Path) -> None:
    """T04 : coordonnées finies, extrémités distinctes et dans l'image."""
    evidence = str(_evidence(tmp_path))
    invalid_payloads = [
        {"validated": True, "x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 0.0},
        {
            "validated": True, "x1": float("nan"), "y1": 20.0, "x2": 110.0,
            "y2": 20.0, "visual_evidence_ref": evidence,
        },
        {
            "validated": True, "x1": 10.0, "y1": 20.0, "x2": 10.0, "y2": 20.0,
            "visual_evidence_ref": evidence,
        },
        {
            "validated": True, "x1": 10.0, "y1": 20.0, "x2": 700.0, "y2": 20.0,
            "visual_evidence_ref": evidence,
        },
    ]
    for payload in invalid_payloads:
        with pytest.raises(GeometryValidationError):
            validate_shelf_line(payload, width=634, height=360)


def test_T05_visual_evidence_required_before_validation(tmp_path: Path) -> None:
    """T05 : sans preuve visuelle, la géométrie n'est jamais déclarée validée."""
    candidate = {
        "x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 20.0,
    }
    unvalidated = validate_shelf_line(candidate, width=634, height=360)
    assert unvalidated.validated is False
    assert all(value is None for value in unvalidated.coordinates.values())

    with pytest.raises(GeometryValidationError):
        validate_shelf_line({**candidate, "validated": True}, width=634, height=360)
    with pytest.raises(GeometryValidationError):
        validate_shelf_line(
            {**candidate, "validated": True, "visual_evidence_ref": str(tmp_path / "absent.png")},
            width=634,
            height=360,
        )
    assert _valid_geometry(tmp_path).validated is True


def test_T06_projection_is_perpendicular_and_clamped(tmp_path: Path) -> None:
    """T06 : projection orthogonale bornée aux deux extrémités du segment."""
    geometry = _valid_geometry(tmp_path)
    assert project_to_segment(60.0, 50.0, geometry) == pytest.approx((30.0, 0.5))
    assert project_to_segment(60.0, 20.0, geometry) == pytest.approx((0.0, 0.5))
    assert project_to_segment(0.0, 20.0, geometry) == pytest.approx((10.0, 0.0))
    assert project_to_segment(120.0, 20.0, geometry) == pytest.approx((10.0, 1.0))


def test_T07_projection_on_diagonal_segment(tmp_path: Path) -> None:
    """T07 : la projection reste correcte sur un segment oblique."""
    evidence = _evidence(tmp_path)
    geometry = validate_shelf_line(
        {
            "x1": 0.0, "y1": 0.0, "x2": 30.0, "y2": 40.0,
            "validated": True, "visual_evidence_ref": str(evidence),
        },
        width=634,
        height=360,
    )
    assert project_to_segment(30.0, 0.0, geometry) == pytest.approx((24.0, 0.36))


def test_T08_normalization_is_pixels_never_meters(tmp_path: Path) -> None:
    """T08 : distance normalisée par la diagonale, unité explicitement pixels."""
    geometry = _valid_geometry(tmp_path)
    result = compute_shelf_distance_from_point(
        60.0, 50.0, geometry, width=300, height=400
    )
    assert result.distance_px == pytest.approx(30.0)
    assert result.shelf_distance_norm == pytest.approx(30.0 / 500.0)
    assert result.distance_unit == "pixels"
    assert not hasattr(result, "distance_m")
    assert normalized_distance(30.0, 300, 400) == pytest.approx(0.06)
    with pytest.raises(GeometryValidationError):
        normalized_distance(30.0, 0, 400)


def test_T09_missing_d_ref_keeps_score_null(tmp_path: Path) -> None:
    """T09 : sans d_ref explicite, aucun score n'est inventé."""
    assert shelf_proximity_vd(0.2, None) is None
    geometry = _valid_geometry(tmp_path)
    result = compute_shelf_distance_from_point(
        60.0, 50.0, geometry, width=634, height=360
    )
    assert result.shelf_distance_norm is not None
    assert result.shelf_proximity_score is None


def test_T10_explicit_d_ref_produces_bounded_score(tmp_path: Path) -> None:
    """T10 : d_ref configurable, score borné, sans seuil expérimental par défaut."""
    assert shelf_proximity_vd(0.0, 1.0) == pytest.approx(1.0)
    assert shelf_proximity_vd(0.2, 0.5) == pytest.approx(math.exp(-0.4))
    for invalid in (0.0, -1.0, float("nan")):
        assert shelf_proximity_vd(0.2, invalid) is None

    geometry = _valid_geometry(tmp_path, d_ref=0.5)
    result = compute_shelf_distance_from_point(
        60.0, 50.0, geometry, width=300, height=400
    )
    assert result.shelf_proximity_score == pytest.approx(round(math.exp(-0.06 / 0.5), 6))
    assert 0.0 <= result.shelf_proximity_score <= 1.0
    assert "d_ref" not in FusionConfig.model_fields


def test_T11_unvalidated_geometry_never_produces_distance_or_score() -> None:
    """T11 : garde-fou central, aucun score ni artefact sans géométrie validée."""
    block = pending_block("fixture de test")
    assert block["status"] == "PENDING"
    assert block["shelf_geometry_valid"] is False
    assert block["shelf_distance_norm"] is None
    assert block["shelf_proximity_score"] is None
    assert block["shelf_line_id"] is None
    assert block["artifact"] is None
    assert all(value is None for value in block["coordinates"].values())
    assert "shelf_proximity_score" in SHELF_DISTANCE_COLUMNS

    with pytest.raises(GeometryValidationError):
        project_to_segment(60.0, 50.0, ShelfLineGeometry())


def test_T12_dst_m3_legacy_evidence_unchanged(zone_set: ZoneSet) -> None:
    """T12 : v_D historique au centroïde et colonnes DST/M3 inchangées."""
    items = [
        Observation(0, 0.0, 1, 50.0, 10.0, 0, 0),
        Observation(1, 0.1, 1, 50.0, 10.0, 0, 0),
    ]
    segments = build_segments(items, zone_set, "functional", 10.0)
    rows = segment_evidence(segments, zone_set, "functional", tau_dwell_s=0.2, reach_k=1.0)
    assert len(rows) == 1
    row = rows[0]
    assert row["v_D"] == pytest.approx(math.exp(-1.0 * float(row["mean_dist_norm"])))
    assert row["v_T"] == pytest.approx(0.5)
    assert row["v_V"] == pytest.approx(0.0)
    assert "v_D" in OBSERVATION_COLUMNS
    assert "shelf_distance_norm" not in OBSERVATION_COLUMNS
    assert "shelf_proximity_score" not in OBSERVATION_COLUMNS
