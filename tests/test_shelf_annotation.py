"""Tests headless de l'annotation du trait d'étagère par dessin.

L'interface OpenCV n'est pas exécutée ici : on teste la persistance pure, qui
reçoit les deux points cliqués et produit géométrie + preuve visuelle.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from shopsight.geometry import (
    GeometryValidationError,
    compute_shelf_distance_from_point,
    load_shelf_line,
)
from shopsight.shelf_annotation import (
    draw_shelf_line,
    evidence_path_for,
    save_shelf_line_annotation,
)


def _frame() -> np.ndarray:
    return np.full((100, 160, 3), 40, dtype=np.uint8)


def test_draw_shelf_line_does_not_mutate_source() -> None:
    frame = _frame()
    original = frame.copy()

    rendered = draw_shelf_line(frame, (10, 20), (150, 20))

    assert rendered is not frame
    np.testing.assert_array_equal(frame, original)
    assert not np.array_equal(rendered, original)


def test_evidence_path_is_derived_from_geometry_file() -> None:
    assert evidence_path_for("config/shelf_line.json").name == "shelf_line_evidence.png"


def test_save_shelf_line_annotation_writes_validated_geometry_and_evidence(
    tmp_path,
) -> None:
    target = tmp_path / "shelf_line.json"
    evidence = tmp_path / "preuve.png"

    payload, evidence_path = save_shelf_line_annotation(
        _frame(),
        [(10.0, 50.0), (150.0, 50.0)],
        target,
        line_id="etagere_A",
        evidence_path=evidence,
    )

    assert evidence_path == evidence
    assert evidence.is_file()
    assert payload["validated"] is True
    assert payload["line_id"] == "etagere_A"
    assert payload["d_ref"] is None
    assert payload["visual_evidence_ref"] == str(evidence)
    assert json.loads(target.read_text(encoding="utf-8")) == payload

    geometry = load_shelf_line(target, width=160, height=100)
    assert geometry.validated is True
    assert geometry.coordinates == {
        "x1": 10.0, "y1": 50.0, "x2": 150.0, "y2": 50.0,
    }
    result = compute_shelf_distance_from_point(
        80.0, 90.0, geometry, width=160, height=100
    )
    assert result.distance_px == pytest.approx(40.0)
    assert result.shelf_proximity_score is None


def test_save_shelf_line_annotation_keeps_explicit_d_ref(tmp_path) -> None:
    target = tmp_path / "shelf_line.json"
    payload, _ = save_shelf_line_annotation(
        _frame(), [(0.0, 20.0), (160.0, 20.0)], target, line_id="ligne", d_ref=0.25
    )
    assert payload["d_ref"] == pytest.approx(0.25)
    geometry = load_shelf_line(target, width=160, height=100)
    result = compute_shelf_distance_from_point(
        80.0, 60.0, geometry, width=160, height=100
    )
    assert result.shelf_proximity_score is not None


@pytest.mark.parametrize(
    "points",
    [
        [(10.0, 20.0), (10.0, 20.0)],
        [(10.0, 20.0), (200.0, 20.0)],
        [(10.0, 20.0), (150.0, 20.0), (20.0, 30.0)],
    ],
)
def test_save_shelf_line_annotation_rejects_invalid_drawing(
    tmp_path, points
) -> None:
    target = tmp_path / "shelf_line.json"

    with pytest.raises(GeometryValidationError):
        save_shelf_line_annotation(_frame(), points, target)

    assert not target.exists()
    assert not evidence_path_for(target).exists()
