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
    ANNOTATION_TOOLS,
    ShelfLineDraft,
    delete_shelf_line_annotation,
    draw_shelf_line,
    evidence_path_for,
    nearest_point_index,
    save_shelf_line_annotation,
    validate_drawing_points,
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


def test_annotation_tools_are_the_three_expected_ones() -> None:
    assert ANNOTATION_TOOLS == ("polygon", "shelf", "select")


@pytest.mark.parametrize(
    "points",
    [
        [],
        [(10.0, 20.0)],
        [(10.0, 20.0), (10.0, 20.0)],
        [(10.0, 20.0), (200.0, 20.0)],
        [(10.0, 20.0), (150.0, 20.0), (20.0, 30.0)],
        [(float("nan"), 20.0), (150.0, 20.0)],
    ],
)
def test_validate_drawing_points_rejects_unusable_segments(points) -> None:
    with pytest.raises(GeometryValidationError):
        validate_drawing_points(points, width=160, height=100)


def test_shelf_line_draft_two_clicks_restart_and_clear() -> None:
    draft = ShelfLineDraft()
    draft.place(10.0, 20.0)
    draft.place(150.0, 20.0)
    assert draft.points == [(10.0, 20.0), (150.0, 20.0)]

    # Un troisième clic recommence un nouveau trait au lieu d'ajouter un point.
    draft.place(30.0, 60.0)
    assert draft.points == [(30.0, 60.0)]

    draft.clear()
    assert draft.points == []


def test_shelf_line_draft_moves_endpoint_inside_image() -> None:
    draft = ShelfLineDraft()
    draft.place(10.0, 20.0)
    draft.place(150.0, 20.0)

    draft.move_endpoint(1, 500.0, -30.0, width=160, height=100)

    assert draft.points[1] == (160.0, 0.0)
    with pytest.raises(IndexError):
        draft.move_endpoint(2, 10.0, 10.0, width=160, height=100)


def test_shelf_line_draft_validity_follows_drawing_state() -> None:
    draft = ShelfLineDraft()
    assert draft.validity(width=160, height=100)[0] is False

    draft.place(10.0, 20.0)
    assert draft.validity(width=160, height=100)[0] is False

    draft.place(10.0, 20.0)
    assert draft.validity(width=160, height=100)[0] is False

    # Le troisième clic redémarre le trait : on repose deux extrémités distinctes.
    draft.clear()
    draft.place(10.0, 20.0)
    draft.place(150.0, 20.0)
    valid, reason = draft.validity(width=160, height=100)
    assert valid is True
    assert "N" in reason


def test_nearest_point_index_only_selects_within_radius() -> None:
    points = [(10.0, 20.0), (150.0, 20.0)]
    assert nearest_point_index(points, 12.0, 22.0) == 0
    assert nearest_point_index(points, 148.0, 18.0) == 1
    assert nearest_point_index(points, 80.0, 20.0) is None


def test_delete_shelf_line_annotation_removes_json_and_evidence(tmp_path) -> None:
    target = tmp_path / "shelf_line.json"
    save_shelf_line_annotation(_frame(), [(10.0, 50.0), (150.0, 50.0)], target)

    removed = delete_shelf_line_annotation(target)

    assert {path.name for path in removed} == {target.name, "shelf_line_evidence.png"}
    assert not target.exists()
    assert not evidence_path_for(target).exists()
    assert delete_shelf_line_annotation(target) == []


def test_moved_endpoint_is_persisted_and_usable_by_distance_module(tmp_path) -> None:
    target = tmp_path / "shelf_line.json"
    draft = ShelfLineDraft()
    draft.place(10.0, 50.0)
    draft.place(150.0, 50.0)
    draft.move_endpoint(1, 150.0, 90.0, width=160, height=100)

    save_shelf_line_annotation(_frame(), draft.points, target, d_ref=0.4)

    geometry = load_shelf_line(target, width=160, height=100)
    assert geometry.coordinates["y2"] == pytest.approx(90.0)
    result = compute_shelf_distance_from_point(
        80.0, 70.0, geometry, width=160, height=100
    )
    assert result.distance_px == pytest.approx(0.0)
    assert result.shelf_proximity_score is not None
