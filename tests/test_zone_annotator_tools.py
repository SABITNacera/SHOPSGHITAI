"""Tests headless des outils de l'écran de configuration (sans fenêtre OpenCV).

On appelle directement les callbacks souris et les actions clavier de
``ZoneAnnotator`` : aucune fenêtre n'est ouverte et aucune saisie terminale
n'est nécessaire car ``line_id`` et ``d_ref`` sont fournis au constructeur.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from legacy.cctv_heatmap.core.zone_manager import Zone, ZoneAnnotator

from shopsight.geometry import load_shelf_line
from shopsight.shelf_annotation import evidence_path_for


def _annotator(tmp_path, **kwargs) -> ZoneAnnotator:
    frame = np.full((100, 160, 3), 40, dtype=np.uint8)
    return ZoneAnnotator(
        frame,
        zones_file=str(tmp_path / "zones.json"),
        shelf_line_id="etagere_A",
        shelf_d_ref=0.25,
        **kwargs,
    )


def test_default_tool_is_polygon_and_keys_map_to_the_three_tools(tmp_path) -> None:
    annotator = _annotator(tmp_path)
    assert annotator.tool == "polygon"
    assert annotator.TOOL_KEYS == {"1": "polygon", "2": "shelf", "3": "select"}


def test_shelf_tool_draws_and_moves_endpoint_with_mouse_callbacks(tmp_path) -> None:
    annotator = _annotator(tmp_path)
    annotator.tool = "shelf"

    annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, 10, 50, 0, None)
    annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, 150, 50, 0, None)
    assert annotator.shelf_points == [(10.0, 50.0), (150.0, 50.0)]

    annotator._drag_target = ("shelf", 1)
    annotator._mouse_callback(
        cv2.EVENT_MOUSEMOVE, 500, -20, cv2.EVENT_FLAG_LBUTTON, None
    )
    annotator._mouse_callback(cv2.EVENT_LBUTTONUP, 500, -20, 0, None)
    assert annotator.shelf_points[1] == (160.0, 0.0)


def test_select_tool_finds_endpoints_and_polygon_vertices(tmp_path) -> None:
    annotator = _annotator(tmp_path)
    annotator.zones.append(
        Zone(zone_id=0, name="Zone 1", polygon=[(20, 20), (60, 20), (60, 60)])
    )
    annotator.draft.place(100.0, 50.0)

    assert annotator._find_selectable(102.0, 51.0) == ("shelf", 0)
    assert annotator._find_selectable(22.0, 21.0) == ("zone", 0, 0)
    assert annotator._find_selectable(80.0, 80.0) is None


def test_shelf_line_is_saved_with_evidence_and_deleted(tmp_path) -> None:
    annotator = _annotator(tmp_path)
    annotator.tool = "shelf"
    annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, 10, 50, 0, None)
    annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, 150, 50, 0, None)

    annotator.validate_shelf_line()

    target = annotator.shelf_line_file
    assert json.loads(Path(target).read_text(encoding="utf-8"))["validated"] is True
    assert evidence_path_for(target).is_file()
    assert annotator.shelf_line_payload is not None

    # Une modification après validation rend le trait périmé.
    annotator._drag_target = ("shelf", 0)
    annotator._mouse_callback(
        cv2.EVENT_MOUSEMOVE, 20, 60, cv2.EVENT_FLAG_LBUTTON, None
    )
    assert annotator._shelf_dirty is True

    annotator.delete_shelf_line()
    assert annotator.shelf_points == []
    assert annotator.shelf_line_payload is None
    assert not evidence_path_for(target).exists()


def test_saved_shelf_line_is_usable_by_distance_module(tmp_path) -> None:
    annotator = _annotator(tmp_path)
    annotator.tool = "shelf"
    annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, 10, 20, 0, None)
    annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, 150, 20, 0, None)
    annotator.validate_shelf_line()

    geometry = load_shelf_line(annotator.shelf_line_file, width=160, height=100)
    assert geometry.validated is True
    assert geometry.coordinates["x1"] == 10.0
    assert geometry.d_ref == 0.25
