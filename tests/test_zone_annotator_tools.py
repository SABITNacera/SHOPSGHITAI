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
from shopsight.shelf_segment_annotation import build_segment_entry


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


def test_hud_can_be_hidden_to_free_the_top_of_the_frame(tmp_path) -> None:
    """La barre d'aide peut se masquer ; un bouton '?' permet de la réafficher."""
    annotator = _annotator(tmp_path)
    with_hud = annotator._get_display_frame()
    assert not np.array_equal(with_hud, annotator._get_composed_frame())

    annotator._show_hud = False
    hidden = annotator._get_display_frame()
    # Seul le petit bouton de réouverture reste visible, le reste de la frame
    # doit être identique à l'image annotée sans barre textuelle.
    clean = annotator._get_composed_frame()
    hidden[:40, :] = clean[:40, :] = 0
    assert np.array_equal(hidden, clean)
    assert [h[4] for h in annotator._hud_hotspots] == ["hud"]


def test_clickable_hud_replaces_keyboard_when_focus_is_lost(tmp_path) -> None:
    """Les boutons du haut exécutent les mêmes actions sans ajouter de point canvas."""
    frame = np.full((200, 700, 3), 40, dtype=np.uint8)
    annotator = ZoneAnnotator(
        frame,
        zones_file=str(tmp_path / "zones.json"),
        shelf_segments_file=str(tmp_path / "segments.json"),
    )
    annotator._get_display_frame()

    def click_action(action: str) -> None:
        hotspot = next(h for h in annotator._hud_hotspots if h[4] == action)
        cx = (hotspot[0] + hotspot[2]) // 2
        cy = (hotspot[1] + hotspot[3]) // 2
        annotator._mouse_callback(cv2.EVENT_LBUTTONDOWN, cx, cy, 0, None)

    click_action("tool:shelf")
    assert annotator.tool == "shelf"
    assert annotator.segment_draft == []
    assert annotator.current_points == []

    entry = build_segment_entry(
        "a", zone_layer="commercial", zone_id=1,
        points=[(10, 50), (150, 50)], width=700, height=200,
        evidence_path=tmp_path / "segments_evidence.png",
    )
    annotator.segment_payload.append(entry)
    annotator._active_segment_id = "a"
    click_action("delete")
    assert annotator.segment_payload == []

    click_action("hud")
    assert annotator._show_hud is False
    annotator._get_display_frame()
    assert [h[4] for h in annotator._hud_hotspots] == ["hud"]

    click_action("hud")
    assert annotator._show_hud is True
    annotator._get_display_frame()
    click_action("quit")
    assert annotator._quit_requested is True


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


def test_load_accepts_v2_zones_config(tmp_path) -> None:
    """L'annotateur doit ouvrir le zones.json v2 produit par le projet."""
    payload = {
        "version": 2,
        "video_width": 634,
        "video_height": 360,
        "source": "fixture",
        "zones": [
            {
                "zone_id": 0,
                "name": "rayonnage",
                "layer": "commercial",
                "category": "test",
                "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "priority": 10,
                "color_bgr": [100, 255, 100],
            }
        ],
    }
    target = tmp_path / "zones.json"
    target.write_text(json.dumps(payload), encoding="utf-8")

    zones = ZoneAnnotator.load(str(target))
    assert len(zones) == 1
    assert zones[0].name == "rayonnage"
    assert zones[0].zone_id == 0


def test_preloaded_zones_are_never_rewritten(tmp_path) -> None:
    """Le préchargement est référentiel : la fermeture ne doit pas écraser le v2."""
    payload = {
        "version": 2,
        "video_width": 160,
        "video_height": 100,
        "zones": [{
            "zone_id": 0, "name": "rayonnage", "layer": "commercial",
            "category": "test", "polygon": [[0, 0], [100, 0], [100, 100]],
            "priority": 10, "color_bgr": [100, 255, 100],
        }],
    }
    target = tmp_path / "zones_v2.json"
    original = json.dumps(payload)
    target.write_text(original, encoding="utf-8")

    annotator = _annotator(tmp_path)
    annotator.preload_zones(str(target))
    assert len(annotator.zones) == 1
    assert annotator.zones[0].name == "rayonnage"
    assert annotator._zones_readonly is True

    annotator._save_zones_if_writable()
    assert target.read_text(encoding="utf-8") == original
    assert not (tmp_path / "zones.json").exists()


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
