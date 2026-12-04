"""Tests headless du clic de pied et du recalcul des distances.

Aucune image de terrain n'est nécessaire : les coordonnées sont des fixtures
synthétiques. L'interface OpenCV est testée par ses fonctions pures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scripts.annotate_shelf_foot_points import _hit_tab, _wrap_text

from shopsight.foot_point import (
    FOOT_RESULT_COLUMNS,
    FOOT_REVIEW_COLUMNS,
    FootPointDraft,
    build_foot_point_rows,
    draw_foot_point,
    foot_click_is_consistent,
    load_original_points,
    load_target_boxes,
    read_csv_rows,
    recompute_foot_results,
    resolve_machine_segment,
    summarize_foot_results,
    write_csv_rows,
)
from shopsight.geometry import ShelfSegmentGeometry, ShelfSegmentSet

WIDTH, HEIGHT = 160, 100


def _segment(
    segment_id: str,
    *,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    zone_id: int = 0,
) -> ShelfSegmentGeometry:
    return ShelfSegmentGeometry.model_validate(
        {
            "segment_id": segment_id,
            "zone_layer": "commercial",
            "zone_id": zone_id,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "geometry_valid": True,
            "visual_confirmed": True,
            "visual_evidence_ref": "fixture-evidence.png",
            "visual_confirmation_note": "fixture de test",
        }
    )


def _segment_set() -> ShelfSegmentSet:
    return ShelfSegmentSet(
        video_width=WIDTH,
        video_height=HEIGHT,
        segments=[
            _segment("haut", x1=0.0, y1=0.0, x2=1.0, y2=0.0),
            _segment("bas", x1=0.0, y1=0.9, x2=1.0, y2=0.9),
        ],
    )


def _zone_segment_set(
    *,
    segment_ids: list[str],
    zone_id: int,
    y: float = 0.5,
) -> ShelfSegmentSet:
    return ShelfSegmentSet(
        video_width=WIDTH,
        video_height=HEIGHT,
        segments=[
            _segment(
                segment_id,
                x1=0.0,
                y1=y,
                x2=1.0,
                y2=y,
                zone_id=zone_id,
            )
            for segment_id in segment_ids
        ],
    )


def _source_row() -> dict[str, str]:
    return {
        "sample_id": "S011",
        "frame_idx": "26",
        "track_id": "9",
        "evidence_path": "evidence/S011.jpg",
        "human_segment_id": "bas",
        "machine_segment_id": "haut",
        "reviewer": "SABIT Nacera",
        "review_date": "12/01/2026",
        "review_note": "pied réel cliqué",
    }


def _review_row(
    *,
    foot_x: str = "10.00",
    foot_y: str = "90.00",
    visible: str = "yes",
) -> dict[str, str]:
    return {
        **_source_row(),
        "image_width": str(WIDTH),
        "image_height": str(HEIGHT),
        "human_foot_x": foot_x,
        "human_foot_y": foot_y,
        "foot_visible": visible,
    }


def test_foot_point_draft_clamps_clears_and_marks_not_visible() -> None:
    draft = FootPointDraft()
    assert draft.has_point is False
    assert draft.foot_visible is True

    draft.place(-10.0, 150.0, width=WIDTH, height=HEIGHT)
    assert draft.x == 0.0
    assert draft.y == float(HEIGHT - 1)
    assert draft.has_point is True

    draft.mark_not_visible()
    assert draft.has_point is False
    assert draft.foot_visible is False

    draft.place(80.0, 80.0, width=WIDTH, height=HEIGHT)
    assert draft.foot_visible is True
    draft.clear()
    assert draft.has_point is False
    assert draft.foot_visible is True


def test_draw_foot_point_does_not_mutate_source_frame() -> None:
    frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    original = frame.copy()
    draft = FootPointDraft()
    draft.place(40.0, 90.0, width=WIDTH, height=HEIGHT)

    rendered = draw_foot_point(frame, draft, original_point=(40.0, 10.0))

    assert rendered is not frame
    np.testing.assert_array_equal(frame, original)
    assert not np.array_equal(rendered, original)


def test_build_foot_point_rows_records_clicks_and_pending_rows() -> None:
    rows = [
        _source_row(),
        {**_source_row(), "sample_id": "S012"},
    ]
    drafts = {
        "S011": FootPointDraft(),
        "S012": FootPointDraft(),
    }
    drafts["S011"].place(12.345, 67.891, width=WIDTH, height=HEIGHT)

    built = build_foot_point_rows(
        rows,
        drafts,
        {"S011": (WIDTH, HEIGHT)},
        reviewer="fallback",
        review_date="01/01/2026",
    )

    assert built[0]["foot_visible"] == "yes"
    assert built[0]["human_foot_x"] == "12.35"
    assert built[0]["human_foot_y"] == "67.89"
    assert built[0]["reviewer"] == "SABIT Nacera"
    assert built[1]["foot_visible"] == ""
    assert built[1]["human_foot_x"] == ""


def test_build_foot_point_rows_marks_not_visible_without_coordinates() -> None:
    draft = FootPointDraft()
    draft.mark_not_visible()

    built = build_foot_point_rows(
        [_source_row()],
        {"S011": draft},
        {"S011": (WIDTH, HEIGHT)},
    )

    assert built[0]["foot_visible"] == "no"
    assert built[0]["human_foot_x"] == ""
    assert built[0]["human_foot_y"] == ""


def test_recompute_at_human_foot_confirms_human_label() -> None:
    results = recompute_foot_results(
        [_review_row()],
        _segment_set(),
        {"S011": {"x": 10.0, "y": 10.0}},
    )

    row = results[0]
    assert row["nearest_at_human_foot"] == "bas"
    assert row["comparison_at_foot"] == "human_only"
    assert row["distance_to_human_segment_px"] == "0.000000"
    assert row["distance_to_machine_segment_px"] == "90.000000"
    assert row["point_shift_px"] == "80.000000"
    assert row["machine_point_x"] == "10.00"
    assert row["machine_point_y"] == "10.00"


def test_recompute_at_human_foot_confirms_machine_label() -> None:
    results = recompute_foot_results(
        [_review_row(foot_y="0.00")],
        _segment_set(),
        {"S011": {"x": 10.0, "y": 10.0}},
    )

    row = results[0]
    assert row["nearest_at_human_foot"] == "haut"
    assert row["comparison_at_foot"] == "machine_only"
    assert row["distance_to_human_segment_px"] == "90.000000"
    assert row["distance_to_machine_segment_px"] == "0.000000"


def test_recompute_does_not_invent_distance_when_foot_is_not_visible() -> None:
    results = recompute_foot_results(
        [
            _review_row(visible="no", foot_x="", foot_y=""),
            _review_row(foot_x="", foot_y="", visible=""),
        ],
        _segment_set(),
        {},
    )

    assert results[0]["comparison_at_foot"] == "foot_not_visible"
    assert results[0]["nearest_at_human_foot"] == ""
    assert results[0]["distance_px"] == ""
    assert results[0]["machine_segment_source"] == "not_evaluated"
    assert results[1]["comparison_at_foot"] == "not_annotated"
    assert results[1]["machine_segment_source"] == "not_evaluated"


def test_result_rows_follow_declared_columns() -> None:
    results = recompute_foot_results(
        [_review_row()],
        _segment_set(),
        {"S011": {"x": 10.0, "y": 10.0}},
    )

    assert "machine_segment_source" in FOOT_RESULT_COLUMNS
    assert list(results[0]) == list(FOOT_RESULT_COLUMNS)


def test_resolve_machine_segment_prefers_active_then_archive() -> None:
    active = _segment_set()
    archived = _zone_segment_set(segment_ids=["retire"], zone_id=7)

    active_segment, active_source = resolve_machine_segment(active, "bas")
    assert active_source == "active"
    assert active_segment is not None
    assert active_segment.segment_id == "bas"

    archived_segment, archived_source = resolve_machine_segment(
        active, "retire", archived_segments=archived
    )
    assert archived_source == "archived"
    assert archived_segment is not None
    assert archived_segment.segment_id == "retire"

    assert resolve_machine_segment(active, "retire") == (None, "unresolved")
    assert resolve_machine_segment(
        active, "absent", archived_segments=archived
    ) == (None, "unresolved")


def test_recompute_uses_active_candidates_for_archived_machine_zone() -> None:
    active = _zone_segment_set(segment_ids=["actif7"], zone_id=7, y=0.2)
    archived = _zone_segment_set(segment_ids=["retire"], zone_id=7, y=0.5)
    row = {
        **_review_row(foot_x="10.00", foot_y="50.00"),
        "human_segment_id": "actif7",
        "machine_segment_id": "retire",
    }

    results = recompute_foot_results(
        [row], active, {}, archived_segments=archived
    )

    result = results[0]
    assert result["machine_segment_source"] == "archived"
    assert result["nearest_at_human_foot"] == "actif7"
    assert result["comparison_at_foot"] == "human_only"
    assert result["distance_to_human_segment_px"] == "30.000000"
    assert result["distance_to_machine_segment_px"] == "0.000000"


def test_recompute_archived_machine_without_active_zone_has_no_figure() -> None:
    active = _segment_set()
    archived = _zone_segment_set(segment_ids=["retire"], zone_id=7, y=0.5)
    row = {
        **_review_row(foot_x="10.00", foot_y="50.00"),
        "human_segment_id": "actif7",
        "machine_segment_id": "retire",
    }

    results = recompute_foot_results(
        [row], active, {}, archived_segments=archived
    )

    result = results[0]
    assert result["machine_segment_source"] == "archived"
    assert result["comparison_at_foot"] == "no_publishable_segment"
    assert result["nearest_at_human_foot"] == ""
    assert result["distance_px"] == ""
    assert result["distance_to_human_segment_px"] == ""


def test_recompute_unresolved_machine_segment_is_reported_without_figures() -> None:
    row = {
        **_review_row(),
        "human_segment_id": "bas",
        "machine_segment_id": "disparu",
    }

    results = recompute_foot_results([row], _segment_set(), {})

    result = results[0]
    assert result["machine_segment_source"] == "unresolved"
    assert result["comparison_at_foot"] == "machine_segment_unresolved"
    assert result["nearest_at_human_foot"] == ""
    assert result["distance_px"] == ""
    assert result["distance_to_human_segment_px"] == ""
    assert result["distance_to_machine_segment_px"] == ""


def test_recompute_rejects_foot_outside_image() -> None:
    with pytest.raises(ValueError, match="pied hors image"):
        recompute_foot_results(
            [_review_row(foot_x="500.00")],
            _segment_set(),
            {},
        )


def test_load_original_points_maps_samples_and_tolerates_missing_file(
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame(
        {
            "frame_idx": [26, 26],
            "track_id": [9, 10],
            "point_x": [10.0, 20.0],
            "point_y": [30.0, 40.0],
        }
    )
    parquet = tmp_path / "shelf_distance.parquet"
    frame.to_parquet(parquet, index=False)
    rows = [
        _source_row(),
        {**_source_row(), "sample_id": "S012", "track_id": "10"},
    ]

    originals = load_original_points(rows, parquet)

    assert originals["S011"] == {"x": 10.0, "y": 30.0}
    assert originals["S012"] == {"x": 20.0, "y": 40.0}
    assert load_original_points(rows, tmp_path / "absent.parquet") == {}


def test_panel_tab_hit_and_message_wrapping() -> None:
    assert _hit_tab(0, 200) is True
    assert _hit_tab(45, 200) is True
    assert _hit_tab(46, 200) is False

    message = "Clic hors de la personne cible : reclique son pied."
    lines = _wrap_text(message, max_chars=20)

    assert len(lines) > 1
    assert all(len(line) <= 20 for line in lines)
    assert " ".join(lines) == message


def test_foot_click_is_consistent_rejects_another_person() -> None:
    target_box = (60.0, 35.0, 91.0, 89.0)

    assert foot_click_is_consistent(76.0, 288.0, target_box) is True
    assert foot_click_is_consistent(428.0, 288.0, target_box) is False
    assert foot_click_is_consistent(76.0, 50.0, target_box) is False


def test_load_target_boxes_maps_samples_and_tolerates_missing_file(
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame(
        {
            "frame_idx": [26, 26],
            "track_id": [9, 10],
            "x1": [60.0, 20.0],
            "y1": [35.0, 10.0],
            "x2": [91.0, 40.0],
            "y2": [89.0, 50.0],
        }
    )
    parquet = tmp_path / "tracks.parquet"
    frame.to_parquet(parquet, index=False)
    rows = [
        _source_row(),
        {**_source_row(), "sample_id": "S012", "track_id": "10"},
    ]

    boxes = load_target_boxes(rows, parquet)

    assert boxes["S011"] == (60.0, 35.0, 91.0, 89.0)
    assert boxes["S012"] == (20.0, 10.0, 40.0, 50.0)
    assert load_target_boxes(rows, tmp_path / "absent.parquet") == {}


def test_foot_point_csv_roundtrip_and_summary(tmp_path: Path) -> None:
    built = build_foot_point_rows(
        [_source_row()],
        {"S011": FootPointDraft(10.0, 90.0)},
        {"S011": (WIDTH, HEIGHT)},
    )
    target = tmp_path / "foot_point_review.csv"
    write_csv_rows(target, FOOT_REVIEW_COLUMNS, built)

    loaded = read_csv_rows(target)
    assert loaded == built

    results = recompute_foot_results(loaded, _segment_set(), {})
    assert summarize_foot_results(results) == {"human_only": 1}
