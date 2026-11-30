"""T13–T14 et propriétés des segments de rayonnage multi-zones.

Les coordonnées de ces tests sont des fixtures synthétiques, jamais des
coordonnées terrain. Aucune confirmation visuelle réelle n'est simulée : la
confirmation est un champ explicite, distinct de la validation géométrique.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from shopsight.geometry import (
    GeometryValidationError,
    ShelfSegmentGeometry,
    ShelfSegmentSet,
    compute_zone_shelf_distance,
    compute_zone_shelf_distance_from_point,
    load_shelf_segment_set,
    project_to_normalized_segment,
)

WIDTH, HEIGHT = 160, 100


def _segment(
    segment_id: str,
    *,
    zone_id: int = 0,
    layer: str = "commercial",
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confirmed: bool = True,
    geometry_valid: bool = True,
    d_ref: float | None = None,
    evidence: str | None = "fixture-evidence.png",
) -> ShelfSegmentGeometry:
    return ShelfSegmentGeometry.model_validate(
        {
            "segment_id": segment_id,
            "zone_layer": layer,
            "zone_id": zone_id,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "geometry_valid": geometry_valid,
            "visual_confirmed": confirmed,
            "visual_evidence_ref": evidence if confirmed else None,
            "visual_confirmation_note": "fixture de test" if confirmed else None,
            "d_ref": d_ref,
        }
    )


def _evidence(tmp_path: Path) -> Path:
    path = tmp_path / "fixture-evidence.png"
    path.write_bytes(b"fixture - pas une preuve terrain")
    return path


def test_T13_minimum_distance_and_nearest_id_within_zone() -> None:
    segments = [
        _segment("haut", x1=0.0, y1=0.2, x2=1.0, y2=0.2),
        _segment("bas", x1=0.0, y1=0.8, x2=1.0, y2=0.8),
        # Autre zone et segment non confirmé : exclus du calcul.
        _segment("autre_zone", zone_id=1, x1=0.0, y1=0.75, x2=1.0, y2=0.75),
        _segment("non_confirme", confirmed=False, x1=0.0, y1=0.75, x2=1.0, y2=0.75),
    ]

    result = compute_zone_shelf_distance_from_point(
        80.0, 75.0, segments, width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0, d_ref=0.5,
    )

    expected_norm = round(5.0 / math.hypot(WIDTH, HEIGHT), 6)
    assert result.shelf_distance_norm == pytest.approx(expected_norm)
    assert result.distance_px == pytest.approx(5.0)
    assert result.shelf_nearest_id == "bas"
    assert result.shelf_line_id == "bas"
    assert result.shelf_segments_count == 2
    assert result.shelf_geometry_valid is True
    assert result.shelf_visual_confirmed is True
    assert result.shelf_proximity_score == pytest.approx(
        round(math.exp(-expected_norm / 0.5), 6)
    )
    assert result.zone_layer == "commercial"
    assert result.zone_id == 0


def test_T14_geometry_and_visual_confirmation_are_independent(tmp_path) -> None:
    evidence = _evidence(tmp_path)
    unconfirmed = ShelfSegmentGeometry.model_validate(
        {
            "segment_id": "attente", "zone_layer": "commercial", "zone_id": 0,
            "x1": 0.0, "y1": 0.5, "x2": 1.0, "y2": 0.5,
            "geometry_valid": True, "visual_confirmed": False,
        }
    )
    result = compute_zone_shelf_distance_from_point(
        80.0, 80.0, [unconfirmed], width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0, d_ref=0.5,
    )
    assert result.shelf_distance_norm is None
    assert result.shelf_proximity_score is None
    assert result.shelf_segments_count == 0
    assert result.shelf_visual_confirmed is False

    confirmed = ShelfSegmentGeometry.model_validate(
        {
            "segment_id": "confirme", "zone_layer": "commercial", "zone_id": 0,
            "x1": 0.0, "y1": 0.5, "x2": 1.0, "y2": 0.5,
            "geometry_valid": True, "visual_confirmed": True,
            "visual_evidence_ref": str(evidence),
            "visual_confirmation_note": "correspondance confirme par l'auteur",
            "d_ref": 0.5,
        }
    )
    result = compute_zone_shelf_distance_from_point(
        80.0, 80.0, [confirmed], width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0,
    )
    assert result.shelf_visual_confirmed is True
    assert result.shelf_distance_norm is not None
    assert result.shelf_proximity_score is not None

    with pytest.raises(ValidationError):
        ShelfSegmentGeometry.model_validate(
            {
                "segment_id": "sans_preuve", "zone_layer": "commercial", "zone_id": 0,
                "x1": 0.0, "y1": 0.5, "x2": 1.0, "y2": 0.5,
                "geometry_valid": True, "visual_confirmed": True,
            }
        )


def test_coordinates_are_masked_until_geometry_validation() -> None:
    segment = ShelfSegmentGeometry.model_validate(
        {
            "segment_id": "brouillon", "zone_layer": "commercial", "zone_id": 0,
            "x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.2,
        }
    )
    assert segment.coordinates == {"x1": None, "y1": None, "x2": None, "y2": None}
    assert segment.publishable is False
    with pytest.raises(ValueError):
        segment.coordinates_px(WIDTH, HEIGHT)


def test_validation_rejects_out_of_range_and_duplicate_segments(tmp_path) -> None:
    evidence = _evidence(tmp_path)
    payload: dict[str, object] = {
        "version": 1,
        "video_width": WIDTH,
        "video_height": HEIGHT,
        "source_image": str(evidence),
        "segments": [
            {
                "segment_id": "hors_cadre", "zone_layer": "commercial", "zone_id": 0,
                "x1": -0.1, "y1": 0.2, "x2": 1.2, "y2": 0.2,
                "geometry_valid": True,
            }
        ],
    }
    with pytest.raises(GeometryValidationError):
        load_shelf_segment_set(
            _write_config(tmp_path, payload), width=WIDTH, height=HEIGHT
        )

    duplicate = {
        **payload,
        "segments": [
            {
                "segment_id": "dup", "zone_layer": "commercial", "zone_id": 0,
                "x1": 0.0, "y1": 0.2, "x2": 1.0, "y2": 0.2, "geometry_valid": True,
            },
            {
                "segment_id": "dup", "zone_layer": "commercial", "zone_id": 0,
                "x1": 0.0, "y1": 0.8, "x2": 1.0, "y2": 0.8, "geometry_valid": True,
            },
        ],
    }
    with pytest.raises(GeometryValidationError):
        load_shelf_segment_set(
            _write_config(tmp_path, duplicate, name="dup.json"),
            width=WIDTH, height=HEIGHT,
        )


def _write_config(tmp_path: Path, payload: dict, *, name: str = "segments.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_resolution_mismatch_is_rejected(tmp_path) -> None:
    evidence = _evidence(tmp_path)
    payload = {
        "version": 1,
        "video_width": 640,
        "video_height": 360,
        "source_image": str(evidence),
        "segments": [],
    }
    with pytest.raises(GeometryValidationError, match="resolution|résolution"):
        load_shelf_segment_set(
            _write_config(tmp_path, payload, name="bad_resolution.json"),
            width=WIDTH, height=HEIGHT,
        )


def test_tie_break_is_deterministic_regardless_of_input_order() -> None:
    first = _segment("b", x1=0.0, y1=0.2, x2=1.0, y2=0.2)
    second = _segment("a", x1=0.0, y1=0.8, x2=1.0, y2=0.8)

    for segments in ([first, second], [second, first]):
        result = compute_zone_shelf_distance_from_point(
            80.0, 50.0, segments, width=WIDTH, height=HEIGHT,
            zone_layer="commercial", zone_id=0,
        )
        assert result.shelf_nearest_id == "a"


def test_projection_is_bounded_for_normalized_segments() -> None:
    segment = _segment("segment", x1=0.0, y1=0.5, x2=0.5, y2=0.5)

    distance, projection = project_to_normalized_segment(
        150.0, 90.0, segment, width=WIDTH, height=HEIGHT
    )

    assert projection == pytest.approx(1.0)
    assert distance == pytest.approx(math.hypot(70.0, 40.0))


def test_normalization_uses_image_diagonal_and_never_meters() -> None:
    segment = _segment("segment", x1=0.0, y1=0.2, x2=1.0, y2=0.2)
    result = compute_zone_shelf_distance(
        (70.0, 10.0, 90.0, 90.0), [segment], width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0,
    )
    assert result.distance_px == pytest.approx(70.0)
    assert result.shelf_distance_norm == pytest.approx(70.0 / math.hypot(WIDTH, HEIGHT))
    assert result.distance_unit == "pixels"
    assert not hasattr(result, "distance_m")


def test_score_requires_explicit_d_ref() -> None:
    segment = _segment("segment", x1=0.0, y1=0.2, x2=1.0, y2=0.2)
    result = compute_zone_shelf_distance_from_point(
        80.0, 90.0, [segment], width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0,
    )
    assert result.shelf_distance_norm is not None
    assert result.shelf_proximity_score is None


def test_multi_zone_isolation() -> None:
    segments = [
        _segment("zone0", zone_id=0, x1=0.0, y1=0.2, x2=1.0, y2=0.2),
        _segment("zone1", zone_id=1, x1=0.0, y1=0.9, x2=1.0, y2=0.9),
    ]
    result = compute_zone_shelf_distance_from_point(
        80.0, 95.0, segments, width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0, d_ref=0.5,
    )
    assert result.shelf_nearest_id == "zone0"
    assert result.distance_px == pytest.approx(75.0)


def test_layer_isolation() -> None:
    segments = [
        _segment("commercial", layer="commercial", zone_id=0,
                 x1=0.0, y1=0.2, x2=1.0, y2=0.2),
        _segment("functional", layer="functional", zone_id=0,
                 x1=0.0, y1=0.9, x2=1.0, y2=0.9),
    ]
    result = compute_zone_shelf_distance_from_point(
        80.0, 95.0, segments, width=WIDTH, height=HEIGHT,
        zone_layer="commercial", zone_id=0,
    )
    assert result.shelf_nearest_id == "commercial"


def test_streaming_sink_uses_the_same_pure_geometry(tmp_path) -> None:
    """Le sink streaming réutilise ``Detection.foot`` et la géométrie pure."""
    from shopsight.perception import Detection

    segment = _segment("segment", x1=0.0, y1=0.5, x2=1.0, y2=0.5)
    detections = [Detection(0, 0.0, 7, (70.0, 20.0, 90.0, 90.0), 0.9)]

    outputs = []
    for detection in detections:
        x, y = detection.foot
        outputs.append(
            compute_zone_shelf_distance_from_point(
                x, y, [segment], width=WIDTH, height=HEIGHT,
                zone_layer="commercial", zone_id=0, d_ref=0.5,
            )
        )

    assert outputs[0].point_x == pytest.approx(80.0)
    assert outputs[0].point_y == pytest.approx(90.0)
    assert outputs[0].shelf_distance_norm == pytest.approx(
        round(40.0 / math.hypot(WIDTH, HEIGHT), 6)
    )


def test_relative_config_path_keeps_a_usable_evidence_reference(
    tmp_path: Path, monkeypatch
) -> None:
    """Un chemin de preuve relatif ne doit pas être préfixé deux fois au rechargement."""
    from shopsight.shelf_segment_annotation import (
        build_segment_entry,
        save_segment_set,
    )

    monkeypatch.chdir(tmp_path)
    frame = np.full((100, 160, 3), 40, dtype=np.uint8)
    relative = Path("segments.json")
    entry = build_segment_entry(
        "a",
        zone_layer="commercial",
        zone_id=0,
        points=[(10, 50), (150, 50)],
        width=160,
        height=100,
        evidence_path=relative.with_name("segments_evidence.png"),
    )
    entry["visual_confirmed"] = True
    entry["visual_confirmation_note"] = "fixture de test"
    save_segment_set(relative, frame, [entry], source_image="source.png")

    loaded = load_shelf_segment_set(relative, width=160, height=100)
    assert loaded.segments[0].visual_confirmed is True
    assert Path(loaded.segments[0].visual_evidence_ref).is_file()
    assert loaded.source_image == str(tmp_path / "source.png")


def test_segment_set_helper_filters_by_zone_and_publication() -> None:
    segment_set = ShelfSegmentSet.model_validate(
        {
            "video_width": WIDTH,
            "video_height": HEIGHT,
            "segments": [
                _segment("ok", zone_id=0, x1=0, y1=0.2, x2=1, y2=0.2).model_dump(),
                _segment("attente", zone_id=0, confirmed=False,
                         x1=0, y1=0.4, x2=1, y2=0.4).model_dump(),
                _segment("autre", zone_id=1, x1=0, y1=0.6, x2=1, y2=0.6).model_dump(),
            ],
        }
    )
    published = segment_set.for_zone("commercial", 0)
    assert [segment.segment_id for segment in published] == ["ok"]
    all_zone_segments = segment_set.for_zone("commercial", 0, publishable_only=False)
    assert [segment.segment_id for segment in all_zone_segments] == ["ok", "attente"]
