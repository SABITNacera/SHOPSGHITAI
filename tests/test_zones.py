"""Tests de la geometrie des zones et de la resolution avec hysteresis."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from shopsight.zones import Zone, ZoneSet, polygon_area


def test_polygon_area_square() -> None:
    assert polygon_area([(0, 0), (10, 0), (10, 10), (0, 10)]) == pytest.approx(100.0)


def test_zone_area_and_centroid() -> None:
    zone = Zone(
        zone_id=0,
        name="carre",
        layer="functional",
        polygon=[(0, 0), (20, 0), (20, 20), (0, 20)],
    )
    assert zone.area == pytest.approx(400.0)
    assert zone.centroid == pytest.approx((10.0, 10.0))
    assert zone.radius == pytest.approx((400.0 / 3.141592653589793) ** 0.5)


def test_contains_point() -> None:
    zone = Zone(
        zone_id=0, name="carre", layer="functional",
        polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
    )
    assert zone.contains(5, 5)
    assert not zone.contains(15, 5)
    assert zone.contains(11, 5, hysteresis_px=2)


def test_resolve_picks_zone(zone_set: ZoneSet) -> None:
    assert zone_set.resolve(10, 50, "functional") == 0
    assert zone_set.resolve(90, 50, "functional") == 1
    assert zone_set.resolve(50, 50, "functional") is None


def test_resolve_priority_then_smallest_area() -> None:
    zone_set = ZoneSet.model_validate(
        {
            "video_width": 100,
            "video_height": 100,
            "zones": [
                {"zone_id": 0, "name": "grand", "layer": "functional", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]], "priority": 0},
                {"zone_id": 1, "name": "petit", "layer": "functional", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]], "priority": 0},
                {"zone_id": 2, "name": "prioritaire", "layer": "functional", "polygon": [[0, 0], [20, 0], [20, 20], [0, 20]], "priority": 5},
                {"zone_id": 0, "name": "c", "layer": "commercial", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]},
            ],
        }
    )
    assert zone_set.resolve(5, 5, "functional") == 2
    assert zone_set.resolve(50, 50, "functional") == 0


def test_hysteresis_keeps_previous_zone(zone_set: ZoneSet) -> None:
    # point juste hors de la zone 0 (x=41) mais dans la tolerance de 2 px
    assert zone_set.resolve(41, 50, "functional", previous_id=0, hysteresis_px=2) == 0
    # sans hysteresis, il sort
    assert zone_set.resolve(41, 50, "functional", previous_id=0, hysteresis_px=0) is None


def test_duplicate_zone_id_rejected() -> None:
    with pytest.raises(ValidationError):
        ZoneSet.model_validate(
            {
                "video_width": 100,
                "video_height": 100,
                "zones": [
                    {"zone_id": 0, "name": "a", "layer": "functional", "polygon": [[0, 0], [10, 0], [10, 10]]},
                    {"zone_id": 0, "name": "b", "layer": "functional", "polygon": [[20, 0], [30, 0], [30, 10]]},
                    {"zone_id": 0, "name": "c", "layer": "commercial", "polygon": [[0, 0], [10, 0], [10, 10]]},
                ],
            }
        )


def test_zone_out_of_bounds_rejected() -> None:
    with pytest.raises(ValidationError):
        ZoneSet.model_validate(
            {
                "video_width": 100,
                "video_height": 100,
                "zones": [
                    {"zone_id": 0, "name": "a", "layer": "functional", "polygon": [[0, 0], [200, 0], [200, 10]]},
                    {"zone_id": 0, "name": "c", "layer": "commercial", "polygon": [[0, 0], [10, 0], [10, 10]]},
                ],
            }
        )


def test_missing_layer_rejected() -> None:
    with pytest.raises(ValidationError):
        ZoneSet.model_validate(
            {
                "video_width": 100,
                "video_height": 100,
                "zones": [
                    {"zone_id": 0, "name": "a", "layer": "functional", "polygon": [[0, 0], [10, 0], [10, 10]]},
                ],
            }
        )


def test_degenerate_polygon_rejected() -> None:
    with pytest.raises(ValidationError):
        Zone(zone_id=0, name="plat", layer="functional", polygon=[(0, 0), (10, 0), (20, 0)])
