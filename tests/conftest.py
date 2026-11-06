"""Fixtures partagees : zones synthetiques et observations."""

from __future__ import annotations

import pytest

from shopsight.spatial import Observation
from shopsight.zones import ZoneSet

ZONES_PAYLOAD = {
    "version": 2,
    "video_width": 100,
    "video_height": 100,
    "source": "fixture",
    "zones": [
        {
            "zone_id": 0,
            "name": "gauche",
            "layer": "functional",
            "category": "test",
            "polygon": [[0, 0], [40, 0], [40, 100], [0, 100]],
            "priority": 0,
        },
        {
            "zone_id": 1,
            "name": "droite",
            "layer": "functional",
            "category": "test",
            "polygon": [[60, 0], [100, 0], [100, 100], [60, 100]],
            "priority": 10,
        },
        {
            "zone_id": 0,
            "name": "commercial_gauche",
            "layer": "commercial",
            "category": "test",
            "polygon": [[0, 0], [50, 0], [50, 100], [0, 100]],
            "priority": 0,
        },
        {
            "zone_id": 1,
            "name": "commercial_droite",
            "layer": "commercial",
            "category": "test",
            "polygon": [[50, 0], [100, 0], [100, 100], [50, 100]],
            "priority": 0,
        },
    ],
}


@pytest.fixture
def zone_set() -> ZoneSet:
    return ZoneSet.model_validate(ZONES_PAYLOAD)


@pytest.fixture
def observations() -> list[Observation]:
    """Un track qui reste 4 frames a gauche, sort 2 frames, revient 2 frames."""
    items: list[Observation] = []
    for frame in range(4):
        items.append(
            Observation(
                frame_idx=frame, ts=frame / 10.0, track_id=1, x=10.0, y=50.0,
                functional_zone_id=0, commercial_zone_id=0,
            )
        )
    for frame in range(4, 6):
        items.append(
            Observation(
                frame_idx=frame, ts=frame / 10.0, track_id=1, x=50.0, y=50.0,
                functional_zone_id=None, commercial_zone_id=None,
            )
        )
    for frame in range(6, 8):
        items.append(
            Observation(
                frame_idx=frame, ts=frame / 10.0, track_id=1, x=90.0, y=50.0,
                functional_zone_id=1, commercial_zone_id=1,
            )
        )
    return items
