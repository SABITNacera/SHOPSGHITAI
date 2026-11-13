"""Affectation des points de pied aux zones, couche par couche.

Chaque couche est resolue independamment : un point peut appartenir a une zone
fonctionnelle et a une zone commerciale differentes, sans conflit de priorite
inter-couches. L'hysteresis conserve la zone precedente tant que le point reste
dans le polygone dilate, ce qui evite le clignotement aux frontieres.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from shopsight.zones import LAYERS, Layer, ZoneSet


@dataclass(frozen=True)
class Observation:
    """Position d'un track dans une frame, avec sa zone par couche."""

    frame_idx: int
    ts: float
    track_id: int
    x: float
    y: float
    functional_zone_id: int | None
    commercial_zone_id: int | None

    def zone_for(self, layer: Layer) -> int | None:
        return self.functional_zone_id if layer == "functional" else self.commercial_zone_id


def assign_zones(
    frames: Iterable[tuple[int, float, list[tuple[int, float, float]]]],
    zone_set: ZoneSet,
    hysteresis_px: float = 0.0,
) -> list[Observation]:
    """Associe une zone (par couche) a chaque point de pied.

    ``frames`` fournit ``(frame_idx, ts, [(track_id, x, y), ...])`` dans l'ordre
    chronologique. L'hysteresis conserve la zone precedente tant que le point
    reste dans le polygone dilate.
    """
    previous: dict[int, dict[str, int | None]] = defaultdict(
        lambda: {"functional": None, "commercial": None}
    )
    observations: list[Observation] = []

    for frame_idx, ts, points in frames:
        for track_id, x, y in points:
            resolved: dict[str, int | None] = {}
            for layer in LAYERS:
                resolved[layer] = zone_set.resolve(
                    x,
                    y,
                    layer,
                    previous_id=previous[track_id][layer],
                    hysteresis_px=hysteresis_px,
                )
            previous[track_id] = resolved
            observations.append(
                Observation(
                    frame_idx=frame_idx,
                    ts=ts,
                    track_id=track_id,
                    x=x,
                    y=y,
                    functional_zone_id=resolved["functional"],
                    commercial_zone_id=resolved["commercial"],
                )
            )
    return observations
