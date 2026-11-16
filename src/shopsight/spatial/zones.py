"""Affectation des points de pied aux zones, couche par couche.

Chaque couche est resolue independamment : un point peut appartenir a une zone
fonctionnelle et a une zone commerciale differentes, sans conflit de priorite
inter-couches. Deux garde-fous evitent les visites fantomes aux frontieres :

- une hysteresis **geometrique** conserve la zone precedente tant que le point
  reste dans le polygone dilate ;
- une hysteresis **temporelle** exige plusieurs observations consecutives avant
  de confirmer une entree ou une sortie. Un point qui oscille au bord d'un
  polygone ne cree donc ni nouvelle visite ni revisite.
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


@dataclass
class _ZoneState:
    """Etat temporel d'un track dans une couche.

    ``stable`` est la zone publiee. ``pending`` compte les observations
    consecutives vers une autre zone ; ``outside`` compte les observations
    consecutives hors zone.
    """

    stable: int | None = None
    pending: int | None = None
    pending_frames: int = 0
    outside_frames: int = 0

    def update(self, observed: int | None, enter_frames: int, exit_frames: int) -> int | None:
        if observed is None:
            if self.stable is None:
                self.pending = None
                self.pending_frames = 0
                self.outside_frames = 0
                return None
            self.outside_frames += 1
            if self.outside_frames >= exit_frames:
                self.stable = None
                self.pending = None
                self.pending_frames = 0
                self.outside_frames = 0
            return self.stable

        self.outside_frames = 0
        if observed == self.stable:
            self.pending = None
            self.pending_frames = 0
            return self.stable

        if observed == self.pending:
            self.pending_frames += 1
        else:
            self.pending = observed
            self.pending_frames = 1
        if self.pending_frames >= enter_frames:
            self.stable = observed
            self.pending = None
            self.pending_frames = 0
        return self.stable


def assign_zones(
    frames: Iterable[tuple[int, float, list[tuple[int, float, float]]]],
    zone_set: ZoneSet,
    hysteresis_px: float = 0.0,
    enter_frames: int = 1,
    exit_frames: int = 1,
) -> list[Observation]:
    """Associe une zone (par couche) a chaque point de pied.

    ``frames`` fournit ``(frame_idx, ts, [(track_id, x, y), ...])`` dans l'ordre
    chronologique. L'hysteresis geometrique conserve la zone precedente tant que
    le point reste dans le polygone dilate ; l'hysteresis temporelle exige
    ``enter_frames`` observations consecutives pour confirmer une entree et
    ``exit_frames`` pour confirmer une sortie.

    Les observations produites decrivent l'etat **stable** : les premieres
    frames d'une entree non confirmee restent hors zone. Cela garantit que la
    somme des durees par zone ne depasse jamais la duree du track.
    """
    if enter_frames < 1:
        raise ValueError(f"enter_frames invalide : {enter_frames}")
    if exit_frames < 1:
        raise ValueError(f"exit_frames invalide : {exit_frames}")
    if hysteresis_px < 0.0:
        raise ValueError(f"hysteresis_px invalide : {hysteresis_px}")

    states: dict[int, dict[str, _ZoneState]] = defaultdict(
        lambda: {layer: _ZoneState() for layer in LAYERS}
    )
    observations: list[Observation] = []

    for frame_idx, ts, points in frames:
        for track_id, x, y in points:
            resolved: dict[str, int | None] = {}
            for layer in LAYERS:
                state = states[track_id][layer]
                observed = zone_set.resolve(
                    x,
                    y,
                    layer,
                    previous_id=state.stable,
                    hysteresis_px=hysteresis_px,
                )
                resolved[layer] = state.update(observed, enter_frames, exit_frames)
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
