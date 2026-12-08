"""Chemin parcouru par track, en pixels et — seulement si calibre — en metres.

Le produit ne dispose pas de calibration metrique par defaut. Ce module separe
donc strictement :

- ``distance_px`` : toujours produit, en pixels ;
- ``distance_m`` : produit uniquement quand ``pixels_per_meter`` est fourni.

Un pas plus petit que ``min_step_px`` est considere comme du bruit de detection.
Un pas plus grand que ``max_step_bbox_heights`` hauteurs de boite est considere
comme un recollage d'identifiant et n'est pas additionne. Ces garde-fous sont
des heuristiques explicites, pas une mesure de qualite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrackPoint:
    """Position de suivi et hauteur de boite dans une frame.

    ``x``/``y`` portent le point utilise par le tracking (centre de la boite),
    tandis que ``foot_x``/``foot_y`` conservent le point de pied lorsqu'une
    mesure au sol (proximite d'etagere) doit rester au bas de la boite.
    """

    frame_idx: int
    track_id: int
    x: float
    y: float
    bbox_height: float
    foot_x: float | None = None
    foot_y: float | None = None

    @property
    def shelf_position(self) -> tuple[float, float]:
        """Point a utiliser pour une distance au sol (pied si disponible)."""
        return (
            self.foot_x if self.foot_x is not None else self.x,
            self.foot_y if self.foot_y is not None else self.y,
        )


@dataclass(frozen=True)
class TrackDistance:
    """Distance estimee pour un track et compteurs de rejets."""

    track_id: int
    n_points: int
    distance_px: float
    n_steps: int
    n_noise_ignored: int
    n_jumps_ignored: int
    n_gaps_skipped: int
    pixels_per_meter: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.pixels_per_meter is not None

    def to_dict(self) -> dict[str, Any]:
        """Ligne de table ; ``distance_m`` n'existe que si calibre."""
        row: dict[str, Any] = {
            "track_id": self.track_id,
            "n_points": self.n_points,
            "distance_px": round(self.distance_px, 6),
            "calibrated": self.calibrated,
            "pixels_per_meter": self.pixels_per_meter,
            "n_steps": self.n_steps,
            "n_noise_ignored": self.n_noise_ignored,
            "n_jumps_ignored": self.n_jumps_ignored,
            "n_gaps_skipped": self.n_gaps_skipped,
        }
        if self.pixels_per_meter is not None:
            row["distance_m"] = round(self.distance_px / self.pixels_per_meter, 6)
        return row


def track_distances(
    points: list[TrackPoint],
    min_step_px: float = 2.0,
    max_step_bbox_heights: float = 2.0,
    max_frame_gap: int = 1,
    pixels_per_meter: float | None = None,
) -> list[TrackDistance]:
    """Estime le chemin parcouru par chaque track, sans inventer de metres.

    Seuls les pas entre deux observations suffisamment proches
    (``0 < delta_frames <= max_frame_gap``) sont candidats. Un trou plus long
    est ignore : on ne relie pas deux positions separees par une absence.
    """
    if min_step_px < 0.0:
        raise ValueError(f"min_step_px invalide : {min_step_px}")
    if max_step_bbox_heights <= 0.0:
        raise ValueError(
            f"max_step_bbox_heights invalide : {max_step_bbox_heights}"
        )
    if max_frame_gap < 1:
        raise ValueError(f"max_frame_gap invalide : {max_frame_gap}")
    if pixels_per_meter is not None and pixels_per_meter <= 0.0:
        raise ValueError(f"pixels_per_meter invalide : {pixels_per_meter}")

    by_track: dict[int, list[TrackPoint]] = {}
    for point in points:
        by_track.setdefault(point.track_id, []).append(point)

    results: list[TrackDistance] = []
    for track_id in sorted(by_track):
        items = sorted(by_track[track_id], key=lambda item: item.frame_idx)
        total_px = 0.0
        n_steps = 0
        n_noise = 0
        n_jumps = 0
        n_gaps = 0
        previous: TrackPoint | None = None
        for point in items:
            if previous is not None:
                gap = point.frame_idx - previous.frame_idx
                if gap <= 0:
                    previous = point
                    continue
                if gap > max_frame_gap:
                    n_gaps += 1
                else:
                    step = math.hypot(point.x - previous.x, point.y - previous.y)
                    height = max(previous.bbox_height, point.bbox_height, 1.0)
                    if step < min_step_px:
                        n_noise += 1
                    elif step > max_step_bbox_heights * height:
                        n_jumps += 1
                    else:
                        total_px += step
                        n_steps += 1
            previous = point

        results.append(
            TrackDistance(
                track_id=track_id,
                n_points=len(items),
                distance_px=total_px,
                n_steps=n_steps,
                n_noise_ignored=n_noise,
                n_jumps_ignored=n_jumps,
                n_gaps_skipped=n_gaps,
                pixels_per_meter=pixels_per_meter,
            )
        )
    return results
