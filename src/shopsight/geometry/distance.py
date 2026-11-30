"""Calcul pur de la distance au trait d'étagère, partagé par batch et streaming.

Unité : pixels. La distance normalisée est toujours ``distance_px / diagonale``
et n'est jamais présentée comme une distance en mètres. Aucune fonction de ce
module ne calcule de score avec une géométrie non validée.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from shopsight.geometry.shelf_line import ShelfLineGeometry
from shopsight.geometry.shelf_segments import ShelfSegmentGeometry
from shopsight.geometry.validation import GeometryValidationError


@dataclass(frozen=True)
class ShelfDistanceResult:
    """Résultat d'une observation : champs demandés et détails de calcul."""

    shelf_distance_norm: float | None
    shelf_proximity_score: float | None
    shelf_geometry_valid: bool
    shelf_line_id: str | None
    distance_px: float | None = None
    projection_t: float | None = None
    point_x: float | None = None
    point_y: float | None = None
    distance_unit: str = "pixels"
    # Champs multi-segments (valeurs par défaut : compatibilité ascendante).
    shelf_nearest_id: str | None = None
    shelf_segments_count: int = 0
    shelf_visual_confirmed: bool = False
    zone_layer: str | None = None
    zone_id: int | None = None


def bottom_center(bbox: Sequence[float]) -> tuple[float, float]:
    """Position client : milieu de l'arête basse de ``(x1, y1, x2, y2)``."""
    if len(bbox) != 4:
        raise GeometryValidationError("bbox invalide : quatre coordonnées requises")
    values = tuple(float(value) for value in bbox)
    if not all(math.isfinite(value) for value in values):
        raise GeometryValidationError("bbox invalide : coordonnées finies requises")
    x1, y1, x2, y2 = values
    if x2 < x1 or y2 < y1:
        raise GeometryValidationError("bbox invalide : x2/y2 doivent être >= x1/y1")
    return (x1 + x2) / 2.0, y2


def _projection(
    x: float,
    y: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float]:
    """Projection bornée et distance euclidienne, sans effet de bord."""
    vx = x2 - x1
    vy = y2 - y1
    denominator = vx * vx + vy * vy
    if denominator <= 0.0:
        raise GeometryValidationError("segment dégénéré")
    raw_t = ((x - x1) * vx + (y - y1) * vy) / denominator
    projection = min(1.0, max(0.0, raw_t))
    nearest_x = x1 + projection * vx
    nearest_y = y1 + projection * vy
    return math.hypot(x - nearest_x, y - nearest_y), projection


def project_to_segment(
    x: float,
    y: float,
    geometry: ShelfLineGeometry,
) -> tuple[float, float]:
    """Distance euclidienne au segment et paramètre de projection borné dans [0, 1]."""
    if not geometry.validated:
        raise GeometryValidationError("géométrie non validée : projection interdite")
    coordinates = (geometry.x1, geometry.y1, geometry.x2, geometry.y2)
    if any(value is None for value in coordinates):
        raise GeometryValidationError("géométrie validée incomplète")
    return _projection(x, y, *(float(value) for value in coordinates))


def project_to_normalized_segment(
    x: float,
    y: float,
    segment: ShelfSegmentGeometry,
    *,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Projection sur un segment normalisé, converti dans le plan image."""
    if not segment.geometry_valid:
        raise GeometryValidationError("segment non validé géométriquement : projection interdite")
    pixels = segment.coordinates_px(width, height)
    return _projection(
        x, y, pixels["x1"], pixels["y1"], pixels["x2"], pixels["y2"]
    )


def normalized_distance(distance_px: float, width: int, height: int) -> float:
    """Distance normalisée par la diagonale de l'image (jamais des mètres)."""
    if not math.isfinite(distance_px) or distance_px < 0.0:
        raise GeometryValidationError("distance_px invalide")
    if width <= 0 or height <= 0:
        raise GeometryValidationError(f"dimensions d'image invalides : {width}x{height}")
    return distance_px / math.hypot(width, height)


def shelf_proximity_vd(distance_norm: float | None, d_ref: float | None) -> float | None:
    """Score de proximité ``exp(-d/d_ref)``, seulement si ``d_ref`` est explicite.

    Ce score est une préparation de l'indicateur ``v_D`` : il n'est pas injecté
    dans la composante DST/M3 historique, qui reste calculée au centroïde de zone.
    """
    if distance_norm is None or d_ref is None:
        return None
    if not math.isfinite(distance_norm) or distance_norm < 0.0:
        return None
    if not math.isfinite(d_ref) or d_ref <= 0.0:
        return None
    return math.exp(-distance_norm / d_ref)


def compute_shelf_distance_from_point(
    x: float,
    y: float,
    geometry: ShelfLineGeometry,
    *,
    width: int,
    height: int,
    d_ref: float | None = None,
) -> ShelfDistanceResult:
    """Calcule une observation à partir d'un pied déjà obtenu (batch ou streaming)."""
    if not geometry.validated:
        return ShelfDistanceResult(
            shelf_distance_norm=None,
            shelf_proximity_score=None,
            shelf_geometry_valid=False,
            shelf_line_id=geometry.line_id,
            point_x=x,
            point_y=y,
        )

    distance_px, projection = project_to_segment(x, y, geometry)
    distance_norm = normalized_distance(distance_px, width, height)
    effective_d_ref = d_ref if d_ref is not None else geometry.d_ref
    score = shelf_proximity_vd(distance_norm, effective_d_ref)
    return ShelfDistanceResult(
        shelf_distance_norm=round(distance_norm, 6),
        shelf_proximity_score=round(score, 6) if score is not None else None,
        shelf_geometry_valid=True,
        shelf_line_id=geometry.line_id,
        distance_px=round(distance_px, 6),
        projection_t=round(projection, 6),
        point_x=x,
        point_y=y,
    )


def compute_shelf_distance(
    bbox: Sequence[float],
    geometry: ShelfLineGeometry,
    *,
    width: int,
    height: int,
    d_ref: float | None = None,
) -> ShelfDistanceResult:
    """Calcule une observation à partir de la boîte englobante."""
    x, y = bottom_center(bbox)
    return compute_shelf_distance_from_point(
        x, y, geometry, width=width, height=height, d_ref=d_ref
    )


def compute_zone_shelf_distance_from_point(
    x: float,
    y: float,
    segments: Sequence[ShelfSegmentGeometry],
    *,
    width: int,
    height: int,
    zone_layer: str,
    zone_id: int | None,
    d_ref: float | None = None,
) -> ShelfDistanceResult:
    """Distance minimale aux segments publiables d'une seule zone.

    Un segment n'est retenu que s'il a été validé géométriquement **et**
    confirmé visuellement. En l'absence d'un tel segment, tous les champs
    numériques restent nuls. Le départage en cas d'égalité est déterministe :
    identifiant de segment le plus petit lexicographiquement.
    """
    usable = [
        segment
        for segment in segments
        if segment.publishable
        and segment.zone_layer == zone_layer
        and segment.zone_id == zone_id
    ]
    if not usable or zone_id is None:
        return ShelfDistanceResult(
            shelf_distance_norm=None,
            shelf_proximity_score=None,
            shelf_geometry_valid=False,
            shelf_line_id=None,
            point_x=x,
            point_y=y,
            shelf_segments_count=0,
            zone_layer=zone_layer,
            zone_id=zone_id,
        )

    candidates: list[tuple[float, float, float, str, ShelfSegmentGeometry]] = []
    for segment in usable:
        distance_px, projection = project_to_normalized_segment(
            x, y, segment, width=width, height=height
        )
        candidates.append(
            (normalized_distance(distance_px, width, height), distance_px, projection, segment.segment_id, segment)
        )

    distance_norm, distance_px, projection, nearest_id, nearest = min(
        candidates, key=lambda item: (item[0], item[3])
    )
    effective_d_ref = d_ref if d_ref is not None else nearest.d_ref
    score = shelf_proximity_vd(distance_norm, effective_d_ref)
    return ShelfDistanceResult(
        shelf_distance_norm=round(distance_norm, 6),
        shelf_proximity_score=round(score, 6) if score is not None else None,
        shelf_geometry_valid=True,
        shelf_line_id=nearest_id,
        distance_px=round(distance_px, 6),
        projection_t=round(projection, 6),
        point_x=x,
        point_y=y,
        shelf_nearest_id=nearest_id,
        shelf_segments_count=len(usable),
        shelf_visual_confirmed=True,
        zone_layer=zone_layer,
        zone_id=zone_id,
    )


def compute_zone_shelf_distance(
    bbox: Sequence[float],
    segments: Sequence[ShelfSegmentGeometry],
    *,
    width: int,
    height: int,
    zone_layer: str,
    zone_id: int | None,
    d_ref: float | None = None,
) -> ShelfDistanceResult:
    """Calcule la distance par zone à partir d'une boîte englobante."""
    x, y = bottom_center(bbox)
    return compute_zone_shelf_distance_from_point(
        x, y, segments, width=width, height=height,
        zone_layer=zone_layer, zone_id=zone_id, d_ref=d_ref,
    )
