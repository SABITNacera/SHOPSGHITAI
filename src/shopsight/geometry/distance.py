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


def closest_point_on_axis_aligned_rect(
    x: float, y: float, bbox: Sequence[float]
) -> tuple[float, float]:
    """Point du rectangle axis-aligne le plus proche d'un point donne."""
    if len(bbox) != 4:
        raise GeometryValidationError("bbox invalide : quatre coordonnees requises")
    x1, y1, x2, y2 = (float(value) for value in bbox)
    values = (x, y, x1, y1, x2, y2)
    if not all(math.isfinite(value) for value in values):
        raise GeometryValidationError("coordonnees non finies")
    if x2 < x1 or y2 < y1:
        raise GeometryValidationError("bbox invalide : x2/y2 doivent etre >= x1/y1")
    return min(max(float(x), x1), x2), min(max(float(y), y1), y2)


def _distance_point_to_rect(
    x: float, y: float, rect: tuple[float, float, float, float]
) -> tuple[float, tuple[float, float]]:
    px, py = closest_point_on_axis_aligned_rect(x, y, rect)
    return math.hypot(x - px, y - py), (px, py)


def _point_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, tuple[float, float]]:
    distance, t = _projection(px, py, ax, ay, bx, by)
    return distance, (ax + t * (bx - ax), ay + t * (by - ay))


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (
        min(ax, bx) - 1e-9 <= cx <= max(ax, bx) + 1e-9
        and min(ay, by) - 1e-9 <= cy <= max(ay, by) + 1e-9
    )


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    o1 = _orient(*a1, *a2, *b1)
    o2 = _orient(*a1, *a2, *b2)
    o3 = _orient(*b1, *b2, *a1)
    o4 = _orient(*b1, *b2, *a2)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    eps = 1e-9
    if abs(o1) <= eps and _on_segment(*a1, *a2, *b1):
        return True
    if abs(o2) <= eps and _on_segment(*a1, *a2, *b2):
        return True
    if abs(o3) <= eps and _on_segment(*b1, *b2, *a1):
        return True
    return bool(abs(o4) <= eps and _on_segment(*b1, *b2, *a2))


def distance_bbox_to_segment(
    bbox: Sequence[float],
    segment: ShelfSegmentGeometry,
    *,
    width: int,
    height: int,
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """Distance minimale entre une bbox personne et un segment rayonnage.

    Retourne (distance_px, point_sur_bbox, point_sur_segment).
    Le point bbox est le point du rectangle le plus proche du segment.
    Diagnostic pixel uniquement, pas une distance terrain.
    """
    if not segment.geometry_valid:
        raise GeometryValidationError(
            "segment non valide geometriquement : distance bbox interdite"
        )
    if len(bbox) != 4:
        raise GeometryValidationError("bbox invalide : quatre coordonnees requises")
    rect = tuple(float(v) for v in bbox)
    if not all(math.isfinite(v) for v in rect):
        raise GeometryValidationError("bbox invalide : coordonnees finies requises")
    x1, y1, x2, y2 = rect
    if x2 < x1 or y2 < y1:
        raise GeometryValidationError("bbox invalide : x2/y2 doivent etre >= x1/y1")
    if width <= 0 or height <= 0:
        raise GeometryValidationError(f"dimensions d image invalides : {width}x{height}")

    pixels = segment.coordinates_px(width, height)
    ax, ay, bx, by = pixels["x1"], pixels["y1"], pixels["x2"], pixels["y2"]
    seg_a, seg_b = (ax, ay), (bx, by)

    for sx, sy in (seg_a, seg_b):
        if x1 <= sx <= x2 and y1 <= sy <= y2:
            return 0.0, (sx, sy), (sx, sy)

    rect_edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for edge in rect_edges:
        if _segments_intersect(seg_a, seg_b, edge[0], edge[1]):
            mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
            rp = (min(max(mx, x1), x2), min(max(my, y1), y2))
            _d, sp = _point_segment_distance(rp[0], rp[1], ax, ay, bx, by)
            return 0.0, rp, sp

    best: tuple[float, tuple[float, float], tuple[float, float]] | None = None

    def consider(distance: float, rect_pt: tuple[float, float], seg_pt: tuple[float, float]) -> None:
        nonlocal best
        cand = (distance, rect_pt, seg_pt)
        if best is None or cand[0] < best[0] - 1e-9:
            best = cand

    for sx, sy in (seg_a, seg_b):
        dist, rp = _distance_point_to_rect(sx, sy, rect)
        consider(dist, rp, (sx, sy))
    for cx, cy in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        dist, sp = _point_segment_distance(cx, cy, ax, ay, bx, by)
        consider(dist, (cx, cy), sp)
    for (ex1, ey1), (ex2, ey2) in rect_edges:
        for sx, sy in (seg_a, seg_b):
            _dist, ep = _point_segment_distance(sx, sy, ex1, ey1, ex2, ey2)
            rp = (min(max(ep[0], x1), x2), min(max(ep[1], y1), y2))
            consider(math.hypot(sx - rp[0], sy - rp[1]), rp, (sx, sy))
        for px, py in ((ex1, ey1), (ex2, ey2)):
            dist, sp = _point_segment_distance(px, py, ax, ay, bx, by)
            consider(dist, (min(max(px, x1), x2), min(max(py, y1), y2)), sp)

    assert best is not None
    return best


@dataclass(frozen=True)
class BBoxShelfDistanceResult:
    """Distance diagnostic bbox->rayon (pixels), pas une mesure terrain."""

    distance_px: float | None
    shelf_distance_norm: float | None
    bbox_point_x: float | None
    bbox_point_y: float | None
    segment_point_x: float | None
    segment_point_y: float | None
    shelf_nearest_id: str | None
    shelf_segments_count: int
    shelf_geometry_valid: bool
    distance_unit: str = "pixels"


def compute_bbox_shelf_distance(
    bbox: Sequence[float],
    segments: Sequence[ShelfSegmentGeometry],
    *,
    width: int,
    height: int,
    publishable_only: bool = True,
) -> BBoxShelfDistanceResult:
    """Distance diagnostic entre la bbox et le segment actif le plus proche.

    Compare a tous les segments actifs (par defaut : publiables), sans filtre
    de zone. Resultat en pixels/diagonale uniquement. Ce n est pas un KPI
    terrain, pas une distance en metres, et ce n est pas injecte dans v_D.
    """
    usable = [
        segment
        for segment in segments
        if (segment.publishable if publishable_only else segment.geometry_valid)
    ]
    if not usable:
        return BBoxShelfDistanceResult(
            distance_px=None,
            shelf_distance_norm=None,
            bbox_point_x=None,
            bbox_point_y=None,
            segment_point_x=None,
            segment_point_y=None,
            shelf_nearest_id=None,
            shelf_segments_count=0,
            shelf_geometry_valid=False,
        )

    candidates = []
    for segment in usable:
        distance_px, bbox_point, seg_point = distance_bbox_to_segment(
            bbox, segment, width=width, height=height
        )
        candidates.append((distance_px, segment.segment_id, bbox_point, seg_point))
    distance_px, nearest_id, bbox_point, seg_point = min(
        candidates, key=lambda item: (item[0], item[1])
    )
    return BBoxShelfDistanceResult(
        distance_px=round(distance_px, 6),
        shelf_distance_norm=round(normalized_distance(distance_px, width, height), 6),
        bbox_point_x=round(bbox_point[0], 6),
        bbox_point_y=round(bbox_point[1], 6),
        segment_point_x=round(seg_point[0], 6),
        segment_point_y=round(seg_point[1], 6),
        shelf_nearest_id=nearest_id,
        shelf_segments_count=len(usable),
        shelf_geometry_valid=True,
    )
