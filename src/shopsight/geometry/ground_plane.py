"""Calibration du plan sol par homographie, sans valeur inventée.

Une homographie ``image -> plan sol`` convertit un point de pied en coordonnées
planaires en mètres, à condition que les points de calage soient réellement
mesurés au sol. Ce module ne fournit aucun point par défaut : sans fichier de
calibration explicite, aucune distance en mètres n'est produite.

La façade verticale d'un rayonnage n'est pas dans le plan sol. Pour une
distance cliente-rayon en mètres, il faut projeter le pied **et la base** du
rayonnage, tous deux sur le plan sol.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

Point = tuple[float, float]
ControlPoint = tuple[Point, Point]
_EPS = 1e-12
_COLLINEAR_EPS = 1e-9


def _as_point(value: Any, *, label: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} : couple [x, y] attendu")
    x, y = value
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise ValueError(f"{label} : coordonnées numériques attendues")
    if not math.isfinite(float(x)) or not math.isfinite(float(y)):
        raise ValueError(f"{label} : coordonnées non finies")
    return float(x), float(y)


def _has_collinear_triplet(points: list[Point]) -> bool:
    """Vrai si trois points sont alignés : l'homographie serait dégénérée."""
    total = len(points)
    for i in range(total):
        ax, ay = points[i]
        for j in range(i + 1, total):
            bx, by = points[j]
            for k in range(j + 1, total):
                cx, cy = points[k]
                area = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
                scale = max(
                    1.0,
                    math.hypot(bx - ax, by - ay)
                    * math.hypot(cx - ax, cy - ay),
                )
                if area / scale < _COLLINEAR_EPS:
                    return True
    return False


def compute_homography(
    image_points: list[Point], world_points: list[Point]
) -> np.ndarray:
    """Calcule ``H`` (image -> monde) par DLT à partir d'au moins 4 points.

    Les points doivent être mesurés, non coplanaires dans l'image et sans trois
    points alignés. Aucune coordonnée n'est complétée automatiquement.
    """
    if len(image_points) != len(world_points):
        raise ValueError("autant de points image que de points monde sont requis")
    if len(image_points) < 4:
        raise ValueError("au moins 4 points de calage sont requis")
    if _has_collinear_triplet(image_points):
        raise ValueError("points image alignés : homographie dégénérée")
    if _has_collinear_triplet(world_points):
        raise ValueError("points monde alignés : homographie dégénérée")

    rows: list[list[float]] = []
    for (x, y), (world_x, world_y) in zip(image_points, world_points, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, world_x * x, world_x * y, world_x])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, world_y * x, world_y * y, world_y])
    matrix = np.asarray(rows, dtype=np.float64)
    _, singular_values, vt = np.linalg.svd(matrix)
    if singular_values[-2] <= _EPS:
        raise ValueError("configuration dégénérée : homographie non estimable")
    homography = vt[-1].reshape(3, 3)
    if abs(homography[2, 2]) > _EPS:
        homography = homography / homography[2, 2]
    else:
        norm = float(np.linalg.norm(homography))
        if norm <= _EPS:
            raise ValueError("homographie nulle")
        homography = homography / norm
    if not np.all(np.isfinite(homography)):
        raise ValueError("homographie non finie")
    return homography


def apply_homography(homography: np.ndarray, point: Point) -> Point:
    """Projette un point image dans le plan sol."""
    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"homographie 3x3 attendue, reçu {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("homographie non finie")
    x, y = float(point[0]), float(point[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("point image non fini")
    vector = matrix @ np.array([x, y, 1.0], dtype=np.float64)
    denominator = float(vector[2])
    if abs(denominator) <= _EPS:
        raise ValueError("point à l'horizon : projection impossible")
    return float(vector[0] / denominator), float(vector[1] / denominator)


def planar_distance_m(homography: np.ndarray, point_a: Point, point_b: Point) -> float:
    """Distance planaire en mètres entre deux points image, via ``H``."""
    world_a = apply_homography(homography, point_a)
    world_b = apply_homography(homography, point_b)
    return math.hypot(world_b[0] - world_a[0], world_b[1] - world_a[1])


def control_point_errors_m(
    homography: np.ndarray, control_points: list[ControlPoint]
) -> list[float]:
    """Écarts de reprojection sur des points de contrôle non utilisés au calage."""
    errors: list[float] = []
    for image_point, expected in control_points:
        projected = apply_homography(homography, image_point)
        errors.append(math.hypot(projected[0] - expected[0], projected[1] - expected[1]))
    return errors


@dataclass(frozen=True)
class GroundPlaneCalibration:
    """Homographie image -> plan sol issue de points réellement mesurés."""

    homography: np.ndarray
    image_width: int
    image_height: int
    source: str = ""
    image_points: tuple[Point, ...] = ()
    world_points: tuple[Point, ...] = ()
    control_points: tuple[ControlPoint, ...] = field(default=())

    def __post_init__(self) -> None:
        matrix = np.asarray(self.homography, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"homographie 3x3 attendue, reçu {matrix.shape}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("homographie non finie")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(
                f"dimensions d'image invalides : {self.image_width}x{self.image_height}"
            )

    def to_world(self, point: Point) -> Point:
        """Coordonnées planaires en mètres d'un point image."""
        return apply_homography(self.homography, point)

    def distance_m(self, point_a: Point, point_b: Point) -> float:
        """Distance planaire en mètres entre deux points image."""
        return planar_distance_m(self.homography, point_a, point_b)


def load_ground_plane(path: str | Path) -> GroundPlaneCalibration:
    """Charge une calibration JSON stricte et recalcule l'homographie.

    Aucun point n'est inventé. Les points de contrôle sont optionnels mais
    doivent rester hors du calage pour mesurer un écart réel.
    """
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"calibration introuvable : {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON invalide : {target}") from error
    if not isinstance(payload, dict):
        raise ValueError("la calibration doit être un objet JSON")

    if payload.get("version") != 1:
        raise ValueError("version de calibration non supportée (attendu : 1)")
    if payload.get("world_unit") != "m":
        raise ValueError("unité monde non supportée (attendu : 'm')")
    width = payload.get("image_width")
    height = payload.get("image_height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("image_width/image_height doivent être des entiers positifs")
    if payload.get("source_image") is not None and not isinstance(
        payload.get("source_image"), str
    ):
        raise ValueError("source_image doit être une chaîne")

    raw_points = payload.get("points")
    if not isinstance(raw_points, list) or len(raw_points) < 4:
        raise ValueError("au moins 4 points de calage sont requis")
    image_points: list[Point] = []
    world_points: list[Point] = []
    for index, item in enumerate(raw_points):
        if not isinstance(item, dict):
            raise ValueError(f"point {index} : objet attendu")
        image_point = _as_point(item.get("image"), label=f"point {index} image")
        world_point = _as_point(item.get("world"), label=f"point {index} world")
        if not (0.0 <= image_point[0] <= width - 1 and 0.0 <= image_point[1] <= height - 1):
            raise ValueError(f"point {index} hors de l'image {width}x{height}")
        image_points.append(image_point)
        world_points.append(world_point)

    raw_controls = payload.get("control_points", [])
    if raw_controls is None:
        raw_controls = []
    if not isinstance(raw_controls, list):
        raise ValueError("control_points doit être une liste")
    control_points: list[ControlPoint] = []
    for index, item in enumerate(raw_controls):
        if not isinstance(item, dict):
            raise ValueError(f"contrôle {index} : objet attendu")
        image_point = _as_point(item.get("image"), label=f"contrôle {index} image")
        world_point = _as_point(item.get("world"), label=f"contrôle {index} world")
        if not (0.0 <= image_point[0] <= width - 1 and 0.0 <= image_point[1] <= height - 1):
            raise ValueError(f"contrôle {index} hors de l'image {width}x{height}")
        control_points.append((image_point, world_point))

    homography = compute_homography(image_points, world_points)
    return GroundPlaneCalibration(
        homography=homography,
        image_width=width,
        image_height=height,
        source=str(payload.get("source_image") or target),
        image_points=tuple(image_points),
        world_points=tuple(world_points),
        control_points=tuple(control_points),
    )
