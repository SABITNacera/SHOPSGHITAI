"""Persistance du trait d'étagère dessiné dans l'interface d'annotation.

L'interface ne saisit pas de coordonnées : elle produit deux points dans le plan
image et sauvegarde simultanément une image de preuve. Le JSON généré est
validé par ``shopsight.geometry`` avant écriture, donc aucune géométrie
non démontrée n'est produite. ``zones.json`` n'est pas modifié.

Les fonctions et la classe ``ShelfLineDraft`` sont pures (aucune fenêtre) :
elles servent autant à l'annotateur OpenCV qu'aux tests headless.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from shopsight.geometry import GeometryValidationError, validate_shelf_line

EVIDENCE_SUFFIX = "_evidence.png"
LINE_COLOR_BGR = (0, 0, 255)
ANNOTATION_TOOLS = ("polygon", "shelf", "select")
ENDPOINT_RADIUS_PX = 14.0

Point = tuple[float, float]


def evidence_path_for(shelf_line_path: str | Path) -> Path:
    """Chemin de l'image de preuve associée à un fichier de géométrie."""
    target = Path(shelf_line_path)
    return target.with_name(f"{target.stem}{EVIDENCE_SUFFIX}")


def validate_drawing_points(
    points: Sequence[Sequence[float]],
    *,
    width: int,
    height: int,
) -> None:
    """Vérifie un segment dessiné avant toute écriture ou affichage de validité.

    Contrôle purement géométrique : la preuve visuelle est vérifiée séparément
    par ``validate_shelf_line()`` au moment de la sauvegarde.
    """
    if width <= 0 or height <= 0:
        raise GeometryValidationError(f"dimensions d'image invalides : {width}x{height}")
    drawn = [tuple(point) for point in points]
    if len(drawn) != 2:
        raise GeometryValidationError("un trait d'étagère exige exactement deux points")
    if any(len(point) != 2 for point in drawn):
        raise GeometryValidationError("chaque extrémité exige les coordonnées x et y")
    x1, y1 = (float(value) for value in drawn[0])
    x2, y2 = (float(value) for value in drawn[1])
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise GeometryValidationError("coordonnees du trait non finies")
    if x1 == x2 and y1 == y2:
        raise GeometryValidationError("les deux extremites du trait doivent etre distinctes")
    if not (0.0 <= x1 <= width and 0.0 <= x2 <= width):
        raise GeometryValidationError("extremite x hors de l'image")
    if not (0.0 <= y1 <= height and 0.0 <= y2 <= height):
        raise GeometryValidationError("extremite y hors de l'image")


def draw_shelf_line(
    frame: np.ndarray,
    point1: Sequence[float],
    point2: Sequence[float],
    *,
    color: tuple[int, int, int] = LINE_COLOR_BGR,
) -> np.ndarray:
    """Dessine le segment et ses deux extrémités sur une copie de la frame."""
    validate_drawing_points([point1, point2], width=frame.shape[1], height=frame.shape[0])
    x1, y1 = int(round(float(point1[0]))), int(round(float(point1[1])))
    x2, y2 = int(round(float(point2[0]))), int(round(float(point2[1])))
    rendered = frame.copy()
    cv2.line(rendered, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    cv2.circle(rendered, (x1, y1), 7, color, -1, cv2.LINE_AA)
    cv2.circle(rendered, (x2, y2), 7, color, -1, cv2.LINE_AA)
    return rendered


@dataclass
class ShelfLineDraft:
    """État du trait en cours de dessin : deux clics, déplacement, suppression."""

    points: list[Point] = field(default_factory=list)

    def place(self, x: float, y: float) -> None:
        """Pose une extrémité ; un troisième clic recommence un nouveau trait."""
        point = (float(x), float(y))
        if len(self.points) >= 2:
            self.points = [point]
        else:
            self.points.append(point)

    def move_endpoint(self, index: int, x: float, y: float, *, width: int, height: int) -> None:
        """Déplace une extrémité en la gardant dans le plan image."""
        if index not in (0, 1) or index >= len(self.points):
            raise IndexError("extremite de trait inexistante")
        clamped_x = min(max(float(x), 0.0), float(width))
        clamped_y = min(max(float(y), 0.0), float(height))
        self.points[index] = (clamped_x, clamped_y)

    def clear(self) -> None:
        """Supprime le trait en cours, sans toucher aux fichiers."""
        self.points = []

    def validity(self, *, width: int, height: int) -> tuple[bool, str]:
        """Renvoie l'état de validité géométrique affiché dans l'interface."""
        if not self.points:
            return False, "aucun trait"
        if len(self.points) < 2:
            return False, "une extrémité manquante"
        try:
            validate_drawing_points(self.points, width=width, height=height)
        except GeometryValidationError as error:
            return False, str(error)
        return True, "geometrie valide ; appuyez sur N pour enregistrer"


def nearest_point_index(
    points: Sequence[Sequence[float]],
    x: float,
    y: float,
    *,
    radius: float = ENDPOINT_RADIUS_PX,
) -> int | None:
    """Index du point le plus proche dans un rayon donné, sinon ``None``."""
    best_index: int | None = None
    best_distance = float(radius)
    for index, point in enumerate(points):
        distance = math.hypot(float(point[0]) - x, float(point[1]) - y)
        if distance <= best_distance:
            best_index, best_distance = index, distance
    return best_index


def delete_shelf_line_annotation(shelf_line_path: str | Path) -> list[Path]:
    """Supprime le JSON du trait et sa preuve ; idempotent."""
    target = Path(shelf_line_path)
    evidence = evidence_path_for(target)
    removed: list[Path] = []
    for path in (target, evidence):
        if path.is_file():
            path.unlink()
            removed.append(path)
    return removed


def save_shelf_line_annotation(
    frame: np.ndarray,
    points: Sequence[Sequence[float]],
    shelf_line_path: str | Path,
    *,
    line_id: str | None = None,
    d_ref: float | None = None,
    evidence_path: str | Path | None = None,
) -> tuple[dict, Path]:
    """Écrit la géométrie validée et son image de preuve.

    La preuve est enregistrée avant la validation : le validateur peut ainsi
    vérifier son existence. Le champ ``d_ref`` reste nul sauf saisie explicite.
    """
    height, width = frame.shape[:2]
    validate_drawing_points(points, width=width, height=height)

    target = Path(shelf_line_path)
    evidence = Path(evidence_path) if evidence_path is not None else evidence_path_for(target)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(evidence), draw_shelf_line(frame, points[0], points[1])):
        raise OSError(f"impossible d'ecrire la preuve visuelle : {evidence}")

    payload: dict = {
        "line_id": line_id,
        "x1": float(points[0][0]),
        "y1": float(points[0][1]),
        "x2": float(points[1][0]),
        "y2": float(points[1][1]),
        "validated": True,
        "visual_evidence_ref": str(evidence),
        "validation_note": "trait dessine dans l'interface d'annotation ; preuve image jointe",
        "d_ref": d_ref,
    }
    # Le validateur échoue si le segment est dégénéré, hors image ou sans preuve.
    validate_shelf_line(payload, width=width, height=height)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload, evidence
