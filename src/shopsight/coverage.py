"""Couverture camera : polygone des pixels reellement visibles.

Sans masque de couverture, un angle mort est colore comme une zone sans
trafic. Le produit accepte donc un polygone JSON optionnel : les points de pied
hors couverture ne sont pas accumules dans la heatmap et la zone non couverte
est grisee au rendu.

Formats acceptes : ``[[x, y], ...]`` ou ``{"polygon": [[x, y], ...]}``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from shopsight.zones import polygon_area

#: Gris applique aux pixels hors couverture (BGR), pour les distinguer d'une
#: zone froide mais visible.
COVERAGE_GREY = 40


@dataclass(frozen=True)
class CoveragePolygon:
    """Polygone de couverture valide et son empreinte de fichier."""

    points: tuple[tuple[float, float], ...]
    sha256: str
    path: str

    def mask(self, width: int, height: int) -> np.ndarray:
        """Masque booleen ``(height, width)`` : ``True`` = pixel visible."""
        if width <= 0 or height <= 0:
            raise ValueError(f"dimensions invalides : {width}x{height}")
        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.asarray(self.points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 1)
        return mask.astype(bool)


def load_coverage(path: str | Path, width: int, height: int) -> CoveragePolygon:
    """Charge et valide un polygone de couverture pour une video donnee."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"fichier de couverture introuvable : {file_path}")
    raw = file_path.read_bytes()
    try:
        # ``utf-8-sig`` accepte un BOM eventuel (editeurs Windows) sans
        # accepter un encodage different.
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"couverture JSON invalide ({file_path}) : {error}") from error

    points = _parse_points(payload, file_path)
    if len(set(points)) < 3:
        raise ValueError(f"couverture {file_path}: moins de 3 sommets distincts")
    area = polygon_area(points)
    if area <= 1.0:
        raise ValueError(f"couverture {file_path}: aire quasi nulle ({area:.2f} px2)")
    for x, y in points:
        if not (-1.0 <= x <= width + 1.0):
            raise ValueError(f"couverture {file_path}: x={x} hors cadre ({width})")
        if not (-1.0 <= y <= height + 1.0):
            raise ValueError(f"couverture {file_path}: y={y} hors cadre ({height})")

    return CoveragePolygon(
        points=tuple(points),
        sha256=hashlib.sha256(raw).hexdigest(),
        path=str(file_path),
    )


def _parse_points(payload: object, file_path: Path) -> list[tuple[float, float]]:
    if isinstance(payload, dict):
        for key in ("polygon", "points", "coverage"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise ValueError(
                f"couverture {file_path}: objet sans cle polygon/points/coverage"
            )

    if not isinstance(payload, list):
        raise ValueError(f"couverture {file_path}: attendu une liste de points [x, y]")
    if len(payload) < 3:
        raise ValueError(f"couverture {file_path}: au moins 3 points requis")

    points: list[tuple[float, float]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"couverture {file_path}: point {index} invalide : {item!r}")
        try:
            x = float(item[0])
            y = float(item[1])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"couverture {file_path}: point {index} non numerique : {item!r}"
            ) from error
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"couverture {file_path}: point {index} non fini : {item!r}")
        points.append((x, y))
    return points
