"""Distance du point de pied au trait d'etagere, en pixels (V1).

Le trait est un **segment a deux extremites**, fourni explicitement par un
fichier JSON ``{"x1": ..., "y1": ..., "x2": ..., "y2": ...}`` : aucun point
n'est invente par le produit. La position du client est le point de pied deja
produit par le detecteur (centre de l'arete basse de la boite, ``Detection.foot``).

V1 : distance euclidienne au segment, puis normalisation par la diagonale de
l'image, comme la distance Re-ID deja en usage. Aucune distance en metres ni
calibration dans cette version : ``distance_m`` reste explicitement ``null``.
Le resultat est un artefact distinct : les schemas de ``tracks.parquet`` et
``observations.parquet`` ne changent pas.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from shopsight.perception.tracker import sha256_file
from shopsight.spatial.distance import TrackPoint

SHELF_ARTIFACT = "shelf_distance.parquet"
SHELF_DISTANCE_COLUMNS = [
    "frame_idx",
    "track_id",
    "point_x",
    "point_y",
    "projection_t",
    "distance_px",
    "distance_norm_diag",
]
NORMALIZATION = "distance_px / hypot(video_width, video_height)"


class ShelfSegment(BaseModel):
    """Segment d'etagere dans le plan image, en pixels."""

    model_config = ConfigDict(extra="forbid")

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def length_px(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @model_validator(mode="after")
    def _validate_geometry(self) -> ShelfSegment:
        values = (self.x1, self.y1, self.x2, self.y2)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("les coordonnees du segment doivent etre finies")
        if self.length_px == 0.0:
            raise ValueError("les deux extremites du segment doivent etre distinctes")
        return self

    def to_dict(self) -> dict[str, float]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "length_px": round(self.length_px, 6),
        }


def load_shelf_segment(path: str | Path, *, width: int, height: int) -> ShelfSegment:
    """Charge et valide un segment : quatre nombres finis, dans l'image."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"configuration du trait d'etagere introuvable : {target}")
    if width <= 0 or height <= 0:
        raise ValueError(f"dimensions d'image invalides : {width}x{height}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON invalide dans {target} : {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"le trait d'etagere doit etre un objet JSON : {target}")
    try:
        segment = ShelfSegment(**payload)
    except ValidationError as error:
        raise ValueError(f"trait d'etagere invalide dans {target} : {error}") from error
    for name, value, bound in (
        ("x1", segment.x1, width),
        ("x2", segment.x2, width),
        ("y1", segment.y1, height),
        ("y2", segment.y2, height),
    ):
        if not 0.0 <= value <= bound:
            raise ValueError(
                f"{name}={value} hors de l'image {width}x{height} dans {target}"
            )
    return segment


def point_to_segment_distance(
    x: float,
    y: float,
    segment: ShelfSegment,
) -> tuple[float, float]:
    """Distance euclidienne au segment et parametre de projection dans [0, 1]."""
    vx = segment.x2 - segment.x1
    vy = segment.y2 - segment.y1
    denominator = vx * vx + vy * vy
    projection = ((x - segment.x1) * vx + (y - segment.y1) * vy) / denominator
    projection = min(1.0, max(0.0, projection))
    nearest_x = segment.x1 + projection * vx
    nearest_y = segment.y1 + projection * vy
    return math.hypot(x - nearest_x, y - nearest_y), projection


def compute_shelf_distances(
    points: list[TrackPoint],
    segment: ShelfSegment,
    *,
    width: int,
    height: int,
) -> pd.DataFrame:
    """Une ligne par observation, triee par frame puis identifiant."""
    if width <= 0 or height <= 0:
        raise ValueError(f"dimensions d'image invalides : {width}x{height}")
    diagonal = math.hypot(width, height)
    rows: list[dict[str, Any]] = []
    for point in sorted(points, key=lambda item: (item.frame_idx, item.track_id)):
        distance_px, projection = point_to_segment_distance(point.x, point.y, segment)
        rows.append(
            {
                "frame_idx": point.frame_idx,
                "track_id": point.track_id,
                "point_x": round(point.x, 6),
                "point_y": round(point.y, 6),
                "projection_t": round(projection, 6),
                "distance_px": round(distance_px, 6),
                "distance_norm_diag": round(distance_px / diagonal, 6),
            }
        )
    return pd.DataFrame(rows, columns=SHELF_DISTANCE_COLUMNS)


def summarize_shelf_distances(frame: pd.DataFrame) -> dict[str, Any]:
    """Statistiques sans valeur inventee : ``None`` si aucune observation."""
    n_observations = len(frame)
    if n_observations == 0:
        return {
            "n_observations": 0,
            "n_tracks": 0,
            "mean_distance_px": None,
            "min_distance_px": None,
            "max_distance_px": None,
            "mean_distance_norm_diag": None,
        }
    distances = frame["distance_px"]
    return {
        "n_observations": n_observations,
        "n_tracks": int(frame["track_id"].nunique()),
        "mean_distance_px": round(float(distances.mean()), 6),
        "min_distance_px": round(float(distances.min()), 6),
        "max_distance_px": round(float(distances.max()), 6),
        "mean_distance_norm_diag": round(float(frame["distance_norm_diag"].mean()), 6),
    }


def measured_block(
    segment: ShelfSegment,
    config_path: str | Path,
    frame: pd.DataFrame,
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Bloc manifeste d'une mesure reelle, sans metres ni calibration."""
    return {
        "status": "MEASURED",
        "point": "bottom_center",
        "geometry": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            **segment.to_dict(),
        },
        "video_size": [width, height],
        "normalization": NORMALIZATION,
        "distance_unit": "pixels",
        "distance_m": None,
        "calibration_status": "PENDING",
        "artifact": SHELF_ARTIFACT,
        **summarize_shelf_distances(frame),
        "evaluation_scope": "same_clip",
        "note": (
            "Distance au segment en pixels seulement : aucun etalonnage metres, "
            "aucune interpretation en engagement ni generalisation."
        ),
    }


def pending_block(reason: str) -> dict[str, Any]:
    """Bloc manifeste sans geometrie : aucun chiffre n'est produit."""
    return {
        "status": "PENDING",
        "reason": reason,
        "point": "bottom_center",
        "geometry": None,
        "normalization": NORMALIZATION,
        "distance_unit": "pixels",
        "distance_m": None,
        "calibration_status": "PENDING",
        "artifact": None,
        **summarize_shelf_distances(pd.DataFrame(columns=SHELF_DISTANCE_COLUMNS)),
        "evaluation_scope": "same_clip",
        "note": "Aucun segment d'etagere fourni : aucune distance n'est calculee.",
    }
