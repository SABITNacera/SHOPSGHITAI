"""Pont entre le pipeline et la géométrie partagée du trait d'étagère.

Le calcul pur vit dans ``shopsight.geometry``. Ce module conserve les noms
publics utilisés par le pipeline D-42 et ajoute les champs de la mission :
``shelf_distance_norm``, ``shelf_proximity_score``, ``shelf_geometry_valid`` et
``shelf_line_id``. Aucune géométrie non validée ne produit d'artefact ou de score.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from shopsight.geometry import (
    ShelfLineGeometry,
    compute_shelf_distance_from_point,
    load_shelf_line,
)
from shopsight.perception.tracker import sha256_file
from shopsight.spatial.distance import TrackPoint

SHELF_ARTIFACT = "shelf_distance.parquet"
LEGACY_SHELF_DISTANCE_COLUMNS = [
    "frame_idx",
    "track_id",
    "point_x",
    "point_y",
    "projection_t",
    "distance_px",
    "distance_norm_diag",
]
SHELF_DISTANCE_COLUMNS = [
    *LEGACY_SHELF_DISTANCE_COLUMNS,
    "shelf_distance_norm",
    "shelf_proximity_score",
    "shelf_geometry_valid",
    "shelf_line_id",
]
NORMALIZATION = "distance_px / hypot(video_width, video_height)"
V_D_SEMANTICS = "shelf_proximity_score (v_D historique au centroïde inchangé)"


def load_shelf_segment(path: str | Path, *, width: int, height: int) -> ShelfLineGeometry:
    """Charge la géométrie via le validateur strict partagé."""
    return load_shelf_line(path, width=width, height=height)


def compute_shelf_distances(
    points: list[TrackPoint],
    geometry: ShelfLineGeometry,
    *,
    width: int,
    height: int,
    d_ref: float | None = None,
) -> pd.DataFrame:
    """Une ligne par observation, triée par frame puis identifiant."""
    rows: list[dict[str, Any]] = []
    for point in sorted(points, key=lambda item: (item.frame_idx, item.track_id)):
        result = compute_shelf_distance_from_point(
            point.x, point.y, geometry, width=width, height=height, d_ref=d_ref
        )
        rows.append(
            {
                "frame_idx": point.frame_idx,
                "track_id": point.track_id,
                "point_x": round(point.x, 6),
                "point_y": round(point.y, 6),
                "projection_t": result.projection_t,
                "distance_px": result.distance_px,
                "distance_norm_diag": result.shelf_distance_norm,
                "shelf_distance_norm": result.shelf_distance_norm,
                "shelf_proximity_score": result.shelf_proximity_score,
                "shelf_geometry_valid": result.shelf_geometry_valid,
                "shelf_line_id": result.shelf_line_id,
            }
        )
    return pd.DataFrame(rows, columns=SHELF_DISTANCE_COLUMNS)


def _mean_or_none(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns or frame.empty:
        return None
    value = frame[column].mean(skipna=True)
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), 6)


def summarize_shelf_distances(frame: pd.DataFrame) -> dict[str, Any]:
    """Statistiques sans valeur inventée : ``None`` si aucune observation."""
    n_observations = len(frame)
    if n_observations == 0:
        return {
            "n_observations": 0,
            "n_tracks": 0,
            "mean_distance_px": None,
            "min_distance_px": None,
            "max_distance_px": None,
            "mean_distance_norm_diag": None,
            "mean_shelf_distance_norm": None,
            "mean_shelf_proximity_score": None,
        }
    distances = frame["distance_px"]
    return {
        "n_observations": n_observations,
        "n_tracks": int(frame["track_id"].nunique()),
        "mean_distance_px": round(float(distances.mean()), 6),
        "min_distance_px": round(float(distances.min()), 6),
        "max_distance_px": round(float(distances.max()), 6),
        "mean_distance_norm_diag": _mean_or_none(frame, "distance_norm_diag"),
        "mean_shelf_distance_norm": _mean_or_none(frame, "shelf_distance_norm"),
        "mean_shelf_proximity_score": _mean_or_none(frame, "shelf_proximity_score"),
    }


def measured_block(
    geometry: ShelfLineGeometry,
    config_path: str | Path,
    frame: pd.DataFrame,
    *,
    width: int,
    height: int,
    d_ref: float | None = None,
) -> dict[str, Any]:
    """Bloc manifeste d'une mesure validée, sans mètres ni calibration."""
    summary = summarize_shelf_distances(frame)
    effective_d_ref = d_ref if d_ref is not None else geometry.d_ref
    coordinates = geometry.coordinates
    return {
        "status": "MEASURED",
        "point": "bottom_center",
        "geometry": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            **coordinates,
        },
        "coordinates": coordinates,
        "shelf_line_id": geometry.line_id,
        "shelf_geometry_valid": True,
        "shelf_distance_norm": summary["mean_shelf_distance_norm"],
        "shelf_proximity_score": summary["mean_shelf_proximity_score"],
        "d_ref": effective_d_ref,
        "v_D_semantics": V_D_SEMANTICS,
        "video_size": [width, height],
        "normalization": NORMALIZATION,
        "distance_unit": "pixels",
        "distance_m": None,
        "calibration_status": "PENDING",
        "artifact": SHELF_ARTIFACT,
        **summary,
        "evaluation_scope": "same_clip",
        "note": (
            "Distance au segment en pixels seulement : aucun etalonnage metres, "
            "aucune interpretation en engagement ni generalisation. Le score de "
            "proximite n'est pas injecte dans la composante v_D historique."
        ),
    }


def pending_block(reason: str) -> dict[str, Any]:
    """Bloc manifeste sans géométrie validée : aucun chiffre n'est produit."""
    empty_coordinates = {name: None for name in ("x1", "y1", "x2", "y2")}
    return {
        "status": "PENDING",
        "reason": reason,
        "point": "bottom_center",
        "geometry": None,
        "coordinates": empty_coordinates,
        "shelf_line_id": None,
        "shelf_geometry_valid": False,
        "shelf_distance_norm": None,
        "shelf_proximity_score": None,
        "d_ref": None,
        "v_D_semantics": V_D_SEMANTICS,
        "video_size": None,
        "normalization": NORMALIZATION,
        "distance_unit": "pixels",
        "distance_m": None,
        "calibration_status": "PENDING",
        "artifact": None,
        **summarize_shelf_distances(pd.DataFrame(columns=SHELF_DISTANCE_COLUMNS)),
        "evaluation_scope": "same_clip",
        "note": (
            "Geometrie non validee : coordonnees nulles, aucune distance et aucun "
            "score calcules. Une preuve visuelle est requise."
        ),
    }
