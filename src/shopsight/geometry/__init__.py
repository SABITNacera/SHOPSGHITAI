"""Géométrie partagée batch/streaming pour le trait d'étagère.

Ce package est volontairement sans effet de bord ni écriture d'artefact. Il ne
calcule aucune distance ni aucun score quand la géométrie n'est pas validée.
"""

from __future__ import annotations

from shopsight.geometry.distance import (
    ShelfDistanceResult,
    bottom_center,
    compute_shelf_distance,
    compute_shelf_distance_from_point,
    compute_zone_shelf_distance,
    compute_zone_shelf_distance_from_point,
    normalized_distance,
    project_to_normalized_segment,
    project_to_segment,
    shelf_proximity_vd,
)
from shopsight.geometry.shelf_line import ShelfLineGeometry
from shopsight.geometry.shelf_segments import ShelfSegmentGeometry, ShelfSegmentSet
from shopsight.geometry.validation import (
    GeometryValidationError,
    load_shelf_line,
    load_shelf_segment_set,
    validate_shelf_line,
    validate_shelf_segment_set,
)

__all__ = [
    "GeometryValidationError",
    "ShelfDistanceResult",
    "ShelfLineGeometry",
    "ShelfSegmentGeometry",
    "ShelfSegmentSet",
    "bottom_center",
    "compute_shelf_distance",
    "compute_shelf_distance_from_point",
    "compute_zone_shelf_distance",
    "compute_zone_shelf_distance_from_point",
    "load_shelf_line",
    "load_shelf_segment_set",
    "normalized_distance",
    "project_to_normalized_segment",
    "project_to_segment",
    "shelf_proximity_vd",
    "validate_shelf_line",
    "validate_shelf_segment_set",
]
