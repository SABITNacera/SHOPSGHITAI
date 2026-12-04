"""Géométrie partagée batch/streaming pour le trait d'étagère.

Ce package est volontairement sans effet de bord ni écriture d'artefact. Il ne
calcule aucune distance ni aucun score quand la géométrie n'est pas validée.
"""

from __future__ import annotations

from shopsight.geometry.distance import (
    BBoxShelfDistanceResult,
    ShelfDistanceResult,
    bottom_center,
    closest_point_on_axis_aligned_rect,
    compute_bbox_shelf_distance,
    compute_shelf_distance,
    compute_shelf_distance_from_point,
    compute_zone_shelf_distance,
    compute_zone_shelf_distance_from_point,
    distance_bbox_to_segment,
    normalized_distance,
    project_to_normalized_segment,
    project_to_segment,
    shelf_proximity_vd,
)
from shopsight.geometry.ground_plane import (
    GroundPlaneCalibration,
    apply_homography,
    compute_homography,
    control_point_errors_m,
    load_ground_plane,
    planar_distance_m,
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
    "BBoxShelfDistanceResult",
    "GeometryValidationError",
    "GroundPlaneCalibration",
    "ShelfDistanceResult",
    "ShelfLineGeometry",
    "ShelfSegmentGeometry",
    "ShelfSegmentSet",
    "apply_homography",
    "bottom_center",
    "closest_point_on_axis_aligned_rect",
    "compute_bbox_shelf_distance",
    "compute_homography",
    "compute_shelf_distance",
    "compute_shelf_distance_from_point",
    "compute_zone_shelf_distance",
    "compute_zone_shelf_distance_from_point",
    "control_point_errors_m",
    "distance_bbox_to_segment",
    "load_ground_plane",
    "load_shelf_line",
    "load_shelf_segment_set",
    "normalized_distance",
    "planar_distance_m",
    "project_to_normalized_segment",
    "project_to_segment",
    "shelf_proximity_vd",
    "validate_shelf_line",
    "validate_shelf_segment_set",
]
