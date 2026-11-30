"""Validation stricte de la géométrie du trait d'étagère.

Aucune coordonnée n'est inventée ici. Une géométrie n'est acceptée comme
valide que si l'appelant fournit quatre coordonnées finies, deux extrémités
distinctes dans l'image et une preuve visuelle effectivement présente.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shopsight.geometry.shelf_line import ShelfLineGeometry
from shopsight.geometry.shelf_segments import ShelfSegmentSet


class GeometryValidationError(ValueError):
    """Géométrie d'étagère invalide ou non démontrée."""


def validate_shelf_line(
    payload: Mapping[str, Any],
    *,
    width: int,
    height: int,
) -> ShelfLineGeometry:
    """Valide une configuration et masque les coordonnées si elle n'est pas prouvée."""
    if width <= 0 or height <= 0:
        raise GeometryValidationError(f"dimensions d'image invalides : {width}x{height}")
    try:
        geometry = ShelfLineGeometry.model_validate(dict(payload))
    except ValidationError as error:
        raise GeometryValidationError(f"configuration du trait d'étagère invalide : {error}") from error

    if not geometry.validated:
        return geometry

    for name, value, bound in (
        ("x1", geometry.x1, width),
        ("x2", geometry.x2, width),
        ("y1", geometry.y1, height),
        ("y2", geometry.y2, height),
    ):
        if value is None or not math.isfinite(value) or not 0.0 <= value <= bound:
            raise GeometryValidationError(
                f"{name}={value} hors de l'image {width}x{height}"
            )

    evidence = geometry.visual_evidence_ref
    if evidence is None or not evidence.strip():
        raise GeometryValidationError("preuve visuelle requise pour valider la géométrie")
    evidence_path = Path(evidence)
    if not evidence_path.is_file():
        raise GeometryValidationError(f"preuve visuelle introuvable : {evidence_path}")
    return geometry


def load_shelf_line(
    path: str | Path,
    *,
    width: int,
    height: int,
) -> ShelfLineGeometry:
    """Charge un JSON de géométrie ; les chemins de preuve relatifs sont résolus."""
    target = Path(path)
    if not target.is_file():
        raise GeometryValidationError(f"configuration du trait d'étagère introuvable : {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise GeometryValidationError(f"JSON invalide dans {target} : {error}") from error
    if not isinstance(payload, dict):
        raise GeometryValidationError(f"le trait d'étagère doit être un objet JSON : {target}")

    evidence = payload.get("visual_evidence_ref")
    if evidence and not Path(str(evidence)).is_absolute():
        payload = {**payload, "visual_evidence_ref": str(target.parent / str(evidence))}
    return validate_shelf_line(payload, width=width, height=height)


def validate_shelf_segment_set(
    payload: Mapping[str, Any],
    *,
    width: int,
    height: int,
) -> ShelfSegmentSet:
    """Valide la configuration multi-segments : géométrie puis confirmation.

    Les deux validations restent indépendantes : la géométrique vérifie les
    bornes ``0..1``, des extrémités distinctes et la résolution ; la confirmation
    visuelle exige une preuve effectivement présente et une note explicite.
    """
    if width <= 0 or height <= 0:
        raise GeometryValidationError(f"dimensions d'image invalides : {width}x{height}")
    try:
        segment_set = ShelfSegmentSet.model_validate(dict(payload))
    except ValidationError as error:
        raise GeometryValidationError(f"configuration multi-segments invalide : {error}") from error

    try:
        segment_set.validate_resolution(width, height)
    except ValueError as error:
        raise GeometryValidationError(str(error)) from error

    for segment in segment_set.segments:
        if not segment.geometry_valid:
            continue
        for name, value in segment.coordinates.items():
            if value is None or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise GeometryValidationError(f"{name}={value} hors de [0, 1]")
        if segment.x1 == segment.x2 and segment.y1 == segment.y2:
            raise GeometryValidationError(
                f"segment {segment.segment_id} : extrémités indistinctes"
            )
        if segment.visual_confirmed:
            evidence = segment.visual_evidence_ref
            if not evidence or not evidence.strip():
                raise GeometryValidationError(
                    f"segment {segment.segment_id} : preuve visuelle requise"
                )
            if not Path(evidence).is_file():
                raise GeometryValidationError(
                    f"segment {segment.segment_id} : preuve visuelle introuvable : {evidence}"
                )
    return segment_set


def load_shelf_segment_set(
    path: str | Path,
    *,
    width: int,
    height: int,
) -> ShelfSegmentSet:
    """Charge un JSON multi-segments et résout les chemins relatifs de preuve."""
    target = Path(path)
    if not target.is_file():
        raise GeometryValidationError(f"configuration multi-segments introuvable : {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise GeometryValidationError(f"JSON invalide dans {target} : {error}") from error
    if not isinstance(payload, dict):
        raise GeometryValidationError(f"le fichier de segments doit être un objet JSON : {target}")

    segments: list[dict[str, Any]] = []
    for entry in payload.get("segments", []):
        if not isinstance(entry, dict):
            raise GeometryValidationError(f"segment invalide dans {target}")
        resolved = dict(entry)
        evidence = resolved.get("visual_evidence_ref")
        if evidence and not Path(str(evidence)).is_absolute():
            resolved["visual_evidence_ref"] = str(target.parent / str(evidence))
        segments.append(resolved)
    source_image = payload.get("source_image")
    if source_image and not Path(str(source_image)).is_absolute():
        source_image = str(target.parent / str(source_image))
    resolved_payload = {**payload, "segments": segments, "source_image": source_image}
    return validate_shelf_segment_set(resolved_payload, width=width, height=height)
