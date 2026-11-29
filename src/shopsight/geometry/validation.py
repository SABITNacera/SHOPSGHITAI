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
