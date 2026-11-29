"""Représentation d'un trait d'étagère, avec garde-fou de validation.

Tant que ``validated`` est faux, les quatre coordonnées restent ``None`` : le
produit ne conserve donc aucune géométrie non validée et ne peut calculer ni
distance ni score. La validation exige une référence de preuve visuelle : le code
ne déclare jamais une géométrie validée sur la seule foi de coordonnées.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_COORDINATES = ("x1", "y1", "x2", "y2")


class ShelfLineGeometry(BaseModel):
    """Segment d'étagère dans le plan image, en pixels.

    ``d_ref`` est explicite et sans valeur par défaut numérique : s'il est
    absent, le score de proximité reste ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    line_id: str | None = None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    validated: bool = False
    visual_evidence_ref: str | None = None
    validation_note: str | None = None
    d_ref: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def _mask_unvalidated_coordinates(cls, data: Any) -> Any:
        """Coordonnées nulles par défaut : aucune géométrie non validée n'est retenue."""
        if isinstance(data, dict) and data.get("validated") is not True:
            return {**data, **{name: None for name in _COORDINATES}}
        return data

    @model_validator(mode="after")
    def _check_validation_state(self) -> ShelfLineGeometry:
        coordinates = tuple(getattr(self, name) for name in _COORDINATES)
        if self.validated:
            if not all(value is not None and math.isfinite(value) for value in coordinates):
                raise ValueError("géométrie validée : quatre coordonnées finies requises")
            if self.x1 == self.x2 and self.y1 == self.y2:
                raise ValueError("géométrie validée : les deux extrémités doivent être distinctes")
            if not self.visual_evidence_ref or not self.visual_evidence_ref.strip():
                raise ValueError("géométrie validée : référence de preuve visuelle requise")
        elif any(value is not None for value in coordinates):
            raise ValueError("coordonnées impossibles sans validation")
        return self

    @property
    def coordinates(self) -> dict[str, float | None]:
        """Coordonnées exposées : nulles tant que la géométrie n'est pas validée."""
        if not self.validated:
            return {name: None for name in _COORDINATES}
        return {name: float(getattr(self, name)) for name in _COORDINATES}

    def output_fields(self) -> dict[str, object]:
        """Champs de sortie demandés par la mission."""
        return {
            "shelf_geometry_valid": self.validated,
            "shelf_line_id": self.line_id,
            **self.coordinates,
        }
