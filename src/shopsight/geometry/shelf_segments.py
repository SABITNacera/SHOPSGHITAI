"""Segments de rayonnage par zone, en coordonnées normalisées ``0..1``.

La validation géométrique automatique (``geometry_valid``) et la confirmation
visuelle humaine (``visual_confirmed``) sont deux champs distincts. Aucune
distance n'est calculée tant que les deux ne sont pas réunis : un résultat
terrain ne peut donc pas être publié sur la seule foi de coordonnées.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_COORDINATES = ("x1", "y1", "x2", "y2")


class ShelfSegmentGeometry(BaseModel):
    """Un segment de façade de rayonnage rattaché à une zone commerciale."""

    model_config = ConfigDict(extra="forbid")

    segment_id: str = Field(min_length=1)
    zone_layer: str = Field(min_length=1)
    zone_id: int = Field(ge=0)
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    geometry_valid: bool = False
    visual_confirmed: bool = False
    visual_evidence_ref: str | None = None
    visual_confirmation_note: str | None = None
    d_ref: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def _mask_unvalidated_coordinates(cls, data: Any) -> Any:
        """Aucune coordonnée retenue avant validation géométrique automatique."""
        if isinstance(data, dict) and data.get("geometry_valid") is not True:
            return {**data, **{name: None for name in _COORDINATES}}
        return data

    @model_validator(mode="after")
    def _check_validation_state(self) -> ShelfSegmentGeometry:
        coordinates = tuple(getattr(self, name) for name in _COORDINATES)
        if self.geometry_valid:
            if not all(value is not None and math.isfinite(value) for value in coordinates):
                raise ValueError("validation géométrique : quatre coordonnées finies requises")
            if not all(0.0 <= float(value) <= 1.0 for value in coordinates if value is not None):
                raise ValueError("validation géométrique : coordonnées normalisées hors de [0, 1]")
            if self.x1 == self.x2 and self.y1 == self.y2:
                raise ValueError("validation géométrique : les extrémités doivent être distinctes")
        elif any(value is not None for value in coordinates):
            raise ValueError("coordonnées impossibles sans validation géométrique")

        if self.visual_confirmed:
            if not self.geometry_valid:
                raise ValueError("confirmation visuelle impossible sans validation géométrique")
            if not self.visual_evidence_ref or not self.visual_evidence_ref.strip():
                raise ValueError("confirmation visuelle : référence de preuve requise")
            if not self.visual_confirmation_note or not self.visual_confirmation_note.strip():
                raise ValueError("confirmation visuelle : note explicite requise")
        return self

    @property
    def coordinates(self) -> dict[str, float | None]:
        """Coordonnées normalisées exposées, masquées si non géométriquement valides."""
        if not self.geometry_valid:
            return {name: None for name in _COORDINATES}
        return {name: float(getattr(self, name)) for name in _COORDINATES}

    def coordinates_px(self, width: int, height: int) -> dict[str, float]:
        """Coordonnées pixels calculées à partir de la résolution déclarée."""
        normalized = self.coordinates
        if not self.geometry_valid or any(value is None for value in normalized.values()):
            raise ValueError("coordonnées pixels indisponibles sans validation géométrique")
        if width <= 0 or height <= 0:
            raise ValueError(f"dimensions d'image invalides : {width}x{height}")
        return {
            "x1": float(normalized["x1"]) * width,
            "y1": float(normalized["y1"]) * height,
            "x2": float(normalized["x2"]) * width,
            "y2": float(normalized["y2"]) * height,
        }

    @property
    def publishable(self) -> bool:
        """Vrai seulement après validation géométrique ET confirmation visuelle."""
        return bool(self.geometry_valid and self.visual_confirmed)


class ShelfSegmentSet(BaseModel):
    """Configuration multi-segments, distincte de ``zones.json``."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    video_width: int = Field(gt=0)
    video_height: int = Field(gt=0)
    source_image: str | None = None
    segments: list[ShelfSegmentGeometry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_segments(self) -> ShelfSegmentSet:
        keys = [
            (segment.zone_layer, segment.zone_id, segment.segment_id)
            for segment in self.segments
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("identifiant de segment dupliqué dans une même zone")
        return self

    def validate_resolution(self, width: int, height: int) -> None:
        """Refuse une configuration dont la résolution ne correspond pas à la vidéo."""
        if (self.video_width, self.video_height) != (width, height):
            raise ValueError(
                "résolution des segments incohérente avec la vidéo : "
                f"{self.video_width}x{self.video_height} contre {width}x{height}"
            )

    def for_zone(
        self,
        zone_layer: str,
        zone_id: int | None,
        *,
        publishable_only: bool = True,
    ) -> list[ShelfSegmentGeometry]:
        """Segments associés à une zone, publiables par défaut."""
        if zone_id is None:
            return []
        return [
            segment
            for segment in self.segments
            if segment.zone_layer == zone_layer
            and segment.zone_id == zone_id
            and (segment.publishable if publishable_only else True)
        ]
