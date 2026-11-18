"""Zones polygonales duales (fonctionnelle / commerciale) avec hysteresis.

Chaque couche est resolue **independamment** : un point de pied appartient a au
plus une zone fonctionnelle et a au plus une zone commerciale. Cela permet de
superposer deux taxonomies sans conflit de priorite inter-couches.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

Layer = Literal["functional", "commercial"]
LAYERS: tuple[Layer, ...] = ("functional", "commercial")


class Zone(BaseModel):
    """Zone polygonale d'une couche donnee."""

    model_config = ConfigDict(extra="forbid")

    zone_id: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=64)
    layer: Layer
    category: str = Field(default="generic", min_length=1, max_length=64)
    polygon: list[tuple[float, float]] = Field(min_length=3)
    priority: int = 0
    color_bgr: tuple[int, int, int] = (100, 255, 100)
    #: Zone designee pour le personnel (ex. ``caisse``). Absent = ``false`` :
    #: les fichiers de zones anterieurs restent valides.
    employee_zone: bool = False

    _pts: np.ndarray = PrivateAttr()
    _area: float = PrivateAttr()
    _centroid: tuple[float, float] = PrivateAttr()

    def model_post_init(self, __context: object) -> None:
        self._pts = np.asarray(self.polygon, dtype=np.int32)
        self._area = float(abs(cv2.contourArea(self._pts)))
        moments = cv2.moments(self._pts)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:  # polygone degenere : repli sur la moyenne des sommets
            arr = np.asarray(self.polygon, dtype=np.float64)
            cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        self._centroid = (cx, cy)

    @model_validator(mode="after")
    def _check_geometry(self) -> Zone:
        # ``model_post_init`` n'est appele qu'apres ce validateur : on calcule
        # l'aire directement depuis le polygone, sans dependre des PrivateAttr.
        if len(set(self.polygon)) < 3:
            raise ValueError(f"zone {self.name}: moins de 3 sommets distincts")
        area = polygon_area(self.polygon)
        if area <= 1.0:
            raise ValueError(f"zone {self.name}: aire quasi nulle ({area:.2f} px2)")
        return self

    @property
    def area(self) -> float:
        return self._area

    @property
    def centroid(self) -> tuple[float, float]:
        return self._centroid

    @property
    def radius(self) -> float:
        """Rayon du disque de meme aire : echelle de distance de la zone."""
        return math.sqrt(self._area / math.pi)

    def contains(self, x: float, y: float, hysteresis_px: float = 0.0) -> bool:
        """Vrai si le point est dans le polygone, avec une tolerance optionnelle."""
        distance = cv2.pointPolygonTest(self._pts, (float(x), float(y)), True)
        return distance >= -float(hysteresis_px)

    def distance_to_centroid(self, x: float, y: float) -> float:
        dx = float(x) - self._centroid[0]
        dy = float(y) - self._centroid[1]
        return math.hypot(dx, dy)


class ZoneSet(BaseModel):
    """Ensemble valide de zones, indexe par couche."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=2, ge=1)
    video_width: int = Field(gt=0)
    video_height: int = Field(gt=0)
    source: str = ""
    zones: list[Zone] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_set(self) -> ZoneSet:
        seen: set[tuple[str, int]] = set()
        names: set[tuple[str, str]] = set()
        for zone in self.zones:
            key = (zone.layer, zone.zone_id)
            if key in seen:
                raise ValueError(f"zone_id duplique dans la couche {zone.layer} : {zone.zone_id}")
            seen.add(key)
            name_key = (zone.layer, zone.name)
            if name_key in names:
                raise ValueError(f"nom duplique dans la couche {zone.layer} : {zone.name}")
            names.add(name_key)
            for x, y in zone.polygon:
                if not (-1.0 <= x <= self.video_width + 1.0):
                    raise ValueError(f"zone {zone.name}: x={x} hors cadre ({self.video_width})")
                if not (-1.0 <= y <= self.video_height + 1.0):
                    raise ValueError(f"zone {zone.name}: y={y} hors cadre ({self.video_height})")
        for layer in LAYERS:
            if not any(z.layer == layer for z in self.zones):
                raise ValueError(f"aucune zone pour la couche {layer}")
        return self

    def by_layer(self, layer: Layer) -> list[Zone]:
        return [zone for zone in self.zones if zone.layer == layer]

    def get(self, layer: Layer, zone_id: int) -> Zone:
        for zone in self.zones:
            if zone.layer == layer and zone.zone_id == zone_id:
                return zone
        raise KeyError(f"zone inconnue : layer={layer} zone_id={zone_id}")

    def resolve(
        self,
        x: float,
        y: float,
        layer: Layer,
        previous_id: int | None = None,
        hysteresis_px: float = 0.0,
    ) -> int | None:
        """Retourne l'identifiant de zone, ou ``None`` si le point est dehors.

        Regles, dans l'ordre :
        1. hysteresis : si le point appartenait a ``previous_id`` et reste dans
           le polygone dilate, on conserve la zone (evite le clignotement) ;
        2. sinon, parmi les zones contenant strictement le point, on retient la
           priorite la plus haute puis la plus petite aire ;
        3. sinon ``None``.
        """
        candidates = self.by_layer(layer)

        if previous_id is not None:
            for zone in candidates:
                if zone.zone_id == previous_id and zone.contains(x, y, hysteresis_px):
                    return previous_id

        inside = [zone for zone in candidates if zone.contains(x, y, 0.0)]
        if not inside:
            return None
        best = max(inside, key=lambda zone: (zone.priority, -zone.area))
        return best.zone_id


def load_zone_set(path: str | Path) -> ZoneSet:
    """Charge et valide un ``zones.json`` (erreur explicite si invalide)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"fichier de zones introuvable : {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    return ZoneSet.model_validate(payload)


def sha256_zones(path: str | Path) -> str:
    """Empreinte du fichier de zones, pour le manifeste de run."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def draw_zones(frame: np.ndarray, zone_set: ZoneSet, layer: Layer, alpha: float = 0.22) -> np.ndarray:
    """Retourne une copie de la frame avec la couche demandee surimposee."""
    canvas = frame.copy()
    overlay = frame.copy()
    for zone in zone_set.by_layer(layer):
        pts = np.asarray(zone.polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], zone.color_bgr)
        cv2.polylines(canvas, [pts], isClosed=True, color=zone.color_bgr, thickness=2)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)
    for zone in zone_set.by_layer(layer):
        cx, cy = zone.centroid
        label = f"{zone.name} ({zone.category})"
        cv2.putText(
            canvas,
            label,
            (int(cx) - 40, int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def polygon_area(points: list[tuple[float, float]]) -> float:
    """Aire par la formule du lacet (utile aux tests)."""
    total = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0
