"""Descripteurs d'apparence pour la Re-ID same-camera (MS5).

Le backend par defaut est un **histogramme HSV** calcule sur trois bandes
horizontales du crop (tete, torse, jambes), puis L2-normalise. Il est
deterministe, ne telecharge aucun poids et n'utilise ni visage ni biométrie :
c'est une signature de couleur, pas une identite de personne.

Les crops ne sont jamais persistes : seuls les descripteurs agreges par track
sont ecrits dans ``reid.parquet``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

#: Nombre de bandes horizontales et de bins HSV par bande.
BANDS = 3
HSV_BINS = (12, 8, 4)
DESCRIPTOR_DIMS = BANDS * HSV_BINS[0] * HSV_BINS[1] * HSV_BINS[2]

DescriptorBackend = Literal["hsv_histogram"]


@dataclass(frozen=True)
class TrackDescriptor:
    """Descripteur d'apparence agrege pour un track."""

    track_id: int
    backend: DescriptorBackend
    vector: np.ndarray
    n_crops: int

    @property
    def dims(self) -> int:
        return int(self.vector.size)

    def to_list(self) -> list[float]:
        return [float(value) for value in self.vector]


def _clip_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox
    left = max(0, min(width, int(round(x1))))
    top = max(0, min(height, int(round(y1))))
    right = max(0, min(width, int(round(x2))))
    bottom = max(0, min(height, int(round(y2))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def describe_crop(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    conf: float,
    *,
    min_width_px: int = 32,
    min_conf: float = 0.5,
) -> np.ndarray | None:
    """Calcule un descripteur HSV L2-normalise, ou ``None`` si le crop est rejete.

    Regles de qualite : confiance >= ``min_conf``, largeur >= ``min_width_px``
    et crop non degenere. Un crop rejete ne contribue pas au descripteur du
    track ; il n'est jamais remplace par un vecteur artificiel.
    """
    if not np.isfinite(conf) or conf < min_conf:
        return None
    height, width = frame.shape[:2]
    clipped = _clip_bbox(bbox, width, height)
    if clipped is None:
        return None
    left, top, right, bottom = clipped
    if right - left < min_width_px:
        return None
    crop = frame[top:bottom, left:right]
    if crop.size == 0 or crop.shape[0] < BANDS:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    parts = np.array_split(hsv, BANDS, axis=0)
    chunks: list[np.ndarray] = []
    for part in parts:
        histogram = cv2.calcHist(
            [part],
            [0, 1, 2],
            None,
            list(HSV_BINS),
            [0, 180, 0, 256, 0, 256],
        ).flatten()
        total = float(histogram.sum())
        if total > 0.0:
            histogram = histogram / total
        chunks.append(histogram.astype(np.float32))

    vector = np.concatenate(chunks).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return None
    return vector / norm


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Similarite cosinus dans ``[-1, 1]`` ; 0 si un vecteur est nul."""
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size:
        raise ValueError(f"dimensions incompatibles : {a.size} vs {b.size}")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0))


class TrackDescriptorAccumulator:
    """Agrege les descripteurs de crops par track, sans conserver les images."""

    def __init__(self, backend: DescriptorBackend = "hsv_histogram") -> None:
        self.backend = backend
        self._sums: dict[int, np.ndarray] = {}
        self._counts: dict[int, int] = {}

    @property
    def n_crops(self) -> int:
        return sum(self._counts.values())

    @property
    def n_tracks(self) -> int:
        return len(self._counts)

    def add(self, track_id: int, vector: np.ndarray) -> None:
        if vector.size != DESCRIPTOR_DIMS:
            raise ValueError(f"descripteur de dimension inattendue : {vector.size}")
        if track_id not in self._sums:
            self._sums[track_id] = np.zeros(DESCRIPTOR_DIMS, dtype=np.float64)
            self._counts[track_id] = 0
        self._sums[track_id] += np.asarray(vector, dtype=np.float64)
        self._counts[track_id] += 1

    def finish(self) -> dict[int, TrackDescriptor]:
        """Retourne un descripteur moyenne puis L2-normalise par track."""
        descriptors: dict[int, TrackDescriptor] = {}
        for track_id, total in sorted(self._sums.items()):
            mean = total / self._counts[track_id]
            norm = float(np.linalg.norm(mean))
            vector = mean / norm if norm > 0.0 else np.zeros_like(mean)
            descriptors[track_id] = TrackDescriptor(
                track_id=track_id,
                backend=self.backend,
                vector=vector.astype(np.float64),
                n_crops=self._counts[track_id],
            )
        return descriptors
