"""Detection de personnes + tracking ByteTrack (wrapper Ultralytics).

Ultralytics est importe paresseusement : les tests unitaires des modules
geometriques et de fusion n'ont pas besoin de charger torch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shopsight.config import DetectorConfig
from shopsight.perception.tracker import resolve_tracker_path

PERSON_CLASS_ID = 0


@dataclass(frozen=True)
class Detection:
    """Une personne detectee et suivie dans une frame."""

    frame_idx: int
    ts: float
    track_id: int
    bbox: tuple[float, float, float, float]
    conf: float

    @property
    def foot(self) -> tuple[float, float]:
        """Point de pied : milieu de l'arete basse de la boite."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, y2

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _default_project_root() -> Path:
    """Racine du depot deduite de l'emplacement du paquet (install editable)."""
    return Path(__file__).resolve().parents[3]


def resolve_model_path(preferred: str | Path, project_root: str | Path | None = None) -> str:
    """Choisit le premier poids disponible, dans un ordre explicite.

    Ordre : chemin demande -> ``models/best.pt`` -> ``models/yolo11n.pt`` ->
    copie legacy -> ``yolo11n.pt`` (telechargement Ultralytics).
    """
    root = Path(project_root) if project_root is not None else _default_project_root()
    candidates = [
        Path(preferred),
        root / "models" / "best.pt",
        root / "models" / "yolo11n.pt",
        root / "legacy" / "cctv_heatmap" / "yolo11n.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return "yolo11n.pt"


class PersonDetector:
    """Enveloppe ``model.track`` avec un contrat simple et testable."""

    def __init__(self, config: DetectorConfig, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("shopsight")
        self._model = None
        self._model_path: str | None = None
        self._tracker_path: str | None = None

    @property
    def model_path(self) -> str:
        if self._model_path is None:
            raise RuntimeError("detecteur non initialise")
        return self._model_path

    @property
    def tracker_path(self) -> str:
        if self._tracker_path is None:
            raise RuntimeError("detecteur non initialise")
        return self._tracker_path

    def load(self) -> None:
        import os

        # Ultralytics ecrit sa configuration dans %APPDATA% par defaut. On la
        # redirige vers le disque du projet pour ne rien laisser sur C:.
        os.environ.setdefault(
            "YOLO_CONFIG_DIR", str(_default_project_root() / ".tools" / "ultralytics")
        )

        from ultralytics import YOLO  # import paresseux : torch est lourd

        tracker = resolve_tracker_path(self.config.tracker)
        if not tracker.is_file():
            raise FileNotFoundError(f"configuration tracker introuvable : {tracker}")
        self._tracker_path = str(tracker)

        self._model_path = resolve_model_path(self.config.model_path, _default_project_root())
        self.logger.info(
            "chargement du modele",
            extra={"event": "model_load", "model_path": self._model_path, "device": self.config.device},
        )
        self._model = YOLO(self._model_path)

    def track(self, frame: np.ndarray, frame_idx: int, ts: float) -> list[Detection]:
        """Detecte et suit les personnes d'une frame BGR."""
        if self._model is None:
            raise RuntimeError("appeler load() avant track()")

        results = self._model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_path,
            conf=self.config.conf,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            device=self.config.device,
            classes=self.config.classes,
            max_det=self.config.max_det,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for (x1, y1, x2, y2), conf, track_id in zip(xyxy, confs, ids, strict=True):
            detections.append(
                Detection(
                    frame_idx=frame_idx,
                    ts=ts,
                    track_id=int(track_id),
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    conf=float(conf),
                )
            )
        detections.sort(key=lambda det: det.track_id)
        return detections
