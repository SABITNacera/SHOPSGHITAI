# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Détection (YOLOv11) + Tracking (ByteTrack)
# ══════════════════════════════════════════════════════════════════════════════
#
# CONCEPTS CLÉS :
#
#   YOLOv11 (You Only Look Once version 11  — modèle de détection)
#   ─────────────────────────────
#   Réseau de neurones convolutif qui détecte les personnes en UN seul passage
#   sur l'image. Prédit simultanément : boîte englobante + classe + confiance.
#   Modèles disponibles : yolo11n (nano) ou  yolo11x (extra)
#
#   ByteTrack
#   ─────────
#   Algorithme d'association multi-objets. À chaque frame, il associe les
#   nouvelles détections aux pistes existantes via :
#     1. IoU matching (chevauchement des boîtes)
#     2. Kalman Filter (prédiction de position entre frames)
#   Résultat : chaque personne reçoit un track_id stable dans le temps un probleme  qui est resoulu a cause d'occlusion. 

#  Importations et définitions bibliothèques 
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from pathlib import Path


@dataclass
class Detection:
    """
    Résultat d'une détection sur une seule frame.

    Attributs:
        track_id  : ID stable du tracker (même personne = même ID entre frames)
        bbox      : (x1, y1, x2, y2) — coin haut-gauche + coin bas-droit en pixels
        centroid  : (cx, cy) — centre de la boîte (position "au sol")
        foot_point: (fx, fy) — bas de la boîte (meilleur proxy de la position au sol)
        confidence: Score de confiance YOLOv11 (0-1)
    """
    track_id:   int
    bbox:       Tuple[int, int, int, int]
    centroid:   Tuple[float, float]
    foot_point: Tuple[float, float]
    confidence: float

    @classmethod
    def from_box(cls, track_id: int, x1: float, y1: float,
                 x2: float, y2: float, conf: float) -> "Detection":
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        fx = cx
        fy = float(y2)          # pied = bas de la boîte 
        return cls(
            track_id=int(track_id),
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            centroid=(cx, cy),
            foot_point=(fx, fy),
            confidence=float(conf),
        )


class PersonDetectorTracker:
    """
    Détecte et suit les personnes dans une vidéo CCTV.

    Utilise :
      - YOLOv11 pour la détection
      
      - ByteTrack (intégré dans Ultralytics) pour le suivi multi-objets

    Exemple d'utilisation :
        detector = PersonDetectorTracker()
        for frame in video:
            detections = detector.process_frame(frame)
            for det in detections:
                print(det.track_id, det.foot_point)
    """

    def __init__(self,
                 model_path: str = "yolo11n.pt",
                 confidence: float = 0.35,
                 iou: float = 0.45,
                 device: str = "cpu"):
        from ultralytics import YOLO

        print(f"[Detector] Chargement du modèle : {model_path}")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.person_class = 0              # Classe "person" dans COCO
        self._frame_count = 0
        print(f"[Detector] Prêt — device={device}, conf={confidence}")

    def process_frame(self, frame: np.ndarray) -> List[Detection]:
        """
        Traite une frame et retourne la liste des personnes détectées+trackées.

        Paramètres:
            frame : Image BGR (numpy array H×W×3)

        Retourne:
            Liste de Detection (une par personne visible)
        """
        self._frame_count += 1

        # ── Inférence YOLOv11 + ByteTrack en un appel ──────────────────────────
        # persist=True  → maintient l'état du tracker entre les appels
        # classes=[0]   → on ne détecte que les personnes (classe 0 = "person")
        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.confidence,
            iou=self.iou,
            classes=[self.person_class],
            device=self.device,
            verbose=False,
            tracker="core/tracker_config.yaml",  # Config ByteTrack optimisée
        )

        detections: List[Detection] = []

        # ── Extraction des résultats ───────────────────────────────────────────
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            ids   = boxes.id          # Track IDs (peut être None si aucune piste)

            if ids is not None:
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()   # Coordonnées absolues
                    conf = float(box.conf[0])
                    det = Detection.from_box(
                        track_id=int(tid),
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        conf=conf,
                    )
                    detections.append(det)

        return detections

    @property
    def frame_count(self) -> int:
        return self._frame_count


# ── Fonctions utilitaires de dessin de détections ───────────────────────────────────────────

def draw_detections(frame: np.ndarray, detections: List[Detection],
                    color: Tuple[int,int,int] = (255, 0, 0),
                    show_id: bool = True,
                    show_conf: bool = False) -> np.ndarray:
    """
    Dessiner les boîtes englobantes et IDs sur la frame.
    """
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        # Point de pied (position réelle au sol)
        fx, fy = int(det.foot_point[0]), int(det.foot_point[1])
        cv2.circle(frame, (fx, fy), 4, (0, 0, 255), -1)

        # Label
        label_parts = []
        if show_id:
            label_parts.append(f"ID:{det.track_id}")
        if show_conf:
            label_parts.append(f"{det.confidence:.2f}")
        if label_parts:
            label = " ".join(label_parts)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    return frame
