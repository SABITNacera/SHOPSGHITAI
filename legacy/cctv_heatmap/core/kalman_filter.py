# ══════════════════════════════════════════════════════════════════════════════
# DÉFI 1 — Occlusion : L'approche utiiser est la sivante
#                       Filtre de Kalman + Ré-identification par apparence
# ══════════════════════════════════════════════════════════════════════════════
#
# PROBLÈME RECONTRER :  Une personne passe derrière un rayon → occultée → perdue.
#
# SOLUTION :
#   1. Filtre de Kalman → PRÉDIT où sera la personne pendant l'occlusion
#   2. Ré-id par apparence → CONFIRME que la personne retrouvée est la même
#                       UN PRTIT TUTO POUR LE FILTRE DE KALMAN :
# THÉORIE DU FILTRE DE KALMAN :
#
#   État  x = [cx, cy, vx, vy]    (position + vitesse)
#   Modèle de mouvement linéaire :
#       cx(t+1) = cx(t) + vx(t)
#       cy(t+1) = cy(t) + vy(t)
#
#   Deux étapes par frame :
#   ┌─────────────────────────────────────────────────────────┐
#   │  PREDICT  : x̂ = F · x     P̂ = F·P·Fᵀ + Q             │
#   │  UPDATE   : K  = P̂·Hᵀ·(H·P̂·Hᵀ + R)⁻¹               │
#   │             x  = x̂ + K·(z - H·x̂)                      │
#   │             P  = (I - K·H)·P̂                           │
#   └─────────────────────────────────────────────────────────┘
#   F = matrice de transition,  H = matrice d'observation
#   Q = bruit du processus,     R = bruit de mesure
#   K = gain de Kalman (pondère prédiction vs mesure)

import numpy as np
from typing import Optional, Tuple


class KalmanBoxTracker:
    """
    Filtre de Kalman 2D pour suivre un objet pendant une occlusion.

    État : [cx, cy, vx, vy]
      cx, cy : centre de la boîte englobante
      vx, vy : vitesse (pixels/frame)
    """

    # Matrice de transition F (mouvement uniforme)
    F = np.array([
        [1, 0, 1, 0],   # cx(t+1) = cx + vx
        [0, 1, 0, 1],   # cy(t+1) = cy + vy
        [0, 0, 1, 0],   # vx reste constant
        [0, 0, 0, 1],   # vy reste constant
    ], dtype=np.float32)

    # Matrice d'observation H (on mesure cx, cy seulement)
    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ], dtype=np.float32)

    def __init__(self, initial_pos: Tuple[float, float]):
        cx, cy = initial_pos

        # État initial
        self.x = np.array([[cx], [cy], [0.], [0.]], dtype=np.float32)

        # Covariance initiale
        self.P = np.eye(4, dtype=np.float32) * 10.0

        # Bruit du processus (incertitude du modèle de mouvement)
        self.Q = np.eye(4, dtype=np.float32) * 0.1
        self.Q[2, 2] = 0.5   # Incertitude plus grande sur la vitesse
        self.Q[3, 3] = 0.5

        # Bruit de mesure (incertitude du détecteur)
        self.R = np.eye(2, dtype=np.float32) * 2.0

        self.age            = 0     # Frames depuis création
        self.frames_since_update = 0

    def predict(self) -> Tuple[float, float]:
        """
        Étape PREDICT : estime la position à la prochaine frame.
        Appelé à chaque frame, même sans détection.

        Retourne (cx_prédit, cy_prédit).
        """
        # x̂ = F · x
        self.x = self.F @ self.x

        # P̂ = F·P·Fᵀ + Q
        self.P = self.F @ self.P @ self.F.T + self.Q

        self.age += 1
        self.frames_since_update += 1

        return float(self.x[0, 0]), float(self.x[1, 0])

    def update(self, measured_pos: Tuple[float, float]):
        """
        Étape UPDATE : corrige la prédiction avec la mesure réelle.
        Appelé seulement quand une détection est associée.
        """
        z = np.array([[measured_pos[0]], [measured_pos[1]]], dtype=np.float32)

        # Innovation : différence mesure - prédiction
        y = z - self.H @ self.x

        # Gain de Kalman K = P̂·Hᵀ·(H·P̂·Hᵀ + R)⁻¹
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Mise à jour état
        self.x = self.x + K @ y

        # Mise à jour covariance
        I = np.eye(4, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

        self.frames_since_update = 0

    @property
    def predicted_position(self) -> Tuple[float, float]:
        return float(self.x[0, 0]), float(self.x[1, 0])

    @property
    def predicted_velocity(self) -> Tuple[float, float]:
        return float(self.x[2, 0]), float(self.x[3, 0])

    @property
    def is_occluded(self) -> bool:
        """True si la personne n'a pas été détectée depuis plusieurs frames."""
        return self.frames_since_update > 0


class KalmanOcclusionHandler:
    """
        Gère les occlusions pour toutes les pistes actives.

    - Pendant l'occlusion : prédit la position via Kalman
    - Quand la personne réapparaît : vérification de la cohérence position + apparence
    """

    def __init__(self, max_occluded_frames: int = 45):
        """
        Args:
            max_occluded_frames : Frames max d'occlusion tolérée (45 = 1.5s à 30fps)
        """
        self.max_occluded  = max_occluded_frames
        self._filters: dict = {}   # {track_id: KalmanBoxTracker}

    def register(self, track_id: int, pos: Tuple[float, float]):
        """Enregistre un nouveau tracker Kalman pour une piste."""
        if track_id not in self._filters:
            self._filters[track_id] = KalmanBoxTracker(pos)

    def predict_all(self) -> dict:
        """Prédit la position de toutes les pistes. Retourne {id: (cx,cy)}."""
        predictions = {}
        to_delete = []
        for tid, kf in self._filters.items():
            cx, cy = kf.predict()
            predictions[tid] = (cx, cy)
            if kf.frames_since_update > self.max_occluded:
                to_delete.append(tid)
        for tid in to_delete:
            del self._filters[tid]
        return predictions

    def update(self, track_id: int, pos: Tuple[float, float]):
        """Met à jour le filtre avec la position mesurée."""
        if track_id in self._filters:
            self._filters[track_id].update(pos)

    def get_occluded_ids(self) -> list:
        """Retourne les IDs actuellement en occlusion."""
        return [tid for tid, kf in self._filters.items()
                if kf.is_occluded]

    def get_predicted_pos(self, track_id: int) -> Optional[Tuple[float, float]]:
        """Retourne la position prédite pour une piste occultée."""
        kf = self._filters.get(track_id)
        return kf.predicted_position if kf else None
