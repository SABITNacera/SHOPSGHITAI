# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 — Génération de la Heatmap 
# ══════════════════════════════════════════════════════════════════════════════
#
# ALGORITHME :
#
#   1. Accumulation  : Pour chaque position de pied détectée, on ajoute +1
#                      à un tableau d'accumulation de même taille que la vidéo.
#
#   2. Lissage       : On applique un filtre Gaussien 2D pour "étaler" chaque
#                      point en une tache douce (simule la probabilité de présence).
#
#   3. Normalisation : On ramène les valeurs à [0, 255] pour l'affichage.
#
#   4. Colorisation  : cv2.applyColorMap transforme les niveaux de gris en
#                      dégradé de couleurs (bleu froid → rouge chaud).
#
#   5. Overlay       : cv2.addWeighted superpose la heatmap sur la frame vidéo.
#
# DÉCROISSANCE TEMPORELLE (optionnelle) :
#   accumulator *= decay_factor (< 1)
#   → Les zones récentes sont plus chaudes que les zones anciennes.
#   → Utile pour visualiser le flux en temps réel.

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from typing import List, Tuple, Optional
from pathlib import Path


class HeatmapGenerator:
    """
    Génère et maintient une heatmap cumulative en temps réel.

    
    """

    def __init__(self,
                 frame_shape: Tuple[int, int],
                 sigma: float = 25.0,
                 colormap: int = cv2.COLORMAP_JET,
                 alpha: float = 0.60,
                 decay_factor: float = 1.0,
                 weight_by_dwell: bool = True):
        """
        Args:
            frame_shape      : (hauteur, largeur) en pixels
            sigma            : Rayon du flou gaussien (px). Plus grand = taches plus larges.
            colormap         : Palette OpenCV (COLORMAP_JET, COLORMAP_HOT, COLORMAP_PLASMA…)
            alpha            : Opacité de la heatmap sur la vidéo (0=transparent, 1=opaque)
            decay_factor     : Décroissance par frame (1.0 = pas de décroissance,
                               0.995 = décroissance lente)
            weight_by_dwell  : Si True, les points sont pondérés par le dwell time
        """
        self.H, self.W = frame_shape[:2]
        self.sigma = sigma
        self.colormap = colormap
        self.alpha = alpha
        self.decay_factor = decay_factor
        self.weight_by_dwell = weight_by_dwell

        # Tableau d'accumulation 
        self._accumulator = np.zeros((self.H, self.W), dtype=np.float32)

        # Buffer pour la version lissée
        self._smoothed: Optional[np.ndarray] = None
        self._dirty = False                 
        self._update_interval = 3            
        self._frame_counter = 0

    # ── Ajout de points ───────────────────────────────────────────────────────

    def add_point(self, x: float, y: float, weight: float = 1.0):
        """
        Ajoute un point de présence dans l'accumulateur.

        Args:
            x, y   : Coordonnées (point de pied de la personne détectée)
            weight : Poids du point (ex: 1.0 par défaut, ou dwell_time_seconds
                     pour pondérer par le temps passé)
        """
        ix, iy = int(np.clip(x, 0, self.W - 1)), int(np.clip(y, 0, self.H - 1))
        self._accumulator[iy, ix] += weight
        self._dirty = True

    def add_trajectory(self, positions: List[Tuple[float, float]],
                       weight_per_point: float = 0.5):
        """
        Ajoute toute une trajectoire d'un coup.
        Utile pour dessiner le chemin parcouru en post-traitement.
        """
        for x, y in positions:
            self.add_point(x, y, weight=weight_per_point)

    def decay(self):
        """Applique la décroissance temporelle (appeler une fois par frame)."""
        if self.decay_factor < 1.0:
            self._accumulator *= self.decay_factor
            self._dirty = True

    # ── Calcul de la heatmap ──────────────────────────────────────────────────

    def _compute_smoothed(self) -> np.ndarray:
        """
        On appliqueant le filtre gaussien et normalise → tableau float [0, 1].

        ÉTAPES :
          1. gaussian_filter : convolve l'accumulateur avec un noyau gaussien
             de rayon sigma. Chaque point devient une tache douce.
          2. Normalisation   : divise par le max pour ramener à [0, 1].
        """
        if not self._dirty and self._smoothed is not None:
            return self._smoothed

        # Lissage gaussien (le cœur de la heatmap)
        smoothed = gaussian_filter(self._accumulator, sigma=self.sigma)

        # Normalisation entre 0 et 1
        max_val = smoothed.max()
        if max_val > 0:
            smoothed = smoothed / max_val
        else:
            smoothed = np.zeros_like(smoothed)

        self._smoothed = smoothed
        self._dirty = False
        return smoothed

    def get_colormap_image(self) -> np.ndarray:
        """
        Retourne la heatmap en image BGR colorisée (sans overlay).
        Utile pour sauvegarder la heatmap tout seule.
        """
        smoothed = self._compute_smoothed()
        gray = (smoothed * 255).astype(np.uint8)
        return cv2.applyColorMap(gray, self.colormap)

    def get_overlay(self, frame: np.ndarray) -> np.ndarray:
        """
        Superpose la heatmap colorisée sur la frame vidéo.

        Formule : output = (1-α) * frame + α * heatmap
        Les zones où l'accumulateur = 0 restent transparentes.
        """
        self._frame_counter += 1
        if self._frame_counter % self._update_interval == 0:
            self._dirty = True   # Forcer le recalcul périodiquement

        smoothed = self._compute_smoothed()
        gray = (smoothed * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(gray, self.colormap)

        # Masque : on n'applique l'overlay que là où il y a de l'activité
        mask = (gray > 5).astype(np.float32)
        mask_3ch = np.stack([mask, mask, mask], axis=-1)

        # Blend sélectif : transparence maximale dans les zones froides
        effective_alpha = self.alpha * mask_3ch
        result = ((1 - effective_alpha) * frame.astype(np.float32)
                  + effective_alpha * heatmap_colored.astype(np.float32))
        return result.astype(np.uint8)

    def get_static_heatmap(self, frame: np.ndarray) -> np.ndarray:
        """
        Retourne une image statique : frame grisée + heatmap pleine opacité.
        Idéal pour les exports et rapports.
        """
        gray_bg = cv2.cvtColor(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
        )
        # Réduire la luminosité du fond
        gray_bg = (gray_bg * 0.5).astype(np.uint8)

        smoothed = self._compute_smoothed()
        gray = (smoothed * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(gray, self.colormap)
        mask = (gray > 5)
        result = gray_bg.copy()
        result[mask] = heatmap_colored[mask]
        return result

    def save(self, path: str, frame: Optional[np.ndarray] = None):
        """
        Sauvegarde la heatmap finale.
        Si frame est fourni, sauvegarde l'image statique (fond grisé + heatmap).
        Sinon, sauvegarde uniquement la heatmap colorée.
        """
        if frame is not None:
            img = self.get_static_heatmap(frame)
        else:
            img = self.get_colormap_image()
        cv2.imwrite(str(path), img)
        print(f"[Heatmap] Image sauvegardée → {path}")

    def reset(self):
        """Remet l'accumulateur à zéro."""
        self._accumulator.fill(0)
        self._smoothed = None
        self._dirty = True

    @property
    def total_accumulated(self) -> float:
        """Somme totale de l'accumulateur (mesure d'activité globale)."""
        return float(self._accumulator.sum())
