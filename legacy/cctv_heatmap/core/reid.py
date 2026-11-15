# ══════════════════════════════════════════════════════════════════════════════
# Re-Identification (Re-ID) — Récupération des IDs perdus pandant les occlusions
# ══════════════════════════════════════════════════════════════════════════════
#    Explication :
#       Quand une personne est occultée (ex : derrière un rayon), ByteTrack perd la piste.
#       À la réapparition → nouvel ID attribué → fausse augmentation du nombre de clients uniques.  
# PROBLÈME :
#   ByteTrack perd une piste quand la personne est occultée ou sort du cadre.
#   À la réapparition → nouvel ID. Résultat : 197 IDs pour 10 personnes réelles.
#
# SOLUTION — Re-ID par signature visuelle + position :
#   Pour chaque piste perdue, on mémorise :
#     • Sa dernière position (x, y)
#     • Sa taille (hauteur, largeur de la boîte)
#     • Son histogramme de couleur (apparence)
#     • Le timestamp de disparition
#
#   Quand une NOUVELLE piste apparaît, on vérifie si elle ressemble
#   à une piste perdue récemment → si oui, on réutilise l'ancien ID.
#
#   Le temps est exprimé en frames, jamais en horloge murale : un run
#   offline doit être reproductible (mêmes frames → mêmes décisions).
#
# CRITÈRES DE CORRESPONDANCE :
#   score = w_pos * (1 - dist_norm) + w_size * size_sim + w_color * color_sim
#   Si score > seuil → même personne → récupérer l'ancien ID

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class LostTrack:
    """Mémoire d'une piste perdue — gardée pendant max_age_frames frames."""
    original_id: int
    last_position: Tuple[float, float]   # (x, y) dernier point de pied
    last_bbox: Tuple[int, int, int, int] # (x1, y1, x2, y2)
    color_hist: np.ndarray               # Histogramme couleur HSV
    lost_frame: int                      # Index de frame de disparition (-1 = jamais perdue)
    height: float                        # Hauteur de la boîte (px)
    width: float                         # Largeur de la boîte (px)


class ReIDManager:
    """
    Gestionnaire de Re-Identification.

    Flux d'utilisation :
        reid = ReIDManager(fps=25)

        # Dans la boucle principale :
        final_id = reid.resolve(track_id, bbox, frame)

        # À chaque frame, signaler les IDs actifs :
        reid.update_active(active_ids)
    """

    def __init__(self,
                 fps: float = 25.0,
                 max_lost_age_seconds: float = 3.0,
                 match_threshold: float = 0.55,
                 max_distance_px: float = 150.0,
                 w_position: float = 0.45,
                 w_size: float = 0.25,
                 w_color: float = 0.30):
        """
        Args:
            fps                  : FPS de la vidéo
            max_lost_age_seconds : Temps max (s) pour récupérer un ID perdu
            match_threshold      : Score minimum pour considérer "même personne"
            max_distance_px      : Distance max (px) entre dernière pos et nouvelle
            w_position           : Poids de la similarité de position
            w_size               : Poids de la similarité de taille
            w_color              : Poids de la similarité de couleur
        """
        self.fps = max(fps, 1.0)
        self.max_age = max_lost_age_seconds
        # Fenêtre de récupération exprimée en frames : dépend du fps, pas de
        # l'horloge murale, donc reproductible en traitement offline.
        self.max_age_frames = max(1, int(round(max_lost_age_seconds * self.fps)))
        self._frame_idx: int = -1
        self.match_thresh = match_threshold
        self.max_dist = max_distance_px
        self.w_pos = w_position
        self.w_size = w_size
        self.w_color = w_color

        # {new_id → original_id} : mapping des IDs résolus
        self._id_map: Dict[int, int] = {}

        # IDs actifs dans la frame courante
        self._active_ids: set = set()

        # Pistes perdues récemment
        self._lost_tracks: Dict[int, LostTrack] = {}

        # Dernière boîte connue par ID résolu
        self._last_known: Dict[int, LostTrack] = {}

    # ── API principale ────────────────────────────────────────────────────────

    def resolve(self, raw_id: int, bbox: Tuple[int,int,int,int],
                frame: np.ndarray) -> int:
        """
        Résout le vrai ID d'une détection.

        Si raw_id est déjà connu → retourne l'ID résolu.
        Si raw_id est nouveau → cherche une piste perdue similaire.
        Si aucune correspondance → raw_id devient un nouvel ID original.

        Retourne l'ID final (stable).
        """
        # Si cet ID raw est déjà mappé → retourner directement
        if raw_id in self._id_map:
            resolved = self._id_map[raw_id]
            self._update_known(resolved, bbox, frame)
            return resolved

        # Nouvel ID détecté → chercher une piste perdue correspondante
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = float(y2)                   # Point de pied
        h  = float(y2 - y1)
        w  = float(x2 - x1)

        color_hist = self._compute_hist(frame, bbox)
        best_id, best_score = self._find_best_match(cx, cy, h, w, color_hist)

        if best_id is not None and best_score >= self.match_thresh:
            # Correspondance trouvée → réutiliser l'ancien ID
            self._id_map[raw_id] = best_id
            del self._lost_tracks[best_id]   # Plus perdu
            print(f"[ReID] ID {raw_id} → récupéré ID {best_id} "
                  f"(score={best_score:.2f})")
            self._update_known(best_id, bbox, frame)
            return best_id
        else:
            # Pas de correspondance → nouveau client
            self._id_map[raw_id] = raw_id
            self._update_known(raw_id, bbox, frame)
            return raw_id

    def update_active(self, active_raw_ids: set, frame_idx: Optional[int] = None):
        """
        À appeler à chaque frame avec les IDs bruts actifs.
        Détecte les pistes qui viennent de disparaître et les mémorise.

        Paramètres
        ----------
        active_raw_ids : IDs bruts visibles dans la frame courante
        frame_idx      : index de la frame courante. S'il est omis, un compteur
                         interne est incrémenté à chaque appel. Aucune horloge
                         murale n'est utilisée : le résultat ne dépend que de la
                         séquence de frames.
        """
        if frame_idx is None:
            self._frame_idx += 1
        else:
            self._frame_idx = int(frame_idx)

        # IDs résolus actuellement actifs
        active_resolved = {self._id_map[rid] for rid in active_raw_ids
                           if rid in self._id_map}

        # IDs qui étaient actifs et ne le sont plus → perdus
        for resolved_id, track in list(self._last_known.items()):
            if resolved_id not in active_resolved:
                if resolved_id not in self._lost_tracks:
                    self._lost_tracks[resolved_id] = LostTrack(
                        original_id=resolved_id,
                        last_position=track.last_position,
                        last_bbox=track.last_bbox,
                        color_hist=track.color_hist,
                        lost_frame=self._frame_idx,
                        height=track.height,
                        width=track.width,
                    )

        # Nettoyer les pistes perdues trop anciennes (en frames)
        expired = [oid for oid, lt in self._lost_tracks.items()
                   if self._frame_idx - lt.lost_frame > self.max_age_frames]
        for oid in expired:
            del self._lost_tracks[oid]

        self._active_ids = active_resolved

    # ── Méthodes internes ─────────────────────────────────────────────────────

    def _find_best_match(self, cx: float, cy: float,
                         h: float, w: float,
                         color_hist: np.ndarray) -> Tuple[Optional[int], float]:
        """Cherche la meilleure piste perdue correspondant à ces caractéristiques."""
        best_id    = None
        best_score = 0.0

        for oid, lost in self._lost_tracks.items():
            lx, ly = lost.last_position

            # ── Filtre distance ────────────────────────────────────────────────
            dist = np.sqrt((cx - lx)**2 + (cy - ly)**2) # caculer la distance eucludien
            if dist > self.max_dist:
                continue

            # ── Score position ─────────────────────────────────────────────────
            pos_score = 1.0 - (dist / self.max_dist)

            # ── Score taille ───────────────────────────────────────────────────
            h_ratio = min(h, lost.height) / max(h, lost.height, 1e-6)
            w_ratio = min(w, lost.width)  / max(w, lost.width,  1e-6)
            size_score = (h_ratio + w_ratio) / 2.0

            # ── Score couleur ──────────────────────────────────────────────────
            color_score = float(cv2.compareHist(
                color_hist, lost.color_hist, cv2.HISTCMP_CORREL
            ))
            color_score = max(0.0, color_score)

            # ── Score final ────────────────────────────────────────────────────
            score = (self.w_pos   * pos_score
                   + self.w_size  * size_score
                   + self.w_color * color_score)

            if score > best_score:
                best_score = score
                best_id    = oid

        return best_id, best_score

    def _compute_hist(self, frame: np.ndarray,
                      bbox: Tuple[int,int,int,int]) -> np.ndarray:
        """Calcule l'histogramme HSV de la région de la boîte (apparence)."""
        x1, y1, x2, y2 = bbox
        H, W = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)

        if x2 <= x1 or y2 <= y1:
            return np.zeros((16 * 8,), dtype=np.float32)

        roi  = frame[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8],
                             [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist.flatten()

    def _update_known(self, resolved_id: int,
                      bbox: Tuple[int,int,int,int],
                      frame: np.ndarray):
        """Met à jour la dernière position connue d'un ID résolu."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = float(y2)
        self._last_known[resolved_id] = LostTrack(
            original_id=resolved_id,
            last_position=(cx, cy),
            last_bbox=bbox,
            color_hist=self._compute_hist(frame, bbox),
            lost_frame=-1,
            height=float(y2 - y1),
            width=float(x2 - x1),
        )

    # ── Statistiques ──────────────────────────────────────────────────────────

    @property
    def unique_customers(self) -> int:
        """Nombre de clients UNIQUES vus (après Re-ID)."""
        return len(set(self._id_map.values()))

    @property
    def lost_count(self) -> int:
        """Nombre de pistes actuellement perdues en attente."""
        return len(self._lost_tracks)

    def get_resolved_id(self, raw_id: int) -> int:
        """Retourne l'ID résolu pour un ID brut."""
        return self._id_map.get(raw_id, raw_id)
