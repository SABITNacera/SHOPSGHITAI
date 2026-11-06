# ══════════════════════════════════════════════════════════════════════════════
# core/tracklet_linking.py
# TRACKLET LINKING — Liaison de fragments de trajectoires
# ══════════════════════════════════════════════════════════════════════════════
#
# PRINCIPE :
#   Un "tracklet" est un fragment de trajectoire continue d'un client.
#   Quand un client disparaît longtemps (occlusion longue > 3s), le Re-ID
#   échoue. Le Tracklet Linking relie ces fragments en construisant un
#   graphe coût-minimal entre tracklets terminés et tracklets naissants.
#
# ALGORITHME :
#   1. Collecter tous les tracklets terminés (T_ended)
#   2. Collecter tous les nouveaux tracklets (T_new)
#   3. Construire matrice de coût C[i,j] entre chaque paire
#   4. Résoudre avec l'algorithme Hongrois (scipy.linear_sum_assignment)
#   5. Fusionner les paires dont le coût < seuil
#
# COÛT DE LIAISON (3 composantes) :
#   cost = w_pos  × dist_position_normalisée
#        + w_app  × (1 - similarité_apparence)
#        + w_time × pénalité_temporelle
#
# INTÉGRATION :
#   Fonctionne EN COMPLÉMENT de reid.py (fenêtres temporelles différentes)
#   reid.py        → occlusions courtes  (< 3s)
#   tracklet_link  → occlusions longues  (3s – 30s)
#
# UTILISATION :
#   from core.tracklet_linking import TrackletLinker
#   linker = TrackletLinker(fps=25.0)
#
#   # Dans la boucle frame :
#   linker.update(frame_idx, detections)
#   mapping = linker.get_id_mapping()   # {new_id → original_id}
# ══════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[TrackletLinker] scipy absent — pip install scipy")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — STRUCTURES DE DONNÉES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Tracklet:
    """
    Fragment de trajectoire d'un client.

    Attributes
    ----------
    track_id      : identifiant unique de la piste
    start_frame   : frame de début
    end_frame     : frame de fin (None = actif)
    positions     : liste (cx, cy) centroides
    bboxes        : liste (x1,y1,x2,y2) boîtes
    appearances   : liste de descripteurs couleur (histogrammes BGR)
    mean_position : position moyenne (cx, cy)
    last_position : dernière position connue
    mean_size     : (w, h) taille moyenne
    is_active     : True si encore visible
    linked_to     : ID du tracklet suivant si ce fragment a servi à lier
    """
    track_id:     int
    start_frame:  int
    end_frame:    Optional[int]       = None
    positions:    List[Tuple]         = field(default_factory=list)
    bboxes:       List[Tuple]         = field(default_factory=list)
    appearances:  List[np.ndarray]    = field(default_factory=list)
    mean_position: Tuple[float,float] = (0.0, 0.0)
    last_position: Tuple[float,float] = (0.0, 0.0)
    mean_size:    Tuple[float,float]  = (0.0, 0.0)
    is_active:    bool                = True
    linked_to:    Optional[int]       = None


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DESCRIPTEUR D'APPARENCE
# ══════════════════════════════════════════════════════════════════════════════

def compute_color_histogram(
    frame: np.ndarray,
    bbox:  Tuple[int,int,int,int],
    bins:  int = 16,
) -> np.ndarray:
    """
    Calcule un histogramme couleur BGR normalisé de la ROI.

    Paramètres
    ----------
    frame : image BGR (H, W, 3)
    bbox  : (x1, y1, x2, y2)
    bins  : nombre de bins par canal

    Retourne
    --------
    np.ndarray de taille (bins*3,) normalisé [0,1]
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w-1))
    y1 = max(0, min(y1, h-1))
    x2 = max(x1+1, min(x2, w))
    y2 = max(y1+1, min(y2, h))

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return np.zeros(bins * 3, dtype=np.float32)

    hist = []
    for ch in range(3):
        h_ch = cv2.calcHist([roi], [ch], None, [bins], [0, 256])
        hist.append(h_ch.flatten())

    hist_concat = np.concatenate(hist).astype(np.float32)
    norm = hist_concat.sum()
    return hist_concat / (norm + 1e-6)


def appearance_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """
    Similarité entre deux histogrammes (méthode Bhattacharyya inversée).
    Retourne 1.0 = identiques, 0.0 = totalement différents.
    """
    if h1 is None or h2 is None or len(h1) == 0 or len(h2) == 0:
        return 0.5  # neutre si pas de descripteur

    # Coefficient de Bhattacharyya : 0 = identique, 1 = différent
    bc = cv2.compareHist(
        h1.astype(np.float32),
        h2.astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA
    )
    return float(np.clip(1.0 - bc, 0.0, 1.0))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — TRACKLET LINKER
# ══════════════════════════════════════════════════════════════════════════════

class TrackletLinker:
    """
    Lie les fragments de trajectoires (tracklets) interrompus par
    des occlusions longues.

    Paramètres
    ----------
    fps              : FPS de la vidéo
    min_gap_frames   : gap minimum (frames) avant de tenter un link
    max_gap_frames   : gap maximum (frames) pour tenter un link (30s défaut)
    cost_threshold   : seuil de coût en dessous duquel on lie (0-1)
    w_pos            : poids distance spatiale
    w_app            : poids similarité apparence
    w_time           : poids pénalité temporelle
    max_dist_px      : distance spatiale max autorisée (pixels)
    """

    def __init__(
        self,
        fps:            float = 25.0,
        min_gap_frames: int   = 30,    # 1.2s à 25fps
        max_gap_frames: int   = 750,   # 30s à 25fps
        cost_threshold: float = 0.45,
        w_pos:          float = 0.50,
        w_app:          float = 0.35,
        w_time:         float = 0.15,
        max_dist_px:    float = 300.0,
    ):
        self.fps             = max(fps, 1.0)
        self.min_gap_frames  = min_gap_frames
        self.max_gap_frames  = max_gap_frames
        self.cost_threshold  = cost_threshold
        self.w_pos           = w_pos
        self.w_app           = w_app
        self.w_time          = w_time
        self.max_dist_px     = max_dist_px

        # Stockage
        self._active:   Dict[int, Tracklet] = {}   # track_id → Tracklet actif
        self._ended:    List[Tracklet]       = []   # tracklets terminés
        self._mapping:  Dict[int, int]       = {}   # new_id → original_id
        self._frame_idx: int = 0

        print(f"[TrackletLinker] Init — gap [{min_gap_frames}–{max_gap_frames}] frames  "
              f"seuil={cost_threshold}  w=({w_pos},{w_app},{w_time})")

    # ── Mise à jour frame ─────────────────────────────────────────────────────

    def update(
        self,
        frame_idx:  int,
        detections: list,
        frame:      Optional[np.ndarray] = None,
    ) -> Dict[int, int]:
        """
        Met à jour l'état des tracklets pour la frame courante.

        Paramètres
        ----------
        frame_idx  : index de la frame courante
        detections : liste d'objets Detection (track_id, bbox)
        frame      : image BGR pour calcul descripteurs (optionnel)

        Retourne
        --------
        dict {new_track_id → original_track_id}  (mapping actif)
        """
        self._frame_idx = frame_idx
        current_ids = {det.track_id for det in detections}

        # ── 1. Terminer les tracklets disparus ───────────────────────────────
        ended_ids = set(self._active.keys()) - current_ids
        for tid in ended_ids:
            t = self._active.pop(tid)
            t.end_frame  = frame_idx - 1
            t.is_active  = False
            self._ended.append(t)

        # ── 2. Mettre à jour / créer tracklets actifs ────────────────────────
        for det in detections:
            tid  = det.track_id
            bbox = det.bbox
            cx, cy = det.centroid

            # Descripteur apparence
            app = None
            if frame is not None:
                app = compute_color_histogram(frame, bbox)

            if tid not in self._active:
                # Nouveau tracklet
                t = Tracklet(track_id=tid, start_frame=frame_idx)
                self._active[tid] = t
            else:
                t = self._active[tid]

            t.positions.append((cx, cy))
            t.bboxes.append(bbox)
            if app is not None:
                t.appearances.append(app)

            # Mettre à jour statistiques
            t.last_position = (cx, cy)
            if t.positions:
                t.mean_position = (
                    float(np.mean([p[0] for p in t.positions])),
                    float(np.mean([p[1] for p in t.positions])),
                )
            if t.bboxes:
                widths  = [b[2]-b[0] for b in t.bboxes]
                heights = [b[3]-b[1] for b in t.bboxes]
                t.mean_size = (float(np.mean(widths)), float(np.mean(heights)))

        # ── 3. Lancer le linking périodiquement (toutes les 60 frames) ───────
        if frame_idx % 60 == 0 and self._ended:  # linking toutes les 60 frames
            self._run_linking(frame_idx)

        # ── 4. Nettoyer les tracklets trop anciens ───────────────────────────
        self._prune_old_tracklets(frame_idx)

        return dict(self._mapping)

    # ── Algorithme de linking ─────────────────────────────────────────────────

    def _run_linking(self, current_frame: int):
        """Lance l'algorithme de linking Hongrois."""
        if not SCIPY_AVAILABLE:
            return

        # Candidats "terminés" dans la fenêtre temporelle
        candidates_ended = [
            t for t in self._ended
            if t.linked_to is None
            and t.end_frame is not None
            and (current_frame - t.end_frame) >= self.min_gap_frames
            and (current_frame - t.end_frame) <= self.max_gap_frames
        ]

        # Candidats "nouveaux" actifs (démarrés récemment)
        candidates_new = [
            t for t in self._active.values()
            if t.start_frame >= (current_frame - self.max_gap_frames)
            and t.track_id not in self._mapping
        ]

        if not candidates_ended or not candidates_new:
            return

        n_ended = len(candidates_ended)
        n_new   = len(candidates_new)

        # ── Matrice de coût ───────────────────────────────────────────────────
        cost_matrix = np.full((n_ended, n_new), fill_value=1e6, dtype=np.float64)

        for i, t_end in enumerate(candidates_ended):
            for j, t_new in enumerate(candidates_new):
                cost_matrix[i, j] = self._compute_cost(t_end, t_new, current_frame)

        # ── Algorithme Hongrois ───────────────────────────────────────────────
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        n_links = 0
        for r, c in zip(row_ind, col_ind):
            cost = cost_matrix[r, c]
            if cost >= self.cost_threshold:
                continue

            t_end = candidates_ended[r]
            t_new = candidates_new[c]

            # Résoudre la chaîne de mapping (protégée contre les cycles / self-loop)
            original_id = self.resolve_id(t_end.track_id)

            # ── SÉCURITÉS ANTI-BLOCAGE ───────────────────────────────────────
            # 1. Interdire les self-links (ex: ID 6 → ID 6)
            if original_id == t_new.track_id:
                continue

            # 2. Le nouveau tracklet ne doit pas déjà être mappé
            if t_new.track_id in self._mapping:
                continue

            # ── Enregistrer le lien ──────────────────────────────────────────
            self._mapping[t_new.track_id] = original_id

            # Marquer l'ANCIEN fragment comme consommé (il a servi à lier)
            t_end.linked_to = t_new.track_id

            # IMPORTANT : on NE fait PLUS  t_new.linked_to = original_id
            # sinon le nouveau fragment, une fois terminé, serait exclu des
            # futurs candidates_ended (car linked_to != None) et la chaîne
            # s'arrêterait après un seul link.

            n_links += 1
            gap = t_new.start_frame - t_end.end_frame
            print(f"[TrackletLinker] Lien : ID {t_new.track_id} → "
                  f"ID {original_id}  (coût={cost:.3f}  "
                  f"gap={gap} frames)")

        if n_links > 0:
            print(f"[TrackletLinker] Frame {current_frame} : "
                  f"{n_links} lien(s) créé(s)")

    # ── Calcul du coût entre 2 tracklets ─────────────────────────────────────

    def _compute_cost(
        self,
        t_ended: Tracklet,
        t_new:   Tracklet,
        current_frame: int,
    ) -> float:
        """
        Coût de liaison entre t_ended (terminé) et t_new (actif).

        cost = w_pos × dist_pos_norm
             + w_app × (1 − sim_apparence)
             + w_time × penalite_temporelle

        Retourne 1e6 si la liaison est impossible.
        """

        # ── Cohérence temporelle ──────────────────────────────────────────────
        if t_ended.end_frame is None:
            return 1e6

        gap = t_new.start_frame - t_ended.end_frame
        if gap < self.min_gap_frames or gap > self.max_gap_frames:
            return 1e6

        # t_new doit démarrer APRÈS t_ended
        if t_new.start_frame <= t_ended.end_frame:
            return 1e6

        # ── Distance spatiale ─────────────────────────────────────────────────
        lx, ly = t_ended.last_position
        nx, ny = t_new.positions[0] if t_new.positions else t_new.mean_position

        dist_px = float(np.hypot(nx - lx, ny - ly))
        if dist_px > self.max_dist_px:
            return 1e6

        dist_norm = min(dist_px / self.max_dist_px, 1.0)

        # ── Similarité apparence ──────────────────────────────────────────────
        if t_ended.appearances and t_new.appearances:
            app_end = np.mean(t_ended.appearances[-3:], axis=0)  # moyenne 3 derniers
            app_new = np.mean(t_new.appearances[:3],   axis=0)   # moyenne 3 premiers
            sim_app = appearance_similarity(app_end, app_new)
        else:
            sim_app = 0.5  # neutre

        cost_app = 1.0 - sim_app

        # ── Pénalité temporelle ───────────────────────────────────────────────
        time_penalty = min(gap / self.max_gap_frames, 1.0)

        # ── Coût final ────────────────────────────────────────────────────────
        cost = (self.w_pos  * dist_norm
              + self.w_app  * cost_app
              + self.w_time * time_penalty)

        return float(np.clip(cost, 0.0, 1.0))

    # ── Accesseurs ────────────────────────────────────────────────────────────

    def get_id_mapping(self) -> Dict[int, int]:
        """
        Retourne le mapping complet {new_id → original_id}.
        À utiliser dans main.py pour résoudre les IDs.
        """
        return dict(self._mapping)

    def resolve_id(self, track_id: int) -> int:
        """
        Résout l'ID original d'un track_id (suit la chaîne de mapping).

        Exemple :
            ID 42 → 15 → 7  →  resolve_id(42) = 7

        Protégé contre les cycles éventuels grâce au set 'visited'.
        """
        original = track_id
        visited  = set()
        while original in self._mapping and original not in visited:
            visited.add(original)
            original = self._mapping[original]
        return original

    def get_stats(self) -> Dict:
        """Statistiques du linker."""
        return {
            "active_tracklets":  len(self._active),
            "ended_tracklets":   len(self._ended),
            "links_created":     len(self._mapping),
            "unique_persons":    len(set(self._mapping.values())),
        }

    # ── Nettoyage ─────────────────────────────────────────────────────────────

    def _prune_old_tracklets(self, current_frame: int):
        """Supprime les tracklets terminés trop anciens (> max_gap_frames × 2)."""
        limit = current_frame - self.max_gap_frames * 2
        self._ended = [
            t for t in self._ended
            if t.end_frame is None or t.end_frame >= limit
        ]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — INTÉGRATION DANS main.py
# ══════════════════════════════════════════════════════════════════════════════

INTEGRATION_GUIDE = """
# ── INTÉGRATION DANS main.py ──────────────────────────────────────────────────

# ÉTAPE 3 — Initialisation (avant la boucle) :
from core.tracklet_linking import TrackletLinker

linker = TrackletLinker(
    fps            = fps,
    min_gap_frames = int(fps * 1.5),   # 1.5s
    max_gap_frames = int(fps * 30),    # 30s
    cost_threshold = 0.45,
    w_pos          = 0.50,
    w_app          = 0.35,
    w_time         = 0.15,
    max_dist_px    = 300.0,
)

# ÉTAPE 4 — Dans la boucle, APRÈS Re-ID, AVANT métriques :
linking_map = linker.update(frame_idx, detections, frame)

# Résoudre les IDs avec le mapping
for det in detections:
    resolved = linker.resolve_id(det.track_id)
    if resolved != det.track_id:
        print(f"[Link] ID {det.track_id} → {resolved}")
        det = Detection(
            track_id   = resolved,
            bbox       = det.bbox,
            centroid   = det.centroid,
            foot_point = det.foot_point,
            confidence = det.confidence,
        )

# Afficher stats (toutes les 100 frames) :
if frame_idx % 100 == 0:
    stats = linker.get_stats()
    print(f"[Link] Actifs={stats['active_tracklets']}  "
          f"Terminés={stats['ended_tracklets']}  "
          f"Liens={stats['links_created']}")
"""


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — TEST STANDALONE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    print("\n" + "="*70)
    print("  TEST TRACKLET LINKING")
    print("="*70)
    print(f"  scipy disponible : {SCIPY_AVAILABLE}")

    linker = TrackletLinker(fps=25.0, min_gap_frames=5, max_gap_frames=100)

    # Simuler 3 profils :
    # - Client A : frames 0-50 (ID=1), puis réapparaît frame 70 (ID=10)
    # - Client B : frames 0-30 (ID=2), disparaît
    # - Client C : frames 5-80 (ID=3), continu

    class MockDet:
        def __init__(self, tid, cx, cy, bbox):
            self.track_id = tid
            self.centroid = (cx, cy)
            self.foot_point = (cx, cy+50)
            self.bbox = bbox
            self.confidence = 0.8

    print("\n  Simulation 120 frames...")
    for f in range(120):
        dets = []

        # Client A (ID=1) : frames 0-50
        if 0 <= f <= 50:
            dets.append(MockDet(1, 200+f, 300, (180+f, 260, 220+f, 340)))

        # Client A revient (ID=10) : frames 70-120 (même zone)
        if 70 <= f <= 120:
            dets.append(MockDet(10, 255+f-70, 305, (235+f-70, 265, 275+f-70, 345)))

        # Client B (ID=2) : frames 0-30
        if 0 <= f <= 30:
            dets.append(MockDet(2, 400, 200+f, (380, 180+f, 420, 220+f)))

        # Client C (ID=3) : frames 5-80
        if 5 <= f <= 80:
            dets.append(MockDet(3, 100+f*2, 150, (90+f*2, 130, 110+f*2, 170)))

        mapping = linker.update(f, dets)

    stats = linker.get_stats()
    print(f"\n  Résultats :")
    print(f"    Tracklets actifs  : {stats['active_tracklets']}")
    print(f"    Tracklets terminés: {stats['ended_tracklets']}")
    print(f"    Liens créés       : {stats['links_created']}")
    print(f"\n  Mapping final : {linker.get_id_mapping()}")
    print(f"  resolve_id(10) = {linker.resolve_id(10)}  (attendu: 1)")

    print("\n" + "="*70)
    print("  GUIDE D'INTÉGRATION main.py :")
    print("="*70)
    print(INTEGRATION_GUIDE)