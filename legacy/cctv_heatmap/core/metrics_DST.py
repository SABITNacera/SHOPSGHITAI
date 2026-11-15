# ══════════════════════════════════════════════════════════════════════════════
# core/metrics.py
# MOTEUR DE MÉTRIQUES — Score d'engagement client
# ══════════════════════════════════════════════════════════════════════════════
#
# FORMULE : Dempster-Shafer Theory (DST)  — Théorie des fonctions de croyance
#
# CADRE DE DISCERNEMENT :
#   Θ = { E (ENGAGED), ¬E (NOT_ENGAGED) }
#   Ensemble puissance 2^Θ = { ∅, {E}, {¬E}, {E,¬E} }
#
# SOURCES D'ÉVIDENCE (4) :
#   m_T   — Temps de séjour   (dwell time normalisé)    fiabilité r=0.85
#   m_D   — Proximité produit (1/distance normalisée)   fiabilité r=0.75
#   m_I   — Interaction       (binaire 0/1)             fiabilité r=0.90
#   m_V   — Revisites         (fréquence normalisée)    fiabilité r=0.70
#
# MASSE DE BASE  (pour chaque source i, valeur v_i ∈ [0,1]) :
#   m_i({E})         = r_i · v_i               # croyance → engagé
#   m_i({¬E})        = r_i · (1 − v_i)         # croyance → non-engagé
#   m_i({E,¬E})      = 1 − r_i                 # ignorance / incertitude
#
# RÈGLE DE COMBINATION DE DEMPSTER  (m1 ⊕ m2) :
#   K = Σ_{B∩C=∅} m1(B)·m2(C)                 # facteur de conflit
#
#   (m1⊕m2)(A) = (1/(1−K)) · Σ_{B∩C=A} m1(B)·m2(C)   si K < 1
#
#   Pour Θ = {E, ¬E} :
#     num_E  = m1(E)·m2(E) + m1(E)·m2(Θ) + m1(Θ)·m2(E)
#     num_nE = m1(¬E)·m2(¬E) + m1(¬E)·m2(Θ) + m1(Θ)·m2(¬E)
#     num_Θ  = m1(Θ)·m2(Θ)
#     K      = m1(E)·m2(¬E) + m1(¬E)·m2(E)   # conflit
#
#     m(E)   = num_E  / (1 − K)
#     m(¬E)  = num_nE / (1 − K)
#     m(Θ)   = num_Θ  / (1 − K)
#
# SCORE FINAL :
#   score = m_combined({E})  ∈  [0, 1]
#   Pignistic probability = m(E) + 0.5·m(Θ)   (optionnel, plus lisse)
#
# CLASSIFICATION :
#   HIGH   ≥ 0.65
#   MEDIUM ≥ 0.35
#   LOW    < 0.35
#
# ══════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


# ─── Seuils classification ────────────────────────────────────────────────────
HIGH_THRESHOLD   = 0.65
MEDIUM_THRESHOLD = 0.35

# ─── Durée maximale pour normalisation ──────────────────────────────────────
MAX_DWELL_SECONDS   = 300.0   # 5 min
MAX_REVISITS        = 10.0
MAX_DISTANCE_METERS = 5.0

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DEMPSTER-SHAFER ENGINE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BPA:
    """Basic Probability Assignment (mass function).

    Attributes
    ----------
    E   : mass assignée à {ENGAGED}
    nE  : mass assignée à {NOT_ENGAGED}
    Θ   : mass assignée à {ENGAGED, NOT_ENGAGED}  (ignorance)
    """
    E  : float    # m({E})
    nE : float    # m({¬E})
    Th : float    # m(Θ)

    def __post_init__(self):
        total = self.E + self.nE + self.Th
        assert abs(total - 1.0) < 1e-6, f"BPA sum ≠ 1 : {total:.6f}"


def make_bpa(v: float, r: float) -> BPA:
    """Construit une BPA à partir d'une valeur normalisée v ∈ [0,1]
    et d'un coefficient de fiabilité r ∈ [0,1].

    Formules :
        m({E})   = r · v
        m({¬E})  = r · (1 − v)
        m(Θ)     = 1 − r        (incertitude résiduelle)
    """
    v  = float(np.clip(v, 0.0, 1.0))
    r  = float(np.clip(r, 0.0, 1.0))
    return BPA(E=r * v, nE=r * (1.0 - v), Th=1.0 - r)


def dempster_combine(m1: BPA, m2: BPA) -> BPA:
    """Règle de combination de Dempster : m1 ⊕ m2.

    Numérateurs (avant normalisation) :
        num_E  = m1(E)·m2(E) + m1(E)·m2(Θ) + m1(Θ)·m2(E)
        num_nE = m1(¬E)·m2(¬E) + m1(¬E)·m2(Θ) + m1(Θ)·m2(¬E)
        num_Θ  = m1(Θ)·m2(Θ)

    Conflit :
        K = m1(E)·m2(¬E) + m1(¬E)·m2(E)

    Normalisation :
        m(A) = num_A / (1 − K)

    Si K ≥ 1 (conflit total) → retourne BPA uniforme.
    """
    num_E  = m1.E  * m2.E  + m1.E  * m2.Th + m1.Th * m2.E
    num_nE = m1.nE * m2.nE + m1.nE * m2.Th + m1.Th * m2.nE
    num_Th = m1.Th * m2.Th
    K      = m1.E  * m2.nE + m1.nE * m2.E   # facteur de conflit

    if K >= 1.0 - 1e-9:
        # Conflit total → ignorance totale (BPA vacuous)
        return BPA(E=0.0, nE=0.0, Th=1.0)

    norm = 1.0 - K
    return BPA(
        E  = num_E  / norm,
        nE = num_nE / norm,
        Th = num_Th / norm,
    )


def dst_engagement_score(
    T_norm: float,   # dwell time normalisé  [0-1]
    D_norm: float,   # proximité normalisée  [0-1]  (1 = très proche)
    I_bin:  float,   # interaction binaire   {0, 1}
    V_norm: float,   # revisites normalisées [0-1]
    # Fiabilités des sources
    r_T: float = 0.85,
    r_D: float = 0.75,
    r_I: float = 0.90,
    r_V: float = 0.70,
    use_pignistic: bool = False,
) -> Tuple[float, Dict[str, float]]:
    """Calcule le score d'engagement par la théorie de Dempster-Shafer.

    Retourne
    --------
    score : float ∈ [0, 1]
        m_combinée({ENGAGED})   (ou probabilité pignistique si use_pignistic)
    details : dict
        Masses intermédiaires pour débogage / affichage.
    """
    # 1. Masses élémentaires par source
    bpa_T = make_bpa(T_norm, r_T)
    bpa_D = make_bpa(D_norm, r_D)
    bpa_I = make_bpa(I_bin,  r_I)
    bpa_V = make_bpa(V_norm, r_V)

    # 2. Combinaison itérative (T ⊕ D ⊕ I ⊕ V)
    combined = dempster_combine(bpa_T, bpa_D)
    combined = dempster_combine(combined, bpa_I)
    combined = dempster_combine(combined, bpa_V)

    # 3. Score = masse sur {E}
    if use_pignistic:
        # Probabilité pignistique : distribue Θ équitablement
        score = combined.E + 0.5 * combined.Th
    else:
        score = combined.E

    details = {
        # BPA individuelles
        "bpa_T_E":  bpa_T.E,  "bpa_T_nE": bpa_T.nE,  "bpa_T_Th": bpa_T.Th,
        "bpa_D_E":  bpa_D.E,  "bpa_D_nE": bpa_D.nE,  "bpa_D_Th": bpa_D.Th,
        "bpa_I_E":  bpa_I.E,  "bpa_I_nE": bpa_I.nE,  "bpa_I_Th": bpa_I.Th,
        "bpa_V_E":  bpa_V.E,  "bpa_V_nE": bpa_V.nE,  "bpa_V_Th": bpa_V.Th,
        # BPA combinée finale
        "m_E":  combined.E,
        "m_nE": combined.nE,
        "m_Th": combined.Th,
        "score": score,
    }
    return float(np.clip(score, 0.0, 1.0)), details


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DATACLASSES MÉTRIQUES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EngagementScore:
    """Score d'engagement calculé par DST pour un client.

    Noms compatibles avec dashboard.py :
        score.T      → dwell time normalisé
        score.D_inv  → proximité normalisée  (1/D)
        score.I      → interaction binaire
        score.V      → revisites normalisées
        score.track_id
        score.final_score
        score.level
    """
    final_score: float                  # m({ENGAGED}) combiné
    level:       str                    # "high" | "medium" | "low"

    # Identifiant piste (requis par dashboard.py)
    track_id:    int   = 0

    # Noms attendus par dashboard.py  ← PRIORITÉ
    T:     float = 0.0    # dwell time normalisé
    D_inv: float = 0.0    # proximité normalisée (= D_norm)
    I:     float = 0.0    # interaction binaire
    V:     float = 0.0    # revisites normalisées

    # Aliases internes DST (même valeurs)
    T_norm:  float = 0.0
    D_norm:  float = 0.0
    I_bin:   float = 0.0
    V_norm:  float = 0.0

    # Masses DST individuelles
    m_E:  float = 0.0
    m_nE: float = 0.0
    m_Th: float = 0.0

    # Confiance (1 − m_Θ)
    confidence: float = 0.0


@dataclass
class TrackMetrics:
    """Métriques accumulées pour une piste (client)."""
    track_id:          int
    # Temps
    frame_count:       int   = 0
    dwell_time_seconds: float = 0.0
    # Distance
    total_distance_px: float = 0.0
    positions:         List[Tuple[int, int]] = field(default_factory=list)
    bboxes:            List[Tuple]      = field(default_factory=list)   # ← AJOUTER
    appearances:       List[np.ndarray] = field(default_factory=list)   # ← AJOUTER
    # Zone
    current_zone:      Optional[str] = None
    zone_dwells:       Dict[str, float] = field(default_factory=dict)   # zone → secondes
    last_in_zone:      Dict[str, int]   = field(default_factory=dict)   # zone → frame_in
    # Interaction
    interaction_frames: int = 0
    is_interacting:    bool = False
    # Revisites
    revisit_count:     int  = 0
    visited_zones:     Set[str] = field(default_factory=set)
    zone_last_frames:  Dict[str, int] = field(default_factory=dict)
    # Suivi temporel : un ID ne doit compter qu'une fois par frame
    last_frame:        int  = -1
    # Engagement DST
    engagement:        Optional[EngagementScore] = None


def _classify(score: float) -> str:
    if score >= HIGH_THRESHOLD:   return "high"
    if score >= MEDIUM_THRESHOLD: return "medium"
    return "low"


# ─── Garde-fous de cohérence ──────────────────────────────────────────────────

# Un déplacement de pied supérieur à cette fraction de la hauteur de la boîte
# en une frame n'est pas une marche : c'est un saut d'ID (Re-ID / linker).
# On l'ignore au lieu de gonfler la distance parcourue.
MAX_STEP_BBOX_HEIGHTS = 2.0

# Une ré-entrée dans une zone n'est comptée comme revisite qu'après cette
# absence minimale. Sans ce délai, le point de pied qui oscille sur une
# frontière de zone générait des dizaines de fausses revisites.
MIN_REVISIT_GAP_SECONDS = 0.5


def dedupe_detections(detections):
    """Garde une seule détection par ``track_id`` et par frame.

    Le Re-ID et le linker peuvent attribuer le même ID résolu à plusieurs
    boîtes simultanées. Sans cette garde, chaque boîte incrémentait le dwell,
    la distance et les revisites, d'où des valeurs supérieures à la durée du
    clip (244 s pour un clip de 98 s). La boîte de plus haute confiance est
    conservée, dans l'ordre d'apparition.
    """
    best: Dict[int, object] = {}
    for det in detections:
        previous = best.get(det.track_id)
        if previous is None or det.confidence > previous.confidence:
            best[det.track_id] = det
    return list(best.values())


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MOTEUR DE MÉTRIQUES
# ══════════════════════════════════════════════════════════════════════════════

class MetricsEngine:
    """Calcule les métriques comportementales frame par frame.

    Paramètres
    ----------
    zones             : liste de zones (dicts avec "name" et "polygon")
    fps               : FPS de la vidéo source
    pixels_per_meter  : calibration caméra (px → m)
    interaction_frames: nb de frames d'arrêt pour considérer interaction
    use_pignistic     : utiliser la probabilité pignistique comme score
    r_T/r_D/r_I/r_V  : fiabilités DST des sources (0–1)
    """

    def __init__(
        self,
        zones,
        fps:                float = 25.0,
        pixels_per_meter:   float = 100.0,
        interaction_frames: int   = 20,
        use_pignistic:      bool  = False,
        r_T: float = 0.85,
        r_D: float = 0.75,
        r_I: float = 0.90,
        r_V: float = 0.70,
    ):
        self.zones              = zones or []
        self.fps                = max(fps, 1.0)
        self.min_revisit_gap_frames = max(1, round(MIN_REVISIT_GAP_SECONDS * self.fps))
        self.pixels_per_meter   = max(pixels_per_meter, 1.0)
        self.interaction_frames = interaction_frames
        self.use_pignistic      = use_pignistic
        self.r_T = r_T
        self.r_D = r_D
        self.r_I = r_I
        self.r_V = r_V

        self._tracks: Dict[int, TrackMetrics] = {}
        self._frame_idx = 0
        self.total_customers = 0

        # Vérification poids DST (informatif)
        print(f"[Metrics] DST fiabilités : r_T={r_T} r_D={r_D} r_I={r_I} r_V={r_V}")
        print(f"[Metrics] Mode score : {'pignistique' if use_pignistic else 'm(E) direct'}")

    # ── Mise à jour frame ─────────────────────────────────────────────────────

    def update(self, detections) -> Dict[int, TrackMetrics]:
        """Met à jour toutes les métriques pour la frame courante.

        Paramètres
        ----------
        detections : liste d'objets Detection
                     (attributs: track_id, bbox, centroid, foot_point, confidence)

        Retourne
        --------
        dict {track_id → TrackMetrics}
        """
        self._frame_idx += 1

        # Un ID = une seule détection par frame, même si le Re-ID ou le
        # linker ont produit des doublons.
        for det in dedupe_detections(detections):
            tid = det.track_id

            # Nouvelle piste
            if tid not in self._tracks:
                self._tracks[tid] = TrackMetrics(track_id=tid)
                self.total_customers += 1

            t = self._tracks[tid]
            previous_frame    = t.last_frame
            consecutive       = previous_frame == self._frame_idx - 1
            previous_position = t.positions[-1] if t.positions else None

            # Présence observée : une frame comptée au plus une fois par ID
            t.frame_count        += 1
            t.dwell_time_seconds  = t.frame_count / self.fps
            t.last_frame          = self._frame_idx

            # ── Distance ──────────────────────────────────────────────────────
            # Accumulée seulement entre deux frames consécutives (une occlusion
            # ne doit pas créer de téléportation) et sous le garde-fou de
            # vitesse : au-delà, c'est un saut d'ID, pas un déplacement.
            cx, cy = det.centroid
            step = 0.0
            if consecutive and previous_position is not None:
                px, py = previous_position
                step = float(np.hypot(cx - px, cy - py))
                bbox_height = max(float(det.bbox[3] - det.bbox[1]), 1.0)
                if step <= MAX_STEP_BBOX_HEIGHTS * bbox_height:
                    t.total_distance_px += step
            t.positions.append((cx, cy))
            if len(t.positions) > 50:
                t.positions = t.positions[-50:]
            t.bboxes.append(tuple(det.bbox))
            if len(t.bboxes) > 50:
                t.bboxes = t.bboxes[-50:]

            # ── Zones ─────────────────────────────────────────────────────────
            in_zone = None
            for zone in self.zones:
                # Compatibilité : zone peut être un dict OU un objet Zone
                if isinstance(zone, dict):
                    polygon = zone.get("polygon", zone.get("points", []))
                    zname   = zone.get("name", "Zone ?")
                else:
                    # Objet Zone (dataclass) — accès par attribut
                    polygon = getattr(zone, "polygon",
                              getattr(zone, "points", []))
                    zname   = getattr(zone, "name", "Zone ?")

                pts = np.array(polygon, dtype=np.int32)
                if len(pts) >= 3:
                    res = cv2.pointPolygonTest(
                        pts,
                        (float(det.foot_point[0]), float(det.foot_point[1])),
                        False
                    )
                    if res >= 0:
                        in_zone = zname
                        break
            t.current_zone = in_zone

            if in_zone:
                t.zone_dwells[in_zone] = t.zone_dwells.get(in_zone, 0.0) + 1.0 / self.fps
                previous_seen = t.zone_last_frames.get(in_zone)
                if in_zone not in t.visited_zones:
                    t.visited_zones.add(in_zone)   # première entrée : pas une revisite
                elif (previous_seen is not None
                      and self._frame_idx - previous_seen >= self.min_revisit_gap_frames):
                    t.revisit_count += 1           # ré-entrée après une absence réelle
                t.zone_last_frames[in_zone] = self._frame_idx

            # ── Interaction ───────────────────────────────────────────────────
            # Critère : personne "arrêtée" → déplacement < 5 px sur dernier tour.
            # On ne compare que deux frames consécutives observées.
            if consecutive and previous_position is not None:
                if step < 5.0:
                    t.interaction_frames += 1
                else:
                    t.interaction_frames = max(0, t.interaction_frames - 1)
            t.is_interacting = t.interaction_frames >= self.interaction_frames

            # ── Score DST ─────────────────────────────────────────────────────
            t.engagement = self._compute_dst_score(t)

        return self._tracks

    # ── Calcul DST par piste ──────────────────────────────────────────────────

    def _compute_dst_score(self, t: TrackMetrics) -> EngagementScore:
        """Calcule le score d'engagement DST pour une piste."""

        # 1. Normalisation T (dwell time)
        T_norm = min(t.dwell_time_seconds / MAX_DWELL_SECONDS, 1.0)

        # 2. Normalisation D (proximité = 1 / distance_m)
        dist_m = t.total_distance_px / self.pixels_per_meter
        if dist_m < 1e-3:
            D_norm = 1.0
        else:
            D_norm = min(1.0 / dist_m, 1.0)

        # 3. Interaction binaire
        I_bin = 1.0 if t.is_interacting else 0.0

        # 4. Normalisation V (revisites)
        V_norm = min(t.revisit_count / MAX_REVISITS, 1.0)

        # 5. Score DST
        score, details = dst_engagement_score(
            T_norm, D_norm, I_bin, V_norm,
            r_T=self.r_T, r_D=self.r_D,
            r_I=self.r_I, r_V=self.r_V,
            use_pignistic=self.use_pignistic,
        )

        return EngagementScore(
            final_score = score,
            level       = _classify(score),
            track_id    = t.track_id,
            # Noms dashboard.py
            T     = T_norm,
            D_inv = D_norm,
            I     = I_bin,
            V     = V_norm,
            # Aliases internes DST
            T_norm = T_norm,
            D_norm = D_norm,
            I_bin  = I_bin,
            V_norm = V_norm,
            # Masses DST
            m_E  = details["m_E"],
            m_nE = details["m_nE"],
            m_Th = details["m_Th"],
            confidence = 1.0 - details["m_Th"],
        )

    # ── Accesseurs ────────────────────────────────────────────────────────────

    def zone_counts(self) -> Dict[str, int]:
        """Nombre de clients actuellement dans chaque zone (frame courante)."""
        counts: Dict[str, int] = {}
        for t in self._tracks.values():
            if t.current_zone and t.last_frame == self._frame_idx:
                counts[t.current_zone] = counts.get(t.current_zone, 0) + 1
        return counts

    def zone_dwell_times(self) -> Dict[str, float]:
        """Temps de séjour moyen (secondes) par zone."""
        totals:  Dict[str, float] = {}
        visitor_counts: Dict[str, int] = {}
        for t in self._tracks.values():
            for zone, secs in t.zone_dwells.items():
                totals[zone]          = totals.get(zone, 0.0) + secs
                visitor_counts[zone]  = visitor_counts.get(zone, 0) + 1
        return {z: totals[z] / visitor_counts[z]
                for z in totals if visitor_counts[z] > 0}

    def get_engagement_scores(self) -> Dict[int, EngagementScore]:
        """Score DST pour toutes les pistes actives."""
        return {
            tid: t.engagement
            for tid, t in self._tracks.items()
            if t.engagement is not None
        }

    def get_all_tracks(self) -> Dict[int, TrackMetrics]:
        return dict(self._tracks)

    # ── Export CSV ────────────────────────────────────────────────────────────

    def export_summary(self, filepath: str) -> None:
        """Exporte le résumé complet (métriques + DST) en CSV."""
        rows = []
        for tid, t in sorted(self._tracks.items()):
            eng = t.engagement
            row: Dict = {
                "track_id":          tid,
                "dwell_time_s":      round(t.dwell_time_seconds, 2),
                "distance_m":        round(t.total_distance_px / self.pixels_per_meter, 2),
                "revisits":          t.revisit_count,
                # Composantes normalisées
                "T_norm":            round(eng.T_norm,  4) if eng else 0,
                "D_norm":            round(eng.D_norm,  4) if eng else 0,
                "I_bin":             int(eng.I_bin)         if eng else 0,
                "V_norm":            round(eng.V_norm,  4) if eng else 0,
                # Masses DST
                "m_E":               round(eng.m_E,   4) if eng else 0,
                "m_nE":              round(eng.m_nE,  4) if eng else 0,
                "m_Theta":           round(eng.m_Th,  4) if eng else 0,
                "dst_confidence":    round(eng.confidence, 4) if eng else 0,
                # Score final
                "engagement_score":  round(eng.final_score, 4) if eng else 0,
                "engagement_level":  eng.level if eng else "low",
            }
            # Dwell par zone
            for zone in self.zones:
                if isinstance(zone, dict):
                    zname = zone.get("name", "zone")
                else:
                    zname = getattr(zone, "name", "zone")
                row[f"zone_{zname}_dwell_s"] = round(
                    t.zone_dwells.get(zname, 0.0), 2)
            rows.append(row)

        if not rows:
            print("[Metrics] Aucune piste à exporter.")
            return

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        print(f"[Metrics] Export CSV → {filepath}  ({len(rows)} pistes)")
        print(f"  Formule : DST  m(E) = Dempster_combine(m_T ⊕ m_D ⊕ m_I ⊕ m_V)")
        print(f"  Fiabilités : r_T={self.r_T}  r_D={self.r_D}  "
              f"r_I={self.r_I}  r_V={self.r_V}")

        # Affichage terminal
        header = (f" {'track_id':>8}  {'dwell_s':>8}  {'dist_m':>7}  "
                  f"{'revisits':>8}  {'m(E)':>6}  {'m(¬E)':>6}  "
                  f"{'m(Θ)':>6}  {'score':>7}  {'level':>8}")
        print(header)
        print("-" * len(header))
        for r in rows:
            print(f" {r['track_id']:>8}  {r['dwell_time_s']:>8.2f}  "
                  f"{r['distance_m']:>7.2f}  {r['revisits']:>8}  "
                  f"{r['m_E']:>6.3f}  {r['m_nE']:>6.3f}  "
                  f"{r['m_Theta']:>6.3f}  {r['engagement_score']:>7.4f}  "
                  f"{r['engagement_level']:>8}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — DEMO STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import textwrap

    print("\n" + "="*70)
    print("  📊 DÉMO DEMPSTER-SHAFER — Calcul score engagement")
    print("="*70)

    # Exemple : 3 profils clients
    profiles = [
        ("Client A — très engagé",
         dict(T_norm=0.80, D_norm=0.90, I_bin=1.0, V_norm=0.70)),
        ("Client B — engagement moyen",
         dict(T_norm=0.40, D_norm=0.50, I_bin=0.0, V_norm=0.30)),
        ("Client C — passage rapide",
         dict(T_norm=0.05, D_norm=0.20, I_bin=0.0, V_norm=0.00)),
    ]

    for name, vals in profiles:
        score, details = dst_engagement_score(**vals)
        level = _classify(score)
        print(f"\n  {name}")
        print(f"    Entrées  : T={vals['T_norm']:.2f}  D={vals['D_norm']:.2f}  "
              f"I={vals['I_bin']:.0f}  V={vals['V_norm']:.2f}")
        print(f"    m(E)={details['m_E']:.4f}  "
              f"m(¬E)={details['m_nE']:.4f}  "
              f"m(Θ)={details['m_Th']:.4f}")
        print(f"    ➜  Score DST = {score:.4f}   Level = {level.upper()}")

    print("\n" + "="*70)
    print("  Formule : m(E) = Dempster_combine(m_T ⊕ m_D ⊕ m_I ⊕ m_V)")
    print("  Avantage DST : gère l'incertitude (m_Θ) et le conflit entre sources")
    print("="*70 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — ALIASES DE COMPATIBILITÉ
# ══════════════════════════════════════════════════════════════════════════════
# dashboard.py et autres modules importent peut-être l'ancien nom "TrackHistory"
# Ces aliases assurent la compatibilité sans modifier dashboard.py

TrackHistory = TrackMetrics          # ancien nom → nouveau nom DST
