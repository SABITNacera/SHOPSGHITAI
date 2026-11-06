#----------------------------------------------
# ÉTAPE 1 — Configuration centrale
#---------------------------------------------


from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DetectionConfig:
    """Paramètres du modèle de détection YOLOv11."""
    model_path: str = "yolo11n.pt"        # 'n'=nano(rapide)
    confidence_threshold: float = 0.35    # Seuil de confiance (0-1)
    iou_threshold: float = 0.45           # Seuil NMS (Non-Maximum Suppression)
    person_class_id: int = 0              # Classe "person" dans COCO dataset
    device: str = "cpu"                   # "cpu" ou "cuda" ou "mps" (Apple)
    imgsz: int = 640                      # Taille d'entrée du modèle (pixels)


@dataclass
class TrackingConfig:
    """Paramètres du tracker ByteTrack (intégré dans Ultralytics)."""
    tracker_type: str = "bytetrack"       # "bytetrack" 
    track_high_thresh: float = 0.5        # Seuil détections haute confiance
    track_low_thresh: float = 0.1         # Seuil détections basse confiance
    new_track_thresh: float = 0.6         # Seuil création nouvelle piste
    track_buffer: int = 30                # Frames avant suppression (≈1s à 30fps)
    match_thresh: float = 0.8             # Seuil association IoU
    min_box_area: float = 10.0            # Surface minimale boîte (pixels²)


@dataclass
class HeatmapConfig:
    """Paramètres de génération de la heatmap."""
    gaussian_sigma: float = 25.0          # Rayon du flou gaussien (pixels)
    colormap: str = "jet"                 # Palette : 'jet','hot','plasma','viridis'
    alpha: float = 0.6                    # Transparence overlay sur la vidéo
    decay_factor: float = 0.995           # Décroissance temporelle (1=pas de décroissance)
    normalize_window: int = 300           # Normaliser sur les N dernières frames


# ══════════════════════════════════════════════════════════════════════════════
# ✅ MODIFIÉ — Dempster-Shafer Theory (DST)
#    Remplace : Score = α·T + β·(1/D) + γ·I + δ·V
#    Par      : Score = m_combiné({ENGAGED})
#                       via  m_T ⊕ m_D ⊕ m_I ⊕ m_V
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EngagementConfig:
    """
    Score d'engagement par la Théorie de Dempster-Shafer (DST).

    Cadre de discernement : Θ = { ENGAGED (E), NOT_ENGAGED (¬E) }

    Pour chaque source i avec valeur normalisée v_i ∈ [0,1] :
        m_i({E})  = r_i · v_i          ← croyance "engagé"
        m_i({¬E}) = r_i · (1 − v_i)   ← croyance "non engagé"
        m_i({Θ})  = 1 − r_i            ← ignorance / incertitude

    Règle de combinaison de Dempster (m1 ⊕ m2) :
        K          = m1(E)·m2(¬E) + m1(¬E)·m2(E)      ← conflit
        m(E)       = [m1(E)·m2(E) + m1(E)·m2(Θ) + m1(Θ)·m2(E)] / (1−K)
        m(¬E)      = [m1(¬E)·m2(¬E) + ...            ] / (1−K)
        m(Θ)       = m1(Θ)·m2(Θ) / (1−K)

    Score final = m_combiné({E})  après  m_T ⊕ m_D ⊕ m_I ⊕ m_V
    """

    # ── Fiabilités des 4 sources (0.0 – 1.0) ─────────────────────────────
    # Plus r est élevé → source considérée fiable
    r_T: float = 0.85   # T = Dwell time     (temps de séjour)
    r_D: float = 0.75   # D = Proximité      (1 / distance)
    r_I: float = 0.90   # I = Interaction    (arrêt binaire)
    r_V: float = 0.70   # V = Revisites      (fréquence passages)

    # ── Mode score ────────────────────────────────────────────────────────
    # False → score = m({E})                (croyance pure, recommandé)
    # True  → score = m({E}) + 0.5·m({Θ})  (probabilité pignistique, plus lisse)
    use_pignistic: bool = False

    # ── Seuils de classification (inchangés) ──────────────────────────────
    high_engagement_threshold:   float = 0.65   # HIGH   ≥ 0.65
    medium_engagement_threshold: float = 0.35   # MEDIUM ≥ 0.35  |  LOW < 0.35

    # ── Détection d'interaction (inchangé) ────────────────────────────────
    stop_speed_threshold:    float = 5.0    # px/frame en dessous = "arrêt"
    stop_min_frames:         int   = 15     # frames consécutives immobiles = I=1
    direction_change_angle:  float = 45.0  # degrés changement de direction

    # ── Calibration caméra ────────────────────────────────────────────────
    # Mesure : si une personne 170 cm fait 200 px → 200/1.7 ≈ 118 px/m
    pixels_per_meter: float = 100.0   # ← AJUSTE selon ta caméra

    # ── Normalisation (dénominateurs) ─────────────────────────────────────
    max_dwell_seconds: float = 300.0  # 5 min
    max_revisits:      float = 10.0
    max_distance_m:    float = 5.0


@dataclass
class ZoneConfig:
    """Configuration des zones annotées manuellement."""
    zone_alpha: float = 0.25              # Transparence de l'overlay de zone
    label_font_scale: float = 0.5        # Taille du texte de l'étiquette
    label_thickness: int = 1             # Épaisseur du texte de l'étiquette
    # Couleurs BGR par défaut pour les zones (cyclique)
    default_colors: List[Tuple] = field(default_factory=lambda: [
        (255, 100, 100),   # Bleu clair
        (100, 255, 100),   # Vert clair
        (100, 100, 255),   # Rouge clair
        (255, 255, 100),   # Cyan
        (255, 100, 255),   # Magenta
        (100, 255, 255),   # Jaune
    ])


@dataclass
class VideoConfig:
    """Paramètres de la vidéo source et de la sortie."""
    source: str = "cctv.mp4"             # Chemin vidéo ou 0 (webcam)
    output_path: str = "output/"         # Chemin dossier de sortie
    save_video: bool = True              # Enregistrer la vidéo annotée
    save_heatmap_image: bool = True      # Enregistrer la heatmap finale
    save_metrics_csv: bool = True        # Enregistrer les métriques CSV
    display_window: bool = True          # Afficher en temps réel
    fps_override: float = None           # None = utiliser FPS de la vidéo source


@dataclass
class Config:
    """Configuration globale — point d'entrée unique."""
    detection:   DetectionConfig   = field(default_factory=DetectionConfig)
    tracking:    TrackingConfig    = field(default_factory=TrackingConfig)
    heatmap:     HeatmapConfig     = field(default_factory=HeatmapConfig)
    engagement:  EngagementConfig  = field(default_factory=EngagementConfig)
    zones:       ZoneConfig        = field(default_factory=ZoneConfig)
    video:       VideoConfig       = field(default_factory=VideoConfig)


# ── Instance globale par défaut ───────────────────────────────────────────────
cfg = Config()