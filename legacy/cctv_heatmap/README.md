#  CCTV Customer Behavior Tracking — Notre Guide Étape par Étape

## Architecture du projet de Fin d'Etde (PFe)

```
cctv_heatmap/
├── requirements.txt          ← Dépendances Python
├── main.py                   ← Pipeline principal (point d'entrée)
├── core/
│   ├── config.py             ← Configuration centralisée
│   ├── detector.py           ← YOLOv8 + ByteTrack (ÉTAPE 3)
│   ├── heatmap.py            ← Génération heatmap (ÉTAPE 5)
│   ├── metrics.py            ← Dwell time, comptages, score (ÉTAPE 4)
│   └── zone_manager.py       ← Annotation manuelle des zones (ÉTAPE 2)
└── utils/
    └── dashboard.py          ← Overlay vidéo temps réel (ÉTAPE 6)
```

---

##  ÉTAPE 0 — Installation


# Installer les dépendances
pip install -r requirements.txt

# YOLO11n télécharge automatiquement yolo11n.pt au premier lancement
```

---

##  ÉTAPE 1 — Comprendre le Pipeline de Notre Approche 

```
Vidéo CCTV
    │
    ▼
[1] Lecture frame par frame (OpenCV)
    │
    ▼
[2] Détection personnes (YOLO11n)
    │  → bbox (x1,y1,x2,y2) + confiance
    │
    ▼
[3] Tracking multi-objets (ByteTrack)
    │  → track_id stable entre frames
    │
    ├──────────────────────────────────────┐
    ▼                                      ▼
[4a] Mise à jour heatmap            [4b] Mise à jour métriques
     (accumulateur + gaussien)            ├─ Dwell time par personne
                                          ├─ Comptage par zone
                                          ├─ Interactions détectées
                                          └─ Score d'engagement
    │                                      │
    └───────────────┬──────────────────────┘
                    ▼
               [5] Composition visuelle
                   ├─ Frame originale
                   ├─ Overlay heatmap
                   ├─ Zones annotées
                   ├─ Boîtes + scores
                   └─ Dashboard panel
                    │
                    ▼
               [6] Sortie
                   ├─ Affichage temps réel
                   ├─ Vidéo annotée (.mp4)
                   ├─ Heatmap finale (.png)
                   └─ Métriques (.csv)
```

---

##  ÉTAPE 2 — Annotater les zones manuellement

```python
from core.zone_manager import ZoneAnnotator
import cv2

# Charger la première frame de ta vidéo
cap = cv2.VideoCapture("cctv.mp4")
ret, frame = cap.read()

# Lancer l'interface d'annotation
annotator = ZoneAnnotator(frame, zones_file="mes_zones.json")
zones = annotator.annotate()

# Dans la fenêtre :
#   Clic gauche : ajouter un point
#   N : valider la zone courante (≥3 points requis)
#   Z : annuler le dernier point
#   Q : terminer

print(f"{len(zones)} zones annotées :")
for z in zones:
    print(f"  [{z.zone_id}] {z.name} — {len(z.polygon)} points, {z.area_px:.0f} px²")
```

**Format JSON sauvegardé :**
```json
[
  {
    "zone_id": 0,
    "name": "Rayon Électronique",
    "polygon": [[120, 80], [400, 80], [400, 350], [120, 350]],
    "color_bgr": [255, 100, 100]
  }
]
```

---

##  ÉTAPE 3 — Détection + Tracking

```python
from core.detector import PersonDetectorTracker

detector = PersonDetectorTracker(
    model_path="yolo11n.pt",   # nano=rapide, s/m/l/x=plus précis
    confidence=0.35,
    device="cpu"               # ou "cuda" si GPU disponible
)

cap = cv2.VideoCapture("cctv.mp4")
while True:
    ret, frame = cap.read()
    if not ret: break

    # Une seule ligne pour détecter ET tracker
    detections = detector.process_frame(frame)

    for det in detections:
        print(f"  Track ID: {det.track_id}")
        print(f"  Boîte:    {det.bbox}")           # (x1, y1, x2, y2)
        print(f"  Position: {det.foot_point}")     # (fx, fy) = pied
        print(f"  Conf:     {det.confidence:.2f}")
```

**Pourquoi nos avons chisir les "foot points" ?**
> En CCTV avec vue du dessus ou oblique, le bas de la boîte englobante
> est la meilleure approximation de la position au sol d'une personne.
> C'est ce point qu'on utilise pour les zones et la heatmap.

---

##  ÉTAPE 4 — Métriques : Dwell Time, Zones & Engagement

### Dwell Time

```python
from core.metrics import MetricsEngine

metrics = MetricsEngine(zones=zones, fps=25.0)

# À chaque frame :
tracks = metrics.update(detections)

# Accéder au dwell time d'une piste
for track_id, track in tracks.items():
    print(f"ID {track_id}: {track.dwell_time_seconds:.1f}s dans le magasin")
    for zone in zones:
        t = track.zone_dwell_time(zone.zone_id)
        if t > 0:
            print(f"  └─ {zone.name}: {t:.1f}s")
```

### Comptage de customer par zone

```python
# Nombre de personnes actuellement dans chaque zone
zone_counts = metrics.zone_counts()
# → {0: 3, 1: 1, 2: 0}  (zone_id: nb_personnes)

total = metrics.total_customers
print(f"Total dans le magasin : {total}")
```

### Score d'engagement

```python
# Score = α·T + β·(1/D) + γ·I + δ·V
#
# T = dwell time normalisé     [0-1]  → reste longtemps → T élevé
# D = distance au centre zone  [0-1]  → proche du centre → 1/D élevé
# I = interactions normalisées [0-1]  → beaucoup d'arrêts → I élevé
# V = facteur vélocité         [0-1]  → marche lentement → V élevé
#
# Paramètre par défaut : α=0.40, β=0.20, γ=0.25, δ=0.15

scores = metrics.get_engagement_scores()
for track_id, score in scores.items():
    print(f"ID {track_id}:")
    print(f"  T={score.T_normalized:.2f}  D={score.D_proximity:.2f}  "
          f"I={score.I_normalized:.2f}  V={score.V_factor:.2f}")
    print(f"  → Score final : {score.final_score:.3f}  [{score.level}]")
```

### Personnaliser les poids

```python
from core.config import Config, EngagementConfig

cfg = Config()
cfg.engagement.alpha = 0.50   # Augmenter l'importance du temps passé
cfg.engagement.beta  = 0.15
cfg.engagement.gamma = 0.20
cfg.engagement.delta = 0.15

# Les scores high/medium/low
cfg.engagement.high_engagement_threshold   = 0.70
cfg.engagement.medium_engagement_threshold = 0.40
```

---

##  ÉTAPE 5 — Heatmap

```python
from core.heatmap import HeatmapGenerator
import cv2

heatmap = HeatmapGenerator(
    frame_shape=(720, 1280),
    sigma=25.0,           # Rayon de flou (px)
    alpha=0.60,           # Opacité overlay
    decay_factor=0.995,   # Décroissance temporelle (1=aucune)
)

cap = cv2.VideoCapture("cctv.mp4")
while True:
    ret, frame = cap.read()
    if not ret: break

    for det in detections:
        heatmap.add_point(*det.foot_point)

    # Option 1 : overlay temps réel
    frame_with_heatmap = heatmap.get_overlay(frame)

    # Option 2 : image statique (fond grisé + heatmap pleine opacité)
    static = heatmap.get_static_heatmap(frame)

cv2.waitKey(0)

# Sauvegarder
heatmap.save("heatmap_finale.png", frame)  # fond grisé + heatmap
```

**Paramètre sigma :**
| sigma | Effet |
|-------|-------|
| 10    | Points précis et définis |
| 25    | Équilibre recommandé |
| 50    | Zones très diffuses |

---

##  ÉTAPE 6 — Lancer le système complet

### Cas 1 : Vidéo CCTV enregistrée
```bash
python main.py --source cctv.mp4
```

### Cas 2 : Webcam en temps réel
```bash
python main.py --source 0
```

### Cas 3 : Flux RTSP (caméra IP)
```bash
python main.py --source rtsp://admin:pass@192.168.1.10:554/stream
```

### Cas 4 : Réutiliser des zones sauvegardées
```bash
python main.py --source cctv.mp4 --zones zones.json
```

### Cas 5 : GPU pour un traitement plus rapide
```bash
python main.py --source cctv.mp4 --device cuda --model yolov8s.pt
```

### Toutes les options
```
--source   : Chemin vidéo / 0 / rtsp://...
--zones    : Fichier JSON de zones (si déjà annotées)
--model    : Modèle YOLO (n=rapide, s, m, l, x=précis)
--output   : Dossier de sortie (défaut: output/)
--device   : cpu / cuda / mps
--no-display  : Mode headless (sans fenêtre)
--no-heatmap  : Désactiver la heatmap
```

---

##  Fichiers de sortie (output )

| Fichier | Description |
|---------|-------------|
| `output/output_tracked.mp4` | Vidéo annotée avec heatmap et dashboard |
| `output/heatmap_final.png` | Image statique heatmap finale |
| `output/zones.json` | Zones annotées manuellement |
| `output/metrics_summary.csv` | Métriques complètes par piste |

### Format du CSV de sortie
```csv
track_id, dwell_time_s, total_frames, interactions, avg_speed_px,
T, D, I, V, engagement_score, engagement_level,
zone_Caisse_s, zone_Electronique_s, zone_Alimentation_s
```

---

## Dépannage fréquent

| Problème | Solution |
|----------|----------|
| `ModuleNotFoundError: ultralytics` | `pip install ultralytics` |
| Détections trop nombreuses (faux positifs) | Augmenter `confidence` à 0.5+ |
| Personnes perdues rapidement | Augmenter `track_buffer` dans `TrackingConfig` |
| Heatmap trop diffuse | Réduire `sigma` (ex: 15) |
| Heatmap trop ponctuelle | Augmenter `sigma` (ex: 40) |
| GPU non utilisé | `--device cuda` et `pip install torch torchvision` |
| Vidéo trop lente à traiter | Utiliser `yolov8n` (nano) ou ajouter GPU |

---

## La formule du score d'engagement en détail

```
Score = α·T + β·(1/D) + γ·I + δ·V
        ──── composantes normalisées sur [0, 1] ────

T (Temps)        → track.dwell_time_seconds / MAX_DWELL (600s)
                   Plus la personne reste longtemps, plus T est élevé.

1/D (Proximité)  → décroissance exponentielle : 200 / distance_au_centre_zone
                   Plus la personne est proche du centre d'une zone, plus 1/D est élevé.

I (Interactions) → track.interaction_count / MAX_INTERACTIONS (20)
                   Chaque arrêt de 15+ frames = +1 interaction
                   Chaque changement de direction >45° = +1 interaction

V (Vélocité)     → 1 - (vitesse_moyenne / MAX_SPEED)
                   Personne immobile → V = 1.0
                   Personne qui court → V ≈ 0.0

Score final normalisé : divisé par (α + β + γ + δ) pour rester dans [0, 1]

Classification :
  ≥ 0.65 → "high"   (fort intérêt)
  ≥ 0.35 → "medium" (intérêt modéré)
  < 0.35 → "low"    (de passage)
```
