# Architecture générale de ShopSight AI

Cette page décrit l'architecture du produit livré dans `src/shopsight/` : les
composants, leur rôle, leurs entrées et sorties, et les interactions qui les
relient. La figure est générée par `scripts/make_architecture_figure.py` et
versionnée dans `docs/figures/` (PNG pour le README et le rapport, SVG pour une
retouche vectorielle).

![Architecture générale de ShopSight AI](figures/architecture.png)

> Version vectorielle : [`figures/architecture.svg`](figures/architecture.svg).

## Vue d'ensemble

ShopSight AI est un pipeline **offline** : il traite une vidéo CCTV déjà
enregistrée, avec un plan de zones, et écrit un dossier de run auditable. Il ne
lit pas de flux temps réel et n'appelle aucun service réseau au runtime.

Le flux principal est le suivant :

```
vidéo + zones + poids + tracker
        │
        ▼
validation et préparation
        │
        ▼
perception (YOLO11 + ByteTrack, ReID optionnel)
        │
        ├──────────────► distance étagère (optionnelle, au pied)
        ▼
analyse spatiale (2 couches, segments, dwell, flux, événements)
        │
        ▼
fusion M3 (score pondéré + Dempster-Shafer)
        │
        ▼
artefacts du run (manifest, tables, heatmap, overlay)
        │
        ▼
dashboard Streamlit en lecture seule
```

Deux points structurent cette architecture :

1. **Le point de suivi est le centre de la boîte de détection.** Il sert à
   l'affectation aux zones, à la heatmap, aux trajectoires et à la distance
   parcourue. C'est le point le plus stable quand la boîte est partiellement
   coupée.
2. **La distance à l'étagère reste mesurée au pied** (`bottom_center`), car elle
   représente une proximité au sol. Elle est optionnelle, n'entre pas dans M3 et
   n'est publiée que si la géométrie est validée et confirmée visuellement.

## Composants

| Composant | Fichiers principaux | Rôle | Entrées → sorties |
|---|---|---|---|
| **Validation et préparation** | `video.py`, `zones.py`, `cli.py` | Vérifie la cohérence vidéo/zones, la résolution et le FPS ; valide le schéma de zones v2 ; calcule les empreintes SHA-256 ; résout les poids et le tracker. | vidéo + `zones.json` → métadonnées vidéo, `ZoneSet`, empreintes |
| **Détection** | `perception/detector.py` | Localise les personnes frame par frame avec YOLO11 (classe `person` uniquement) et expose `Detection` : `bbox`, `conf`, `track_id`. | frames → boîtes + confiances |
| **Suivi** | `perception/tracker.py`, `config/bytetrack.yaml` | Attribue un identifiant de piste stable avec ByteTrack ; vérifie et empreinte la configuration du tracker. | boîtes → pistes suivies |
| **ReID et tracklets (optionnel)** | `perception/reid.py`, `perception/linkage.py` | Décrit l'apparence des pistes, propose des liens entre tracklets et construit des visites. Ne produit jamais une identité de personne. | pistes + crops → descripteurs, liens, visites |
| **Analyse spatiale** | `spatial/zones.py`, `spatial/indicators.py`, `spatial/distance.py` | Affecte chaque observation aux deux couches (fonctionnelle et commerciale) avec hystérésis géométrique et temporelle ; produit segments, temps de séjour, revisites, transitions, flux, événements et distance parcourue. | pistes + zones → observations, segments, indicateurs |
| **Distance étagère (optionnelle)** | `shelf_distance.py`, `geometry/` | Calcule la distance minimale aux segments d'étagère validés de la zone du client, au pied ; publie un artefact dédié en pixels. | pistes + géométrie validée → `shelf_distance.parquet` |
| **Fusion M3** | `fusion/m3.py` | Combine trois évidences (saturation du dwell, proximité du centre, revisites) en score pondéré et en fusion Dempster-Shafer ; expose croyance, plausibilité, conflit et décision tri-état avec garde `u_max`. | segments + indicateurs → décisions par visite |
| **Artefacts du run** | `pipeline.py`, `artifacts.py`, `heatmap.py` | Orchestre le run et écrit les tables, la heatmap, l'overlay et le `manifest.json` (source de vérité). | tous les résultats → `runs/<run_id>/` |
| **Dashboard** | `dashboard/app.py`, `dashboard/data.py`, `dashboard/overlay.py` | Restitue les artefacts en lecture seule dans six vues ; prépare une copie vidéo lisible par le navigateur (MP4 faststart) hors du dossier du run. | `runs/<run_id>/` → interface Streamlit |
| **Annotation et audit** | `foot_point.py`, `scripts/*.py`, `mot_eval.py` | Outils hors runtime : annotation du pied réel, contrôle spatial 5 min, évaluation MOT, KPI étagère et rapports. | annotations / runs → rapports de validation |

## Interactions

1. **Entrées → validation.** `video.probe()` lit la résolution, le FPS et le
   nombre de frames. `zones.load_zone_set()` valide le schéma v2 et
   `sha256_zones()` calcule l'empreinte. Le poids YOLO et `bytetrack.yaml` sont
   résolus et empreints avant le premier traitement.
2. **Validation → perception.** Les frames sont lues dans l'ordre
   (`video.iter_frames`) et passées à `PersonDetector.track()`. ByteTrack
   conserve l'identifiant de piste d'une frame à l'autre. Chaque `Detection`
   fournit une boîte, une confiance et un `track_id`.
3. **Perception → analyse spatiale.** Le point de suivi est le centre de la
   boîte. `assign_zones()` résout indépendamment la couche fonctionnelle et la
   couche commerciale : une même observation peut donc recevoir deux libellés
   différents, sans conflit de priorité inter-couches.
4. **Analyse spatiale → fusion M3.** Les observations continues forment des
   segments de visite par zone. `build_segments()` calcule le dwell, la distance
   normalisée au centre et les revisites ; `zone_metrics()`, `zone_transitions()`,
   `flow_matrix()` et `zone_events()` produisent les indicateurs agrégés.
   `m3.py` transforme ces indicateurs en décision tri-état.
5. **Perception → distance étagère.** Si `--shelf-segments` est fourni et que la
   géométrie est validée, la distance est calculée au pied de la boîte, dans la
   zone du client. Elle est écrite dans `shelf_distance.parquet` mais n'est pas
   injectée dans M3.
6. **Résultats → artefacts.** `pipeline.run()` écrit le manifeste, les tables
   (`tracks`, `segments`, `zone_metrics`, `events`, `visits`, `engagement`,
   `flow_matrix`), la heatmap (`heatmap.npz`) et l'overlay vidéo. Le manifeste
   enregistre les chemins, les SHA-256, les paramètres, les statuts
   (`MEASURED` / `PENDING`) et les limites.
7. **Artefacts → dashboard.** Le dashboard lit `runs/` sans jamais modifier un
   artefact. Il affiche les six vues, signale les fichiers absents et prépare,
   si nécessaire, une copie H.264 faststart dans un cache temporaire hors du
   run.

## Points de conception

- **Un seul point de suivi.** Le centre de boîte est utilisé pour les zones, la
  heatmap, les trajectoires et la distance parcourue ; le pied est conservé
  séparément pour la distance étagère (`TrackPoint.foot_x/foot_y`).
- **Deux couches indépendantes.** La couche fonctionnelle et la couche
  commerciale sont résolues séparément ; aucune priorité inter-couches n'est
  inventée.
- **Hystérésis.** Une hystérésis géométrique et une hystérésis temporelle
  évitent les visites fantômes aux frontières des polygones.
- **Aucune valeur inventée.** Un artefact `PENDING` reste `PENDING` : la
  géométrie non validée, l'absence de vérité terrain MOT ou l'absence
  d'annotation d'engagement ne produisent pas de chiffre.
- **Traçabilité.** Le manifeste contient les empreintes SHA-256 des zones, du
  tracker et du modèle, ainsi que la portée d'évaluation (`same_clip`).
- **Lecture seule.** Le dashboard ne recalcule rien et n'écrit jamais dans le
  dossier du run.

## Portée et limites

- Une seule vidéo source : les résultats ne sont pas généralisables à un autre
  magasin (`evaluation_scope = "same_clip"`).
- Pas de ReID d'identité : `n_tracks` n'est pas un nombre de visiteurs uniques.
- Pas de MOTA/IDF1/HOTA dans le produit : les métriques de tracking sont des
  outils d'évaluation séparés, appliqués quand une vérité terrain existe.
- Pas de calibration métrique par défaut : les distances restent en pixels ;
  une calibration `--ppm` est optionnelle et ne corrige pas la perspective.
- Aucune analyse démographique ni reconnaissance faciale.
