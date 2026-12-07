# Architecture cible V1 — streaming (conception gelée)

> Statut : **conception gelée** (2026-11-20). Ce document décrit l'architecture
> cible du mode streaming de ShopSight AI. Rien de ce qui y figure n'est encore
> implémenté ni mesuré : le produit livré reste le pipeline batch décrit dans
> `README.md` et `PROJECT_MAP.md`. Les décisions associées sont consignées dans
> `docs/STREAMING_DECISIONS.md`. Les chiffres cités sont exclusivement des
> mesures existantes (audit technique, runs du dépôt).

## 1. Cadre et décisions gelées

| Décision | Valeur | Portée |
|---|---|---|
| Architecture principale | Streaming temps réel | produit cible |
| Mode batch | Conservé comme référence expérimentale | `src/shopsight/pipeline.py` inchangé sémantiquement |
| Matériel | CPU et GPU NVIDIA | `device=auto` |
| Détection | YOLO11, `best.pt` existant | `src/shopsight/perception/detector.py` |
| Tracking | ByteTrack, configuration épinglée | `config/bytetrack.yaml` |
| Réconciliation | Post-hoc en V1 | `src/shopsight/perception/linkage.py` |
| Dashboard | Streamlit dynamique | `src/shopsight/dashboard/app.py` |
| Sources V1 | Replay des trois vidéos : V01 (634×360, 13,093 fps, 98 s), V02 (640×360, 30 fps, 60,3 s), V03 (640×360, 30 fps, 212,5 s) | `videos/` |
| RTSP | Hors périmètre fonctionnel V1 ; interface de source conçue pour une extension V2 | — |

## 2. Architecture globale

```text
CaptureManager (replay V01/V02/V03 ; interface de source abstraite,
                 extensible RTSP en V2 — hors périmètre V1)
   │ FramePacket{cap_seq, frame_idx, ts_video, ts_wall, frame}
   ▼
FrameBuffer borné (drop-oldest ; compteurs de perte et d'alerte)
   ▼
InferenceWorker (threads ; device=auto ; YOLO11 + best.pt → ByteTrack
                 → Re-ID HSV inline → zones → comptage incrémental)
   ├──▶ LiveStateStore (snapshot + occupancy_series append-only)
   ├──▶ DST par fenêtre (evidences disponibles uniquement)
   ├──▶ Overlay + endpoint MJPEG
   └──(arrêt propre)──▶ Finalizer : segments fermés, linkage post-hoc,
                        manifeste étendu, artefacts batch-compatibles
Dashboard Streamlit (st.fragment, run_every) :
Direct │ Zones │ Engagement │ Heatmap │ État
(mode batch : dashboard actuel conservé)
```

Modules cibles : `src/shopsight/streaming/` (capture, buffer, worker, state,
status, video_out, finalize) et `src/shopsight/counting/` (occupancy,
line_crossing, series) — nouveaux. `perception/`, `spatial/`, `fusion/`,
`dashboard/` — réutilisés avec extensions minimales. `pipeline.py` reste le mode
batch de référence ; le socle sémantique (zones, segments, DST) est partagé,
pas dupliqué.

## 3. Séquence du streaming

```text
CaptureManager   FrameBuffer   InferenceWorker   LiveStateStore   Dashboard
     │─probe/ouvrir─│               │                │             │
     │─FramePacket─▶│─get(timeout)─▶│                │             │
     │ (cap_seq n)  │  + alertes    │─YOLO+ByteTrack │             │
     │              │   plein/vide  │  +Re-ID +zones │             │
     │              │               │─occupation/DST─▶│            │
     │              │               │                │─snapshot──▶│─fragment
     │  gap cap_seq │               │─compteur gap──▶│            │  (run_every)
     │  erreur capt.│               │                │             │
     │─retry/reconnect (borné)─────────────────────────────degraded│
     │─sentinel STOP▶│─drain────────▶│─flush fenêtres▶ │            │
     │              │               │─Finalizer : clôture segments,
     │              │               │  linkage post-hoc, manifeste,
     │              │               │  artefacts batch-compatibles
```

Points structurants : la détection s'exécute pendant la lecture (le batch
actuel analyse après la boucle) ; les métriques sémantiques deviennent
incrémentales par fenêtre ; le linkage reste post-hoc à l'arrêt.

## 4. Identités : pistes actives, visites, personnes uniques

| Notion | Définition | Disponibilité | Rôle |
|---|---|---|---|
| Piste active (`tracker_id`) | identifiant ByteTrack vu dans les `max_age` dernières frames traitées | immédiate | comptage brut temps réel (borne supérieure) |
| Visite réconciliée (`visit_uid`) | chaîne de tracklets reliée par le linkage post-hoc (gap ∈ [0,5 s, 600 s], cosinus ≥ 0,75) | à l'arrêt | comptage réconcilié |
| Personne unique | visite réconciliée avec classification client/employé cohérente et durée minimale | après linkage | dénominateur des taux clients |

Règle d'affichage : pendant le streaming, seul le comptage brut existe ; le
dashboard publie brut, réconcilié (dès disponible) et l'écart de fragmentation
(référence mesurée sur V01 : 97 tracklets → 82 visites). « Piste » n'est jamais
présenté comme « personne ».

## 5. Équivalence batch/streaming

- Replay **sans perte** (stride 1, CPU) : égalité stricte ligne à ligne de
  `tracks.parquet` et des artefacts dérivés entre batch et streaming — les
  entrées étant identiques et le code sémantique partagé, toute différence est
  un défaut.
- Replay **avec pertes simulées** : comparaison restreinte aux frames traitées
  par les deux modes (clé `frame_idx`/`ts_video`). Deux deltas publiés :
  `delta_rows` (brut) et `delta_expliqué` (rows des frames perdues +
  ré-assignations ByteTrack dues à l'état du tracker). Critère :
  `delta_rows − delta_expliqué = 0`.
- **Sur GPU** : comparaison conduite avec le même modèle, la même séquence, le
  même stride et les mêmes paramètres. L'égalité stricte n'est pas exigible
  (non-déterminisme CUDA). Les tolérances ne sont **pas prédéfinies** : elles
  seront fixées après une première mesure comparative documentée
  (replay sans perte vs streaming avec pertes), publiée avant d'être appliquée.

## 6. Comptage : occupation, entrées, sorties

- Occupation courante : cardinal des pistes actives (grâce courte 0,5–1 s à
  calibrer), déclinée `occupancy_total`, `occupancy_customers`,
  `occupancy_outside` ; mise à jour par frame, exposée en snapshot et en
  fenêtres fixes (1 s / 5 s) dans `occupancy_series`.
- Ligne de passage : segment géométrique défini **manuellement à partir de la
  scène réelle**, documenté et versionné. Franchissement = changement de signe
  du produit vectoriel des points de pied consécutifs ; confirmation par
  hystérésis (2 positions de part et d'autre) ; anti-rebond (un comptage par
  `tracker_id`, par direction, par fenêtre de debounce).
- **Population initiale `N0`** : pistes actives à la première frame traitée —
  ni entrée ni sortie comptées. **Population finale `Nf`** : pistes encore
  actives à la dernière frame — pas de sortie comptée.
- Identité de réconciliation publiée en continu :

```text
N_enter − N_exit = (Nf − N0) + résidu
```

  Le `résidu` (fragmentation, re-classification employé, erreur d'occupation)
  est affiché comme erreur de comptage — jamais corrigé silencieusement.
  Clients et employés comptés séparément. Le replay en boucle d'une vidéo
  fournit un cas de test où `N_enter ≈ N_exit` à tolérance près.
- Limites assumées : `tracker_id` n'est pas une personne ; l'occupation brute
  est une borne supérieure ; sans vérité terrain MOT, aucun MOTA/IDF1 n'est
  revendiqué (statut `PENDING`).

## 7. DST : proxémie de zone et intérêt produit

| Niveau | Evidence D | Libellé UI | Revendication autorisée |
|---|---|---|---|
| Proxémie de zone (défaut V1) | distance au centroïde de zone | « score de proxémie DST » | présence prolongée proche du centre de zone — jamais « intérêt produit » |
| Intérêt produit (cible) | distance à l'ancre produit la plus proche | « score d'intérêt produit » | interdite tant que les ancres produits existent ET que la calibration est levée |

- Ancres produits **facultatives en V1** ; sans géométrie produit, D est
  présenté comme proximité de zone, obligatoirement libellé ainsi dans l'UI et
  dans le manifeste (`d_semantics: zone_centroid | product_anchor`).
- Evidences par observation avec statut `available | unavailable(reason)` ;
  un indicateur indisponible est **exclu de la combinaison** (aucune masse
  neutre ni ignorance factice) ; le nombre de sources combinées est publié
  (il borne l'incertitude structurelle : ≤ 0,103 à 2 sources, mesure de
  l'audit).
- Indicateur I (interaction) : `unavailable(reason="interaction non mesurée ;
  hors périmètre prototype V1")` — affiché « I : n.d. — non mesuré », jamais
  simulé, jamais omis. Distinction UI : `n.d. (non mesuré)` ≠ `0 (mesuré nul)`.
- Dépendance des évidences : la fiabilité effective de V est réduite d'un
  facteur de corrélation T–V **mesuré sur données** (T et V dérivent tous deux
  de la présence) ; la corrélation est une sortie publiée, pas une hypothèse.
- Conflit : discounting de Shafer ou transfert de conflit (Yager/Smets), choix
  sur résultats expérimentaux — le conflit n'est plus seulement affiché.
- `u_max` recalibré sur l'incertitude structurelle réelle du jeu de sources
  (0,50 actuel inopérant : U ≤ 0,103 à 2 sources).
- Calibration : voir §11 (pilote d'annotation, statut `PILOT`).

## 8. Classification du personnel (V1, hybride)

- Règle provisoire : heuristique temporo-spatiale en zone employé (présence
  prolongée en caisse plutôt que simple traversée), en remplacement de la
  règle actuelle « une observation suffit pour toute la piste » (61 % des
  pistes classées employé sur V01 — mesure de l'audit).
- **Correction manuelle UI** : l'opérateur peut reclasser une visite ; le
  reclassement s'applique à la visite entière et est journalisé (append-only,
  intégré à la traçabilité).
- Statuts portés dans le manifeste, les artefacts et l'UI :
  `estimation` (heuristique non vérifiée) ou `manually_corrected` (corrigée).
  Toute classification non vérifiée reste identifiée comme estimation.
- **Aucune précision de classification ne sera revendiquée sans vérité
  terrain** (statut `PENDING` par défaut).

## 9. Matériel : CPU, GPU, FP16

- `device=auto` : `cuda` si disponible sinon `cpu` ; `device_effective`
  journalisé dans le manifeste, le snapshot et `live_status.jsonl` ; repli CPU
  explicite, jamais silencieux.
- **FP16 désactivé par défaut.** Comparaison FP32/FP16 conduite sur les mêmes
  vidéos et la même configuration ; le seuil τ sera **proposé après analyse
  des résultats mesurés**, puis gelé dans `docs/STREAMING_DECISIONS.md`.
  Aucun τ arbitraire n'est fixé dans ce document.
- Protocole comparatif (CPU, GPU, GPU+FP16) : les trois vidéos en replay,
  modèle chaud, n répétitions, publication médiane/p95 (fps, latence, drop
  rate) dans `runs/hardware_matrix/`, statut `PENDING` jusqu'à exécution.
- Référence mesurée existante (CPU batch, V01) : 4,911 fps, 261,228 s pour
  97,991 s de vidéo (`runs/20261120T082434Z_5f8da7/manifest.json`). Aucun
  chiffre GPU, FP16, latence ou débit streaming n'est avancé avant mesure.
- Régression détection : `best.pt` a déjà été mesuré sur le dataset existant
  (`runs/train_export_video_split_293/verdict.json`) — val : précision 0,9615,
  rappel 0,6298, mAP50 0,7309 ; test : précision 0,9461, rappel 0,8547,
  mAP50 0,9108. Toute évolution du pipeline re-mesure ces valeurs sur les
  mêmes splits ; aucun entraînement n'est relancé.

## 10. Traçabilité

| Élément | État actuel | Cible |
|---|---|---|
| SHA-256 tracker / zones / config | présent au manifeste | inchangé |
| SHA-256 `best.pt` | absent (chemin seul) | ajouté |
| Bloc `engine` | absent | `device_effective, fp16, torch/cuda, cap_seq_count, n_frames_dropped, n_reconnects` |
| `d_semantics`, `evidence_status`, `classification_status` | absents | ajoutés |
| `run.log`, `config_sha256`, statuts `PENDING` | présents | inchangés ; `PILOT` ajouté pour le pilote DST |
| `live_status.jsonl` | absent | journal append (états, erreurs, reconnexions, corrections UI) |
| Configurations de zones | versionnées par SHA-256 | vérification manuelle des polygones **avant tout run V03** ; fichiers versionnés |

## 11. Validation scientifique

1. Régression détection : re-mesure de `best.pt` sur les splits val/test
   existants à chaque changement de pipeline (référence : §9).
2. Replay des trois vidéos : invariants batch/streaming (§5) — V01 avec
   `config/zones.json` (634×360), V02 avec `config/zones_V02.json` (640×360),
   V03 **après vérification manuelle des polygones** (§10).
3. Comptage : identité de réconciliation (§6) vérifiée sur chaque vidéo ;
   test en boucle (`N_enter ≈ N_exit` ± tolérance mesurée).
4. DST : **pilote de 50 observations annotées** (`observation_id, label`),
   évaluant la faisabilité et la reproductibilité de l'annotation. Le pilote
   n'est **pas** une validation scientifique définitive : il produit un statut
   `PILOT`, distinct de `PENDING` et de validé. AUC/Brier ne seront publiés
   comme validation qu'au-delà du pilote, avec intervalles.
5. MOT/identité : uniquement si des annotations sont produites ; sinon
   `PENDING` conservé.

## 12. Plan d'implémentation B1–B6

Règle anti-prématurité : une phase ne démarre que si les critères de la
précédente sont mesurés et satisfaits. Interdits avant leur phase : RTSP
(hors V1), matrice GPU (B5), ancres produit sans géométrie (B3), modèle geste
I (hors V1), tolérances GPU avant première mesure comparative (B5).

### B1 — Socle moteur streaming

- Contenu : `streaming/capture.py` (replay, interface de source abstraite),
  `buffer.py`, `worker.py` (buffer ByteTrack normalisé au FPS effectif),
  `state.py`, `status.py`, `finalize.py` ; SHA-256 `best.pt` au manifeste.
- Fichiers concernés : nouveaux `src/shopsight/streaming/*` ; extensions
  minimales sur `pipeline.py`, `video.py`, `config.py`, `detector.py`,
  `cli.py` (sous-commande additive).
- Critères : égalité stricte sans perte (CPU) sur V01 **et** V02 ;
  `delta_rows − delta_expliqué = 0` avec pertes simulées ; compteurs exacts ;
  arrêt propre avec manifeste complet lisible par le dashboard batch ;
  les 376 tests existants restent verts sans modification sémantique.
- Prérequis V03 : polygones vérifiés manuellement (§10).

### B2 — Comptage incrémental (dépend de B1)

- Contenu : `counting/occupancy.py`, `counting/line_crossing.py`,
  `counting/series.py`.
- Fichiers concernés : nouveaux `src/shopsight/counting/*` ; `config.py`
  (ligne de passage, `max_age`) ; lecture de la ligne dans `zones.py`.
- Critères : identité `N_enter − N_exit = Nf − N0 + résidu` vérifiée sur les
  trois vidéos ; test en boucle ; occupation ≤ pistes actives à toute frame ;
  résidu affiché, jamais forcé.

### B3 — DST streaming et disponibilité (dépend de B1 ; fenêtres de B2)

- Contenu : fusion par fenêtre ; `d_semantics` ; statut
  `available/unavailable` ; discounting du conflit ; corrélation T–V mesurée ;
  `u_max` recalibré.
- Fichiers concernés : `fusion/m3.py`, `spatial/indicators.py`, `config.py`,
  `m3_metrics.py`.
- Critères : aucune décision avec moins de 2 evidences disponibles ;
  libellé « proxémie de zone » tant que `d_semantics = zone_centroid` ;
  conflit traité et testé ; invariants M3 existants verts.

### B4 — Dashboard dynamique (dépend de B1–B3)

- Contenu : onglets Direct/Zones/Engagement/Heatmap/État via
  `st.fragment(run_every)` ; MJPEG + overlay ; KPI (occupation, E/S, net
  flow, FPS effectif, drop, latence, device/FP16, pipeline_status) ;
  heatmap incrémentale ; correction manuelle UI de la classification.
- Fichiers concernés : `dashboard/app.py`, `dashboard/data.py`, nouveau
  `dashboard/live.py`, `streaming/video_out.py`.
- Critères : KPI rafraîchis sans rechargement (AppTest + mesure du pas) ;
  dégradation propre sans snapshot ; dashboard batch inchangé ; latence vidéo
  bornée par le buffer (mesurée, pas présumée).

### B5 — Matériel CPU/GPU/FP16 (dépend de B1 ; recouvre B3/B4)

- Contenu : `device=auto`, repli CPU journalisé, comparaison FP32/FP16,
  matrice comparative.
- Fichiers concernés : `detector.py`, `config.py`, nouveau
  `scripts/hardware_matrix.py`.
- Critères : re-mesure val de `best.pt` conforme à la référence (§9) ;
  comparaison FP32/FP16 publiée **avant** toute proposition de τ ; matrice
  médiane/p95 publiée ; aucune performance publiée avant mesure.

### B6 — Validation scientifique (dépend de B1–B5)

- Contenu : protocole §11 (régression détection, invariants 3 vidéos,
  comptage, pilote DST 50 observations, estimation des fiabilités).
- Fichiers concernés : `m3_metrics.py`, scripts/notes de validation, `runs/`.
- Critères : pilote exécuté et reproductibilité documentée ; statuts
  `PENDING`/`PILOT` honnêtes ; toute revendication adossée à un run mesuré.

```text
B1 ──▶ B2 ──▶ B4
│      └────▶ B3 ──▶ B4
└────▶ B5 (indépendant dès B1 stable)
B1..B5 ──▶ B6
```

## 13. Risques ouverts

1. V03 : configuration de zones non vérifiée — prérequis manuel avant tout run.
2. Rappel détection modéré sur val (0,6298, mesuré) — impact direct sur
   occupation et entrées/sorties en streaming.
3. Comptage sans identité fiable : fragmentation (97 → 82 mesuré) ;
   l'occupation brute surestime ; le réconcilié arrive tard.
4. Classification employés : heuristique V1 = estimation ; justesse inconnue
   sans vérité terrain.
5. DST : dépendance T–V, D centroïde, conflit, `u_max` — correctifs conçus,
   efficacité connue seulement après calibration.
6. Annotation DST : faisabilité et reproductibilité du pilote non établies.
7. Non-déterminisme GPU : égalité stricte non exigible ; tolérances à définir
   par première mesure comparative documentée.
8. FP16 : seuil τ non fixé ; écart de précision inconnu.
9. Débit CPU insuffisant pour le direct (4,9 fps mesuré en batch sur 13,09 fps
   source) : le streaming CPU ne tient qu'avec sous-échantillonnage ou GPU —
   à mesurer en B5.
10. Concurrence worker/dashboard sur le LiveStateStore — à tester en B4.
11. Bande passante MJPEG à 640×360 — charge navigateur non mesurée.
12. Compatibilité CUDA de la machine cible (torch 2.15.0, Python 3.13) —
    à vérifier avant B5 ; aucun GPU mesuré sur ce dépôt à ce jour.
13. Absence de vérité terrain MOT — MOTA/IDF1 maintenus `PENDING`.
