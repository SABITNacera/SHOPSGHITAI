# PROJECT_MAP — ShopSight AI

> **Statut :** PROTOTYPE LIVRÉ — sprint exécuté les 2026-11-05 et 2026-11-06 (runs mesurés, tests verts, dépôt Git initialisé) ; dataset 3 vidéos audité et benchmarké en détection le 2026-11-06 (§1.7, E6) ; re-split `dataset_v2` audité le 2026-11-07 (§1.8, D-15) ; split par vidéo reproductible et mesuré le 2026-11-07 (§1.9, D-16) ; modèle externe `yolo11n_person_conf050.pt` audité le 2026-11-12 avec son export d'entraînement et **non adopté** (§1.10, D-17) ; split §1.9 dérivé de cet export construit et mesuré, 135/19/139 (§1.11, D-18) ; réentraînement de ce split exécuté le 2026-11-13 sur T4 et **non adopté** (§1.12, D-19) ; **MS2 validé par l'auteur le 2026-11-13** ; **MS3 livré le 2026-11-13** (tracker épinglé et hashé dans le manifeste, métriques MOT outillées, reproductibilité ±1 % atteinte), sa porte IDF1/MOTA/IDSW restant **`PENDING`** faute de vérité terrain MOT (§1.13, D-20) ; **MS4 livré le 2026-11-13** (spatial en paquet, `events.parquet` et `flow_matrix.parquet`, invariants de dwell/flux/heatmap vérifiés), son contrôle manuel de 5 min restant **`PENDING`** faute de comptage humain (§1.14, D-21) ; **MS5 livré le 2026-11-14** (descripteurs d'apparence HSV déterministes, linkage post-hoc, `visits.parquet` auditables, zéro cycle et zéro chevauchement), son évaluation par paires annotées et le cross-camera restant **`PENDING`** (§1.15, D-22) ; **suppression complète de la règle de personnel par zone le 2026-11-26** (§1.24, D-40), les runs existants ayant été réécrits après sauvegarde ; **outillage d'évaluation MOT17 public livré le 2026-11-29** (§1.33, D-41) : TrackEval 1.3.0 en backend optionnel, format d'annotation documenté, métriques réelles `PENDING` faute de vérité terrain fournie ; **distance au trait d'étagère livrée en V1 pixels le 2026-11-29** (§1.34, D-42), géométrie à fournir par l'auteur et calibration mètres en attente ; **segments de rayonnage multiples par zone livrés le 2026-11-30** (§1.38, D-46) avec distance minimale normalisée et séparation stricte validation géométrique / confirmation visuelle, résultat terrain restant `PENDING` faute d'annotation et de confirmation réelles ; **solution B — clic humain du pied réel livrée le 2026-12-02** (§1.38, D-47) pour séparer le point de mesure de la géométrie, avec 18 tests et une interface OpenCV ; les clics `S011`–`S015` ont été exécutés le 2026-12-03 (`S013` = pied non visible), l'audit géométrique direct a confirmé les 6 segments, `Reyon_c` a été retiré de la configuration active le 2026-12-04 avec une archive datée, le KPI du 2026-12-04 reste exploratoire (`n=9`, `k=9`), et le gabarit de calibration sol (6 points + 1 contrôle) est livré sans mesure réelle. **Vue Démonstration overlay ajoutée le 2026-12-05** (§1.40, D-49) : sixième onglet Streamlit, lecture de l'`overlay.mp4` du run courant avec repli explicite, avertissement `same_clip` et aucun nouvel indicateur.
> **Date de référence système :** 2026-11-14 (Europe/Paris).
> **Périmètre :** prototype de recherche mono-magasin, mono-caméra, traitement offline de vidéos CCTV.
> **Règle :** toute déviation de ce document doit être approuvée explicitement (pas de feature creep).
>
> **Note « temps réel » :** la demande initiale mentionnait un suivi « en temps réel ». Les moyens livrés (un clip de 98 s, CPU 2 cœurs, pas de flux) ne le permettent pas : le run complet traite 98 s de vidéo en 280 s, soit **0,35× le temps réel**. Le produit assume donc un **traitement batch quasi interactif** (~4,7 min) avec dashboard de restitution. Aucune promesse de streaming n'est faite.

---

## 0. [SPRINT] — Soutenance du dimanche 2026-11-08

> **Contrainte réelle :** 84 h calendaires à partir du 2026-11-04 11:45, soit **3 jours ouvrés utiles**. MS0–MS8 (§4) devient la **feuille de route post-soutenance**. Ce sprint ne livre pas le système complet : il livre un **MVP démontrable, mesuré et honnête sur ses limites**.

### 0.1 Contrat de démonstration (ce qui doit marcher le 08/11)

Deux commandes, exécutées devant le jury, sur la machine de démonstration :

```powershell
# 1) Production des artefacts (offline, reproductible)
& '.\.venv\python.exe' -m shopsight run --video legacy\cctv_heatmap\HD_CCTV.mp4 --zones config\zones.json --out runs

# 2) Dashboard analytique (lecture seule des artefacts)
& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py -- --run runs\<run_id>
```

| # | Étape de démo | Preuve attendue à l'écran | Durée |
|---|---|---|---:|
| D1 | Ingestion vidéo + probe | résolution, fps, durée, hash SHA-256 du fichier | 30 s |
| D2 | Détection + tracking | `tracks.parquet` : N tracks, N frames, FPS CPU mesuré | 1 min |
| D3 | Zones duales | overlay signé des zones sur une frame de référence | 1 min |
| D4 | Heatmap | matrice brute `.npz` + rendu PNG + note « densité non normalisée » | 1 min |
| D5 | Indicateurs de zone | `zone_metrics.csv` : dwell moyen, présence, transitions, revisites | 1 min |
| D6 | **M3 — engagement** | `engagement.parquet` : score pondéré, `Bel/Pl/U/K`, conflit, décision `E/¬E/indécise` | 3 min |
| D7 | Ablation M3 | tableau comparatif : pondéré seul / DST seul / fusion, taux d'indécision | 2 min |
| D8 | Dashboard | 6 vues (Synthèse, Démonstration, Zones, Heatmap, Trajectoires, Preuves M3) | 3 min |
| D9 | `manifest.json` | versions, hashes, paramètres, durée, limites | 1 min |
| D10 | Limites assumées | Re-ID non évaluée, mono-vidéo, pas de mAP/IDF1 | 2 min |

### 0.2 Non-objectifs explicites du sprint (à ne pas ajouter)

| Élément | Statut | Motif |
|---|---|---|
| Re-ID par embeddings + linkage post-hoc | **Hors sprint** (stretch uniquement) | Coût > 2 j ; sans paires annotées, non évaluable. |
| Cross-camera Re-ID | Hors périmètre | Aucun dataset inter-caméras (§3.5). |
| mAP / IDF1 / HOTA | Hors sprint | **Zéro annotation** ; toute valeur serait inventée. |
| LRP / saliency | Retiré du produit | Hors demande (§6). |
| RTSP / webcam / temps réel | Retiré du produit | Prototype offline uniquement (§6). |
| Calibration homographique (mètres) | Hors sprint | Pas de mires ni de mesure terrain. |
| Auth, multi-tenant, export PDF | Hors périmètre | Prototype local mono-utilisateur. |
| Entraînement local | Impossible | Pas de CUDA ; Colab uniquement. |

**Conséquence assumée et à dire au jury :** sans Re-ID, le compteur s'appelle **`n_tracks`**, jamais « visiteurs uniques ». Le dashboard affiche cette nuance en permanence (§2.3, H-11).

### 0.3 Séquence de sprint (S0 → S9)

| Jalon | Quand | Effort | Livrable | Porte binaire | État |
|---|---|---:|---|---|---|
| **S0** Environnement | mer. 04/11 12:00–14:00 | 2 h | Nettoyage C:, `.condarc` projet, env conda Python 3.13 sur D:, Git | `python -c "import sys;print(sys.version)"` → 3.13.x, `conda info` → pkgs/envs sur D: | **fait** (Python 3.13.18, env `-p` sur D:, C: intact ; **Git 2.56.0 installé le 06/11 sous `D:\Git`**, dépôt initialisé branche `development`) |
| **S1** Baseline legacy | mer. 04/11 14:00–16:00 | 2 h | `legacy/cctv_heatmap/` intact + run sur `HD_CCTV.mp4` | `main.py` produit MP4 + heatmap + CSV sans intervention | **fait** : 85 min 05 s, 19 pistes, 3 artefacts dans `runs/legacy_baseline/` |
| **S2** Squelette cible | mer. 04/11 16:00–20:00 | 4 h | `src/shopsight/`, `pyproject.toml`, env conda sur D:, `zones.json` dual validé Pydantic | `pytest` 0 échec, `ruff` 0 erreur, overlay zones OK | **fait** : `pytest` 86/86, `ruff` 0 erreur, `validate-zones` 6 zones sur 634×360 @ 13,09 fps |
| **S3** Détection + tracking offline | jeu. 05/11 09:00–15:00 | 6 h | `tracks.parquet` + `manifest.json` v1 | run complet < 15 min CPU, N tracks > 0, hash stable | **fait** : 1283 frames, **97 tracks**, 14 586 observations, **280,15 s** (4,58 fps), hash stable vérifié par E3 |
| **S4** Zones + indicateurs spatiaux | jeu. 05/11 15:00–19:00 | 4 h | `observations/events/zone_metrics.parquet` + heatmap brute `.npz` | sommes dwell cohérentes (±1 frame), tests synthétiques verts | **fait** : 254 segments par couche, heatmap 14 586 points, E2 17/17, écart dwell **0,00 s** |
| **S5** M3 engagement | ven. 06/11 09:00–13:00 | 4 h | `engagement.parquet` + `fusion.py` testé | `Bel ≤ Pl`, `Bel+Pl ≤ 1+U`, masses somment à 1, décision définie | **fait** : 220 visites, 68 `engaged` / 128 `not_engaged` / 24 `undecided`, taux **34,69 %**, masses et plausibilités vérifiées |
| **S6** Dashboard | ven. 06/11 13:00–19:00 | 6 h | 5 vues Streamlit sur artefacts | démarrage < 3 s, états vides gérés, aucune valeur codée en dur | **fait** : 5 onglets vérifiés au navigateur, 0 erreur console, sélecteur `--run` respecté, états vides + repli ancien run (état du 06/11 ; sixième onglet Démonstration ajouté le 2026-12-05, D-49) |
| **S7** Évaluation sans annotation | sam. 07/11 09:00–13:00 | 4 h | `evaluation.md` + 3 figures | E1–E5 (§0.5) exécutés, résultats consignés ou `PENDING` | **fait** : E2 17/17, E3 9/9 artefacts identiques, E4 mesuré, E5 ablation ; E1 reste indicative et non exécutée (externe §7.3) |
| **S8** Livrables + répétition | sam. 07/11 13:00–18:00 | 5 h | README, `manifest.json`, slides, démo ×3 | 3 répétitions chronométrées ≤ 10 min, zéro commande manuelle | **fait (produit)** : README, manifeste, verrous et dépôt Git prêts ; slides et répétitions chronométrées restent à l'auteur |
| **S9** Tampon | dim. 08/11 matin | — | — | Aucun développement ; uniquement correctifs bloquants | à venir |

**Charge planifiée : ~37 h sur 84 h disponibles.** La marge est délibérée : elle absorbe les imprévus d'installation et l'entraînement Colab.

### 0.4 Lignes de coupe (ordre de sacrifice, décidé à l'avance)

| Si… | Alors on coupe | Impact démo |
|---|---|---|
| S0 dépasse 4 h | Fallback Python 3.12 (base conda) ; pas de Git | Traçabilité dégradée, démo intacte |
| Poids fine-tunés absents/instables | `yolo11n.pt` COCO (classe `person`) | Détection moins précise, démo intacte |
| S3 dépasse 9 h | Sous-échantillonnage à 5 fps pour la démo | FPS moins représentatif, démo intacte |
| S4 dépasse 6 h | On abandonne les **transitions** ; on garde dwell + revisites | 1 indicateur en moins |
| S5 dépasse 6 h | On garde le score pondéré + DST ; on retire la décision `indécise` | M3 appauvri, toujours défendable |
| S6 dépasse 8 h | 3 vues au lieu de 5 ; figures Matplotlib en secours | Dashboard plus pauvre |
| S7 dépasse 5 h | E1 + E4 seulement | Moins de preuves, pas de valeurs inventées |
| Tout dérape après ven. 20:00 | **On gèle le code** ; on ne livre que ce qui tourne | Aucune régression possible |

### 0.5 Évaluation défendable **sans annotation** (figée en S7)

Le jury attend des preuves, pas des mAP inventés. Cinq expériences mesurables :

| ID | Expérience | Protocole | Sortie |
|---|---|---|---|
| **E1** | Contrôle de détection | 40 frames tirées au hasard (graine fixée) ; comptage manuel des personnes vs détections | précision/rappel indicatifs + IC de Wilson |
| **E2** | Cohérence interne | Σ dwell par zone ≤ durée × n_tracks ; aucun dwell négatif ; aucune frame hors zone | table de contrôle 100 % verte |
| **E3** | Reproductibilité | 2 runs identiques ; comparaison SHA-256 des artefacts (hors timestamps) | identique ou écart justifié |
| **E4** | Coût CPU | temps total, FPS moyen, temps par étape sur la machine de démo | tableau de performance |
| **E5** | Ablation M3 | pondéré seul / DST seul / fusion sur les **mêmes** tracks | accord, taux d'indécision, conflit moyen |

E1 est le seul point de contact avec une vérité terrain ; il est **explicitement indicatif** (échantillon non stratifié, un seul annotateur). E5 est l'expérience qui justifie le M3 : elle montre ce que la fusion apporte **et** ce qu'elle coûte en indécision.

**Résultats mesurés du run de référence `20261105T090422Z_171ff1`** (détail : `runs/20261105T090422Z_171ff1/evaluation/evaluation.md`) :

| Expérience | Résultat |
|---|---|
| E1 | non exécutée : aucune annotation humaine fournie (§7.3 #2) ; kit `--sample-frames` disponible |
| E2 | **17/17 contrôles verts** ; écart dwell agrégé 0,00 s ; masses normalisées à 2,2e-16 |
| E3 | **9/9 artefacts identiques** (SHA-256) entre deux runs ; 0 écart, 0 fichier manquant (manifeste, log, overlay et timestamps exclus) — rapport `evaluation/reproducibility.md` |
| E4 | **280,15 s**, 4,58 fps, dont 263,9 s de détection/tracking ; `spatial` 2,0 s, `fusion` 0,14 s |
| E5 | pondéré seul 50/136/34 (accord 0,891) ; DST seul 68/128/24 (accord 1,000) ; consensus 50/128/42 (accord 0,918) |

### 0.6 Environnement et disque (révisé le 2026-11-04 13:35)

**Faits mesurés, pas des estimations :**

| Constat | Valeur | Conséquence |
|---|---:|---|
| **C: libre** | **0,25 Go** | **Situation critique.** Windows n'a plus de marge ; aucune écriture projet possible. |
| `C:\pagefile.sys` | 10,99 Go | Non déplaçable sans redémarrage ; on n'y touche pas. |
| Anaconda | `C:\ProgramData\anaconda3`, **11,84 Go**, conda 24.11.3, base Python **3.12.7** | Déjà installé, mais **absent du PATH** et **toutes ses caches sur C:**. |
| Cache conda `C:\Users\win\.conda` | **4,96 Go** | Récupérable immédiatement (`conda clean --all`) : c'est un cache, pas des environnements. |
| `TEMP` utilisateur | **1,07 Go** | Récupérable. |
| Modèles Ollama `~\.ollama` | 7,65 Go | Déplaçable vers D: via `OLLAMA_MODELS`, **pas supprimable** sans accord. |
| D: libre | 17,93 Go | Cible unique d'installation. |

**Décision D-12 : on garde Anaconda, on n'installe ni uv ni Python système.**

Raison : uv aurait coûté 1 min d'installation mais Anaconda est déjà là et représente 11,8 Go déjà investis. En revanche, **conda ne doit jamais écrire sur C:** — par défaut il créerait l'environnement dans `~\.conda\envs` et les paquets dans `~\.conda\pkgs`, ce qui est impossible avec 0,25 Go libres.

**Configuration obligatoire (fichier `.condarc` du projet, pas global) :**

```yaml
# D:\Master2\PFE_STRARTUP_RETAIL2027\.condarc
pkgs_dirs:
  - D:\Master2\PFE_STRARTUP_RETAIL2027\.tools\conda-pkgs
envs_dirs:
  - D:\Master2\PFE_STRARTUP_RETAIL2027\.tools\conda-envs
channels:
  - conda-forge
channel_priority: strict
```

Puis, avec `CONDARC` pointant sur ce fichier :

```powershell
conda create -p D:\Master2\PFE_STRARTUP_RETAIL2027\.venv -c conda-forge python=3.13 pip -y
```

**Pourquoi un préfixe `-p` et pas un nom d'environnement :** le préfixe fixe physiquement l'emplacement sur D:, indépendamment de toute configuration globale. Aucun risque de retomber sur C:.

**Pourquoi conda-forge et pas `defaults` :** évite l'ambiguïté des conditions d'utilisation d'Anaconda et fournit Python 3.13 à jour.

**Répartition des rôles :** conda ne fournit **que l'interpréteur Python 3.13 et pip**. Tout le reste (`torch`, `ultralytics`, `opencv`, `streamlit`, `plotly`…) est installé par **pip** dans cet interpréteur, avec `PIP_CACHE_DIR` sur D:. Cette séparation évite les conflits de DLL entre les paquets binaires conda-forge et les wheels PyPI.

**Verrouillage des versions (remplace `uv.lock`) :** `conda list --explicit > conda-explicit.txt` + `pip freeze > requirements.lock.txt`, tous deux versionnés. Reproductibilité équivalente, outillage déjà présent.

**Nettoyage préalable de C: (à exécuter avant toute installation) :**

```powershell
& 'C:\ProgramData\anaconda3\Scripts\conda.exe' clean --all -y   # ≈ +4,9 Go
Remove-Item "$env:TEMP\*" -Recurse -Force -ErrorAction SilentlyContinue  # ≈ +1 Go
```

Sans ce nettoyage, 0,25 Go de marge font courir un risque d'échec de Windows et de saturation pendant l'installation.

**Ce qui reste sur C: après l'opération :** Anaconda (11,8 Go, inchangé) et le profil Windows. **Aucun artefact projet, aucun environnement, aucun cache.**

### 0.7 Risque académique mesuré : fuite de clip entre entraînement et démonstration

**Constat du 2026-11-04, établi par inspection du dataset reçu (pas une hypothèse) :**

| Fait vérifié | Valeur |
|---|---|
| Images d'entraînement | 549 train / 47 valid / 24 test = **620 images**, 1 classe `Person` |
| Frames sources distinctes | **254** (indices `frame_000` → `frame_256`) |
| Augmentation | ×3 uniquement sur `train` (183 frames × 3 = 549) |
| Résolution | **640×640 letterboxé**, contenu utile 640×365, barres noires 138 px haut/bas |
| Rapport d'aspect du contenu | **1,753** — compatible avec `HD_CCTV.mp4` (634×360 → 1,761) |
| Chevauchement d'indices entre splits | **0** (train/valid/test ne partagent aucune frame) |
| Provenance déclarée | Roboflow `naciras-workspace/retail` **v1**, licence CC BY 4.0, export du 2026-05-12 |
| Dataset utilisé dans le notebook | **version 2** (`project.version(2)`) → **le zip fourni n'est pas celui qui a servi à l'entraînement** |

**Diagnostic.** Les indices `frame_000…frame_256` correspondent à un échantillonnage régulier de `HD_CCTV.mp4` (1282 frames à 13,09 fps ÷ 5 ≈ 257). Le rapport d'aspect du contenu letterboxé est celui de la vidéo de démonstration. **Conclusion : le jeu d'entraînement est extrait du clip qui sert à la démonstration.**

Même sans chevauchement d'indices, les splits sont **temporalement entrelacés** : `frame_005` (valid) est encadrée par `frame_004` et `frame_006` (train). Les mêmes personnes, le même éclairage et le même fond apparaissent de part et d'autre. Un score élevé sur `valid`/`test` mesure donc la **mémorisation du clip**, pas la généralisation.

**Métriques réellement présentes dans le notebook (extraites des sorties le 2026-11-04) :**

| Élément | Valeur constatée |
|---|---|
| Environnement d'entraînement | Ultralytics **8.4.50**, torch **2.10.0+cu128**, Tesla T4 |
| Modèle de départ | `yolo11n.pt`, 100 époques, `imgsz=640` |
| Modèle obtenu | YOLO11n, 101 couches, **2 582 347 paramètres**, 6,3 GFLOPs |
| Validation (47 images, 634 instances) | P **0,900** / R **0,838** / **mAP50 0,905** / mAP50-95 0,672 |
| Test qualitatif hors clip | `E43A inside the Retail store.mp4` (1 810 frames) : 7–8 personnes détectées par frame, **sans vérité terrain** |

Les chiffres de validation sont donc **en distribution (même clip)** et ne doivent jamais être présentés comme une généralisation. Le test hors clip existe mais reste **qualitatif** : aucune annotation ne permet d'en tirer un mAP. `best.pt` est présent à la racine du dépôt (5,48 Mo, SHA-256 `A097EC74…`) et correspond bien au YOLO11n décrit ci-dessus.

**Décision imposée (D-11) :**
1. Les métriques du notebook (`mAP50`, etc.) ne sont **jamais** présentées comme une performance de généralisation. Elles sont étiquetées « **en distribution, même clip** ».
2. Pour la soutenance, on ajoute une **mesure honnête** : split temporel strict 0–70 s (train) / 70–98 s (test), ou, à défaut de temps de réentraînement, comparaison `best.pt` vs `yolo11n` COCO sur les frames de la dernière tranche.
3. Le `manifest.json` et le dashboard portent la mention : `evaluation_scope = "same_clip"`.

**Ce qu'il faut pour aller plus loin :** le `data.yaml` du **v2** réellement utilisé (les poids `best.pt` sont désormais disponibles). Le dataset livré reste le **v1** ; les métriques du notebook ne sont donc pas reproductibles à partir du zip fourni.

**Apport du dataset 3 vidéos (2026-11-06) :** E6 (§1.7) fournit un **benchmark de détection cross-vidéo** sur V03 (mAP50 0,915). Il ne mesure que le détecteur, pas le tracking ni M3 ; le pipeline produit reste donc `same_clip` (D-11, D-14). **Le re-split `dataset_v2` (2026-11-07) ne conserve pas ce holdout :** V03 est dans son train, donc ses métriques sont en distribution mêlée (§1.8, D-15). Un split **par vidéo** a été reconstruit pour un futur réentraînement, avec V03 entièrement en test (§1.9, D-16) ; ce réentraînement a été exécuté le 2026-11-13 et **n'atteint pas** `best.pt` sur V03 (§1.12, D-19), donc `best.pt` reste en production.

---

## 1. [TECH_STACK]

### 1.1 Environnement constaté

| Élément | Constat | Conséquence |
|---|---|---|
| OS | Windows 10 Pro 22H2, build 19045 | Fin de support Microsoft le 2025-10-14 ; acceptable en dev isolé, non recommandé en production. |
| CPU | Intel Core i7-7500U, 2 cœurs / 4 threads | Inférence CPU possible en offline, pas de temps réel. |
| GPU | Intel HD Graphics 620, 1 Go partagé ; aucun CUDA | **Aucun entraînement local réaliste** ; entraînement YOLO sur GPU cloud obligatoire ou fallback pré-entraîné. |
| RAM | 16 Go | Suffisant pour l'inférence CPU et les artefacts Parquet. |
| Disque C: | **3,1 Go libres** | **Interdit pour le projet** : aucun environnement, aucun cache. `TEMP`/`TMP` doivent être redirigés vers D:. |
| Disque D: | **17,9 Go libres** (jusqu'à 88 Go libérables) | Cible d'installation ; pic estimé ≈ 10 Go ; libérer ≥ 25 Go recommandé (§0.6). |
| Python | 3.10.11 (Windows Store) | **INTERDIT** : Python 3.10 est EOL depuis le 2026-10-01. |
| Git | **installé le 2026-11-06** : Git for Windows 2.56.0 sous `D:\Git` | Traçabilité par commits **et** par empreintes SHA-256 du manifeste ; aucune écriture sur C:. |
| Python | 3.10.11 (Windows Store) | **INTERDIT** : Python 3.10 est EOL depuis le 2026-10-01. |
| FFmpeg | absent | Non bloquant : OpenCV embarque son décodeur ; FFmpeg restera optionnel pour inspection/transcodage. |
| Node/npm | absents | Non nécessaires : dashboard Streamlit, pas de frontend React. |
| Base de code | `cctv_heatmap.rar` (14 Mo) déposé le 2026-11-04 | Prototype existant audité en §1.5 ; décision d'évolution à approuver. |
| Dataset | `retail.v1i.yolov11.zip` (40,8 Mo), 620 images, 1 classe `Person` | Audité en §1.6 ; extrait du clip de démonstration (§0.7). |
| Poids fine-tunés | **`best.pt` présent** (5,48 Mo, SHA-256 `A097EC74…`) | Modèle principal (`models/best.pt`) ; fallback `yolo11n.pt` COCO si le fichier manque. |

### 1.2 Versions épinglées (vérifiées sur PyPI/GitHub le 2026-11-04)

| Composant | Version retenue | Date de publication | Justification / note |
|---|---:|---|---|
| Python | **3.13.18** | branche 3.13 | Dernière 3.13 ; support jusqu'au 2029-10-31 ; wheels cp313 disponibles pour tout le stack. |
| Git for Windows | **2.56.0.windows.4** | 2026-10-26 | Installé le 2026-11-06 sous `D:\Git` ; utilisé pour les commits, les empreintes SHA-256 restant la référence d'exécution. |
| PyTorch | **2.15.0** | 2026-10-28 | Wheel CPU `cp313-win_amd64` (121 Mo) pour l'inférence locale ; build CUDA séparé pour l'entraînement cloud. |
| torchvision | **0.29.2** | 2026-10-28 | Requiert `torch>=2.14` ; cohérent avec 2.15.0. |
| Ultralytics | **8.4.202** | 2026-11-03 | Dernière stable PyPI vérifiée ; YOLO11 + ByteTrack ; poids `yolo11n.pt` / `yolo11s.pt`. Licence **AGPL-3.0** à traiter. |
| OpenCV | **4.12.0.88** | 2025-07-07 | Dernière 4.x stable avec wheel Windows abi3 ; 4.13.0.90 est explicitement exclue par Ultralytics ; 5.0.0.93 est trop récente pour être retenue sans validation. |
| NumPy | **2.2.6** | 2026-01-15 | **Plafond amont** : `opencv-python 4.12.0.88` exige `numpy<2.3` ; `2.5.4` provoque `ResolutionImpossible` (vérifié le 2026-11-04). 2.2.6 est la dernière 2.2.x. |
| pandas | **3.1.0** | 2026-10-22 | Tables d'artefacts ; supporté par Streamlit 1.66 (`pandas<4`). |
| pyarrow | **26.0.1** | 2026-11-03 | Backend Parquet ; Streamlit accepte `<27`. |
| Pydantic | **2.14.2** | 2026-10-29 | Validation stricte de `zones.json` et de la configuration. |
| Streamlit | **1.66.1** | 2026-10-21 | Dashboard local, zéro frontend Node. |
| Plotly | **7.1.0** | 2026-09-15 | Trajectoires, heatmaps, distributions. |
| lap | **0.5.14** | 2026-11-03 | Affectation linéaire pour ByteTrack. |
| pytest | **9.2.0** | 2026-10-27 | Tests unitaires et smoke tests. |
| ruff | **0.17.3** | 2026-10-27 | Lint/format, zéro configuration superflue. |

**Vérification du 2026-11-04 (PyPI JSON API + GitHub Releases) :** toutes les versions ci-dessus sauf Ultralytics ont été confirmées comme dernières stables à cette date. Ultralytics a publié `8.4.202` le 2026-11-03 à 23:32 UTC (après la rédaction initiale) ; c'est désormais la version retenue. Roues Windows confirmées : `torch-2.15.0-cp313-cp313-win_amd64.whl` (121 Mo), `torchvision-0.29.2-py3-none-win_amd64.whl`, `opencv_python-4.12.0.88-cp37-abi3-win_amd64.whl` (compatible 3.13 via abi3). Contraintes amont vérifiées : Ultralytics exige `numpy>=1.23` et `opencv-python>=4.7.0,!=4.13.0.90` ; Streamlit 1.66.1 exige `pandas<4`, `pyarrow<27`, `numpy<3` ; **opencv-python 4.12.0.88 exige `numpy<2.3`**, ce qui fixe NumPy à 2.2.6 (arbitrage du 2026-11-04). Git for Windows : `v2.56.0.windows.4` (2026-10-26). Python 3.13.18 est la dernière patch 3.13 (EOL 2029-10-31).

### 1.3 Dépendances volontairement rejetées

| Dépendance | Raison du rejet |
|---|---|
| Python 3.10 / 3.11 | 3.10 EOL ; 3.11 EOL 2027-10-31, fenêtre trop courte. |
| `torchreid` 0.2.5 (2022) | Non maintenu, incompatible avec les versions récentes de PyTorch. |
| `py-motmetrics` 1.4.0 (2022) | Stale ; remplacé par TrackEval 1.3.0. |
| Dépôt original `ifzhang/ByteTrack` | Pas de release maintenue ; l'implémentation ByteTrack d'Ultralytics 8.4.201 est utilisée. |
| `boxmot` 26.0.0 | Maintenu, mais épingle OpenCV 4.11, pandas <3, pyarrow <24 ; conflits inutiles pour notre usage. |
| React / Node / FastAPI | Aucun besoin d'API ou de frontend séparé ; Streamlit lit directement les artefacts. |
| Base de données, Docker, Kubernetes, file de messages | Hors périmètre d'un prototype offline mono-processus. |

### 1.4 Contraintes légales à tracer

- **Ultralytics AGPL-3.0** : usage recherche/prototype acceptable ; toute distribution commerciale propriétaire exige une licence Ultralytics Enterprise ou un remplacement de modèle. Décision à acter avant industrialisation.
- **CCTV / données personnelles** : pas de reconnaissance faciale, pas de démographie, pas d'identification nominale. Les `track_id` sont pseudonymes. Les crops ne sont pas conservés par défaut. Une DPIA et une base légale (intérêt légitime / consentement selon le contexte) sont hors périmètre technique mais doivent être documentées avant tout déploiement réel.

### 1.5 Audit du prototype existant (`cctv_heatmap`, 2026-11-04)

**Nature :** pipeline mono-caméra **temps réel frame-par-frame**, prototype de démonstration fonctionnel, et non le système d'artefacts offline décrit en §2. Il constitue une base de réutilisation partielle, pas une implémentation conforme.

**Inventaire :**

| Fichier | LOC | Rôle réel | Verdict |
|---|---:|---|---|
| `main.py` | 429 | Boucle unique : YOLO11n → ByteTrack → ReID online → linkage online → metrics → heatmap → overlay/MP4/CSV/PNG | **Refondre** en orchestration offline |
| `core/detector.py` | 177 | Wrapper Ultralytics `model.track()` + dataclass `Detection` | **Réutiliser** (quasi tel quel) |
| `core/heatmap.py` | 205 | Accumulateur gaussien, overlay, export PNG | **Réutiliser** en ajoutant l'export de la matrice brute |
| `core/zone_manager.py` | 258 | `Zone` + annotateur interactif OpenCV + `draw_zones` | **Réutiliser l'annotateur**, **refondre le schéma** |
| `core/metrics_DST.py` | 599 | BPA, Dempster, `MetricsEngine`, export CSV | **Extraire le noyau DST**, refondre le moteur |
| `core/reid.py` | 262 | Re-ID online par histogramme HSV + position, fenêtre 3 s | **Remplacer** par Re-ID post-hoc |
| `core/tracklet_linking.py` | 571 | Linkage online par coût position/apparence/temps, Hongrois toutes les 60 frames | **Refondre** en linkage offline auditable |
| `core/kalman_filter.py` | 179 | Filtre Kalman 2D | **Retirer** : non importé ; ByteTrack embarque déjà un Kalman |
| `core/lrp_explainability.py` | 210 | LRP / saliency sur les détections | **Retirer du périmètre** : non demandé, `zennit` absent des dépendances |
| `utils/dashboard.py` | 373 | Overlay OpenCV temps réel | **Rétrograder** en outil de debug |
| `utils/dashboard_streamlit.py` | 453 | Dashboard Streamlit **live**, non connecté aux artefacts | **Remplacer** par le dashboard post-hoc |
| `app.py` | 112 | Démo Streamlit avec valeurs codées en dur (`zones=[]`, 12/27 clients) | **Retirer** : ce n'est pas un dashboard fonctionnel |
| `zone_performance_figure.py` | 435 | Rapport statique Matplotlib depuis `metrics_summary.csv` | **Conserver comme diagnostic**, hors produit |
| `requirements.txt` | 11 | Contraintes `>=` non épinglées ; Streamlit absent | **Remplacer** par `pyproject.toml` + `requirements.txt` épinglé (D-12) |

**Données fournies :**

| Élément | Constat |
|---|---|
| `HD_CCTV.mp4` | 634×360 px, 13,09 fps, 98 s, 8,4 Mo, H.264 |
| `yolo11n.pt` | 5,6 Mo, poids COCO pré-entraîné |
| `zones.json` | 3 zones mono-couche : `caisse`, `centre`, `entree` (coordonnées cohérentes avec 634×360) |
| Annotations | **Aucune** (détection, MOT, paires Re-ID) |
| Autres vidéos | **Absentes** : 1 seule des 3 vidéos annoncées est dans l'archive |
| Tests / logs / manifeste | **Aucun** |
| Git | **Aucun** |

**Défauts critiques identifiés (à corriger avant toute réutilisation) :**

1. `core/metrics_DST.py:353-359` : `t.bboxes.append(t.bboxes)` et `t.appearances.append(t.appearances)` créent des listes auto-référentes. Doit être `det.bbox` et un crop/appearance réel ; sinon croissance mémoire et données corrompues.
2. `core/reid.py` et `core/tracklet_linking.py` utilisent `time.time()` : la Re-ID dépend de l'horloge murale, donc **non reproductible** en traitement offline. **Corrigé** (D-26, §1.19) : la fenêtre de récupération est exprimée en frames, plus aucune horloge murale n'entre dans la décision.
3. `core/tracker_config.yaml` : `track_buffer: 90` commenté « 3 s à 30 fps » ; à 13,09 fps réel, cela vaut **6,9 s**.
4. Zones : mono-couche, sans taxonomie fonctionnelle/commerciale, sans priorité ni résolution de chevauchement, sans hystérésis ; la première zone correspondante gagne.
5. M3 : DST seul, sans score pondéré de référence, sans `Bel/Pl/U/K`, sans conflit ni décision `E/¬E/undecided`. `D_norm` mesure l'inverse du **chemin cumulé**, pas la proximité au centre de zone ; les revisites sont globales, pas par zone.
6. Heatmap : normalisée par le maximum et pondérée par le dwell, donc **ce n'est pas une densité de points de pied** ; la matrice brute n'est pas persistée.
7. Aucun artefact `tracks/events/visits/observations`, aucun `manifest.json`, aucun test, aucune journalisation, aucun verrou de versions.
8. `app.py` est une maquette ; `dashboard_streamlit.py` attend un flux live, pas des artefacts.
9. README obsolète (`metrics.py`, YOLOv8, DeepSORT) par rapport au code (`metrics_DST.py`, YOLO11, ByteTrack).
10. Double résolution d'identité (ReID puis linker) dans `main.py`, sans preuve ni score de liaison auditable.
11. `core/tracker_config.yaml` est **incompatible avec Ultralytics ≥ 8.4** : il ne contient pas la clé `fuse_score` que ByteTrack lit désormais (`AttributeError: 'IterableSimpleNamespace' object has no attribute 'fuse_score'`, constaté le 2026-11-04 avec 8.4.202). Le legacy n'épingle pas sa version (`ultralytics>=8.2.0`) : il n'est donc plus reproductible tel quel.

**Conséquence sur le plan :** le prototype ne remplace pas MS0–MS8 ; il fournit un noyau réutilisable et une **baseline de référence**. MS0 doit exécuter ce prototype sur `HD_CCTV.mp4` avant toute refonte ; MS1 doit migrer `zones.json` vers le schéma dual ; MS5 doit remplacer Re-ID/linkage ; MS6 doit compléter le DST par le score pondéré et les sorties de croyance.

**Baseline effectivement exécutée (2026-11-04, headless) :**

| Élément | Valeur constatée |
|---|---|
| Code exécuté | `legacy/cctv_heatmap/main.py` **non modifié** |
| Contournement nécessaire | `PYTHONIOENCODING=utf-8` (sinon `UnicodeEncodeError` cp1252) + `tracker_config.yaml` externe avec `fuse_score: true` (défaut #11) |
| Début → fin | 16:27:39 → 17:52:44, soit **85 min 05 s** |
| Débit | ≈ **0,25 frame/s** (1 283 frames) sur 2 cœurs CPU |
| Pistes brutes | **19** |
| Sorties | `output_tracked.mp4` (29,7 Mo), `heatmap_final.png` (0,28 Mo), `metrics_summary.csv` (19 lignes) |
| Zone de sortie | `runs/legacy_baseline/` |

Ce débit — 85 minutes pour 98 s de vidéo — est la justification chiffrée de la refonte : la cible doit tenir le run complet en moins de 15 min (§0.3, S3).

**État après MS7 (2026-11-15).** Les chiffres ci-dessus décrivent la baseline **avant correction**, conservée dans `runs/legacy_baseline/`. Le legacy a ensuite reçu une correction **ciblée des métriques**, autorisée par l'auteur (D-25, §1.18) : la baseline pré-correction reste archivée et les corrections sont couvertes par `tests/test_legacy_metrics.py`. Le legacy n'est toujours pas le produit livré et ne prétend à aucune justesse d'identité.

### 1.6 Audit du dataset et du notebook d'entraînement (reçus le 2026-11-04)

**Fichiers déposés :**

| Fichier | Taille | Nature |
|---|---:|---|
| `retail.v1i.yolov11.zip` | 40,8 Mo | Dataset Roboflow `retail` **v1**, 620 images, 1 classe `Person` |
| `PFe_Detection_Yolo11(2).ipynb` | 9,6 Mo | Notebook Colab d'entraînement, 28 cellules (images de résultats incluses) |
| `best.pt` | 5,48 Mo (déplacé vers `models/best.pt`) | Poids fine-tunés YOLO11n, `names {0: 'Person'}`, 2 582 347 paramètres |

**Contenu du dataset (vérifié) :**

| Split | Images | Boîtes | Frames sources distinctes |
|---|---:|---:|---:|
| train | 549 | 5 640 | 183 (×3 augmentations) |
| valid | 47 | 634 | 47 |
| test | 24 | 351 | 24 |
| **Total** | **620** | **6 625** | **254** |

- Aucune image sans annotation ; 10,3 boîtes/image en moyenne sur train (13,5 sur valid, 14,6 sur test).
- Préprocessing Roboflow : auto-orientation + **resize 640×640 « Fit (black edges) »**.
- Augmentation : flip horizontal 50 %, rotation ±10°, luminosité ±15 %, flou gaussien 0–1,7 px, bruit sel-et-poivre 0,1 %.
- Classes : `nc: 1`, `names: ['Person']`. Licence CC BY 4.0.

**Contenu du notebook (vérifié) :**

| Cellule | Contenu | Remarque |
|---|---|---|
| 4 | `Roboflow(...).project("retail-3sqon").version(2)` | **v2**, pas la v1 fournie |
| 5 | `yolo task=detect mode=train data=... model="yolo11n.pt" epochs=100 imgsz=640` | entraînement de base, **sans early stopping ni patience déclarée** |
| 13 | `yolo mode=val model=.../weights/best.pt` | validation sur le `valid` du v2 |
| 15, 19, 21 | prédictions sur `test/images`, une image externe, une vidéo externe | démonstration qualitative |
| 25, 26 | `zip -r retail_dataset.zip`, `zip -r runs.zip` | archives Colab non rapatriées |
| — | aucune graine (`seed`) fixée, aucun split temporel, aucun export de métriques JSON | **non reproductible en l'état** |

**Écarts à corriger avant la soutenance :**
1. Le zip est **v1**, le notebook entraîne sur **v2** → les 47 images de `valid` du zip ne sont pas celles qui ont produit les courbes de la cellule 10.
2. `best.pt` absent : ni inférence possible avec le modèle fine-tuné, ni comparaison avec COCO.
3. Aucune graine ni journal d'entraînement : les chiffres du notebook ne sont pas reproductibles.
4. Split **entrelacé temporellement** : voir §0.7 — les métriques sont « même clip », pas une généralisation.

### 1.7 Dataset annoté 3 vidéos (reçu le 2026-11-06) — benchmark externe E6

> **Mise à jour 2026-11-07 :** le dossier `dataset/` (LabelMe) a été **remplacé** par `dataset_v2/` (YOLO, re-split par blocs). Les mesures E6 ci-dessous restent l'**historique de référence** sur le holdout V03 d'origine, conservé dans `data/processed/yolo_person/`. Voir §1.8 pour le re-split en distribution et §1.9 pour le split par vidéo.

**Nature.** Export **LabelMe 7.9.1** : rectangles, classe unique `Person`, `imageData` embarqué dans chaque JSON, images et JSON côte à côte dans `dataset/images/<split>/`. Le dossier `dataset/labels/` est vide : la vérité terrain est dans les JSON. `dataset/` reste **hors dépôt** (`.gitignore`) ; le dataset converti est sous `data/processed/` (non versionné).

**Découpage fourni (`dataset/splits.json`, `group_by = "video"`), accepté tel quel :**

| Unité | Split | Images annotées | Boîtes | Résolution | Remarque |
|---|---|---:|---:|---|---|
| V02 | train | 61 | 244 | 640×360 | 4,0 personne/frame |
| V01 | val | 99 | 1 330 | 634×360 | `HD_CCTV.mp4` (écart moyen 1,96) ; 13,4 personnes/frame |
| V03 | test | 144 (+69 sans JSON) | 176 | 640×360 | 1,2 personne/frame ; vidéo distincte |
| **Total** | | **304** | **1 750** | | 0 boîte hors cadre, 0 doublon |

- **Aucun chevauchement de frames** entre splits (séparation par vidéo). V01 est le clip de démonstration ; V03 est une autre vidéo.
- **Qualité :** 1 boîte dégénérée ignorée (val) ; aire médiane des boîtes 2,08 % (train) / 1,28 % (val) / 9,7 % (test). V01 est intrinsèquement plus difficile (personnes plus petites et plus nombreuses) : les mAP V01 et V03 ne sont pas comparables directement.
- **69 images V03 sans JSON :** auditées avec `best.pt` à `conf ≥ 0,25`. 42 n'ont aucune détection ; 27 ont une seule détection faible (0,26–0,54) sur une **boîte statique identique** en bas à gauche (≈ x 36–43, y 220–233, jusqu'au bord bas), interprétée comme un objet fixe. Elles sont traitées comme **négatifs**, pas comme des personnes manquées. Limite : l'absence d'annotation est un choix de l'annotateur, non une vérité terrain vérifiée.

**Conversion outillée (`scripts/prepare_dataset.py`, testé) :**

```powershell
& '.\.venv\python.exe' scripts\prepare_dataset.py --source dataset --out data\processed\yolo_person
```

| Split | Images écrites | Boîtes | Sans JSON |
|---|---:|---:|---:|
| train | 61 | 244 | 0 |
| val | 99 | 1 330 | 0 |
| test | 144 | 176 | 69 (ignorées, `--missing skip`) |
| **Total** | **304** | **1 750** | **69** |

- `--missing skip|negative|error` rend la politique explicite ; `skip` est le défaut retenu.
- Sortie : `data/processed/yolo_person/` + `data.yaml` (1 classe `Person`) + `audit.json`, et `yolo_person.zip` (45,11 Mo) prêt pour Colab. Vérification : 304 fichiers de labels, 1 750 lignes, **0 ligne invalide**.

**E6 — détection seule (`yolo val`), poids `models/best.pt` inchangés :**

| Split | Vidéo | Images | Instances | P | R | mAP50 | mAP50-95 | Inférence |
|---|---|---|---:|---:|---:|---:|---:|---:|
| val | V01 (`HD_CCTV`, même clip) | 99 | 1 330 | 0,858 | 0,819 | 0,846 | 0,464 | 113 ms/img |
| test | V03 (autre vidéo) | 144 | 176 | 0,986 | 0,805 | **0,915** | **0,558** | 104 ms/img |

Artefacts : `runs/detect/runs/eval_new_dataset/best_on_V01/` et `best_on_V03/` (`metrics.json`, matrices de confusion, courbes PR). **Portée :** E6 mesure le **détecteur**, pas le pipeline de tracking/M3. Les métriques produit restent `evaluation_scope = "same_clip"` (D-11) ; E6 ne transforme pas le produit en système cross-vidéo. V03 n'apparaît pas dans l'ancien dataset v1 (254 frames issues d'un seul clip, identifié comme V01) ; la provenance exacte du dataset v2 d'entraînement n'étant pas versionnée, l'absence de V03 à l'entraînement reste une **inférence forte, non une preuve**.

**Décision (D-14) :** le dataset 3 vidéos devient le **benchmark externe de détection** ; `best.pt` reste le modèle de production avant la soutenance. Un ré-entraînement Colab est possible avec `yolo_person.zip`, mais le train ne contient que 61 images : un remplacement des poids exigerait un gain net sur V03, et ne changerait pas le périmètre `same_clip` du pipeline produit.

### 1.8 Re-split `dataset_v2` (2026-11-07) — split en distribution, pas un benchmark externe

**Ce qui a changé.** `dataset/` (LabelMe, 373 frames) a été remplacé par `dataset_v2/` (YOLO, 343 images). Le re-split (`resplit.json`) utilise `seed = 238`, `block = 10`, `gap = 2` : des blocs de 10 frames sont tirés, 2 frames sont retirées entre blocs, puis les blocs sont répartis aléatoirement. 30 frames sont retirées, 0 doublon d'image, et les 279 labels annotés sont **identiques** aux anciens (0 différence). Les 64 images V03 sans label sont les négatifs déjà audités (25 détections faibles sur une boîte statique identique, 1 seule ≥ 0,5).

| Split | Images | Labels | Boîtes | V01 / V02 / V03 |
|---|---:|---:|---:|---|
| train | 239 | 194 | 1 002 | 55 / 39 / 145 |
| val | 52 | 41 | 336 | 18 / 8 / 26 |
| test | 52 | 44 | 265 | 18 / 8 / 26 |
| **Total** | **343** | **279** | **1 603** | **91 / 55 / 197** |

- **Aucune ligne de label invalide** ; `data.yaml` fourni pointait vers `D:\Master2\PFE\...` et a été remplacé par des chemins relatifs portables (`train: images/train`, etc.), testés localement. Archive Colab prête : `data/processed/yolo_person_v2.zip` (51,37 Mo, 343 images, 279 labels, `data.yaml` relatif).
- **Fuite temporelle :** les blocs adjacents d'une même vidéo sont séparés d'environ **3 s** (gap de 2 images échantillonnées) et tombent dans des splits différents. Exemple V01 : `b00 train`, `b01–b02 val`, `b03–b06 train`, `b07–b08 test`, `b09 train`. Les mêmes personnes et le même fond peuvent donc chevaucher train/val/test : **ce n'est pas un split indépendant**.
- **V03 n'est plus un holdout :** 145 images V03 sont dans `train`, 26 dans `val`, 26 dans `test`. Un modèle entraîné sur `dataset_v2` ne peut donc **pas** être évalué sur V03 comme vidéo inconnue.

**Mesure du modèle actuel sur `dataset_v2` (détection seule, `best.pt` inchangé) :**

| Split | Images | Boîtes | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| val | 52 | 336 | 0,902 | 0,793 | 0,836 | 0,463 |
| test | 52 | 265 | 0,813 | 0,800 | 0,861 | 0,504 |

Ces chiffres sont **en distribution mêlée** (V01 vu à l'entraînement, V02/V03 non) et ne remplacent pas E6 : le test V03 d'origine (144 images, 176 instances, mAP50 0,915) reste la référence cross-vidéo. Le test `dataset_v2` ne contient que 26 images V03.

**Décision (D-15) :** `dataset_v2` est un **split d'entraînement en distribution**, pas un benchmark externe. `best.pt` reste inchangé avant la soutenance. Pour un futur ré-entraînement avec une revendication cross-vidéo, il faut reconstruire un split **par vidéo** (train V01+V02, test V03) ; entraîner sur `dataset_v2` puis évaluer V03 serait une fuite.

### 1.9 Split par vidéo reproductible (2026-11-07) — protocole de référence pour un futur réentraînement

**Objectif.** Construire un split qui garde **V03 entièrement hors de l'entraînement**, afin de permettre une évaluation cross-vidéo honnête. Le split est dérivé des mêmes 343 images que `dataset_v2` (aucune nouvelle annotation) ; seules les frontières changent.

**Règle :**

- `test` = **V03 entier** : 197 images, dont 133 annotées (163 boîtes) et 64 négatifs sans label.
- `val` = **fin temporelle de V01** : 18 dernières images (indices 1027–1274), soit 20 % de V01 ; le train V01 s'arrête à l'indice 1014, sans index commun.
- `train` = tout le reste : début de V01 (73 images) + **V02 entier** (55 images).

| Split | Images | Labels non vides | Négatifs | Boîtes | Composition |
|---|---:|---:|---:|---:|---|
| train | 128 | 128 | 0 | 1 240 | V01 début + V02 |
| val | 18 | 18 | 0 | 200 | V01, indices 1027–1274 |
| test | 197 | 133 | 64 | 163 | V03 entier |
| **Total** | **343** | **279** | **64** | **1 603** | 91 V01 + 55 V02 + 197 V03 |

Chaque image possède un fichier `.txt` ; les **64 négatifs V03** sont des fichiers vides explicites. `audit.json` compte donc `labels = 133`, `negatifs = 64`, pour 197 fichiers de labels.

**Reproductibilité.** `scripts/build_video_split.py` (testé) applique cette règle et écrit `images/`, `labels/`, `data.yaml` et `audit.json`. Vérification sur `dataset_v2` : les 343 images, les 343 labels et `data.yaml` sont **identiques octet pour octet** au split existant ; `audit.json` est identique hors champ `sortie`. Archive Colab : `data/processed/yolo_video_split.zip` (51,39 Mo, 343 images, 343 labels, `data.yaml` relatif).

```powershell
& '.\.venv\python.exe' scripts\build_video_split.py --source dataset_v2 --out data\processed\yolo_video_split
```

**Mesure du modèle actuel (`best.pt` inchangé, détection seule) :**

| Split | Vidéo | Images | Boîtes | P | R | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|
| val | fin de V01 (même caméra) | 18 | 200 | 0,863 | 0,820 | 0,876 | 0,507 |
| test | **V03 (autre vidéo)** | 197 | 163 | 0,992 | 0,812 | **0,912** | **0,558** |

- Le test V03 inclut les **64 négatifs** ; il est donc plus complet que l'ancien E6 (144 images / 176 instances). Les valeurs sont cohérentes avec E6 (mAP50 0,915 ; mAP50-95 0,558).
- `val` est une fin de V01 : elle sert au réglage, **pas** à la généralisation. Seul `test` V03 est cross-vidéo.
- **Aucun réentraînement à cette date** (2026-11-07) : `best.pt` reste le modèle de production. La provenance du modèle v2 n'est pas versionnée ; l'absence de V03 dans son entraînement reste une **inférence forte, pas une preuve**. Le réentraînement du split 293 a depuis été exécuté (2026-11-13) et **n'est pas adopté** (§1.12, D-19).
- Pour un futur réentraînement, ce split est le bon protocole : V03 reste hors de `train` et ne doit pas servir au réglage.

**Décision (D-16) :** le **split par vidéo** devient le protocole de référence pour tout futur réentraînement : `train` V01 début + V02, `val` fin de V01 (18 images), `test` V03 entier (197 images, 64 négatifs). Générateur `scripts/build_video_split.py`, archive `data/processed/yolo_video_split.zip` (51,39 Mo). `best.pt` reste inchangé avant la soutenance ; un réentraînement Colab est possible mais non planifié. Réentraînement du split 293 exécuté le 2026-11-13 et rejeté (§1.12, D-19).

---

### 1.10 Modèle externe `yolo11n_person_conf050.pt` (2026-11-12) — évalué, non adopté

**Objet.** Un second détecteur, entraîné hors dépôt (Colab, 50 epochs), a été fourni le 2026-11-12 avec **son export complet** : dataset annoté, `args.yaml`, `results.csv`, notebook et prédictions vidéo. L'export lève les incertitudes de §1.9 quant à la provenance.

| Élément | Valeur |
|---|---|
| Modèle fourni | `models-20261112T104407Z-1-001/models/yolo11n_person_conf050.pt`, 5 505 626 octets, SHA-256 `39e998f217dd35a461651b8fd7bd1dd51662134efcb6883014946c64e1152bf3` |
| Identité | **octet pour octet** avec `runs/yolo11n_T4_T44/weights/best.pt` de l'export ; le notebook le copie en fin de run |
| Run | `yolo11n_T4_T44`, 50 epochs, meilleur epoch **47** (`results.csv`), `imgsz 640`, `batch 16`, AdamW (`lr0 0,002`, `lrf 0,01`), `seed 0`, `deterministic`, `patience 20`, `close_mosaic 10` |
| Métriques annoncées | P 0,965 / R 0,779 / mAP50 0,888 / mAP50-95 0,648 (epoch 47, identiques à `train_metrics` du checkpoint) |

**Le dataset d'entraînement est fourni.** `Detection_retail_2027-*/Detection_retail_2027/dataset` contient 293 images annotées, 1 classe `Person` (`data.yaml`), en split aléatoire Roboflow :

| Split | Images | V01 | V02 | V03 |
|---|---:|---:|---:|---:|
| train | 231 | 75 | 50 | 106 |
| val | 62 | 18 | 11 | 33 |
| **Total** | **293** | **93** | **61** | **139** |

Ce sont les 293 images de `D:\Detection\dataset` (identiques octet pour octet) : Roboflow a ré-encodé les JPEG d'un pool d'upload de **373 frames extraites à 1 img/s**, dont notre `data/processed/yolo_video_split` est un sous-ensemble **octet pour octet** (343/343). Les vidéos de l'export sont identiques à `videos/` (SHA-256), et `labels/*.cache` porte les chemins d'entraînement.

**Audit de recouvrement.** `scripts/audit_training_export.py` (testé) enchaîne export → pool d'upload (même radical, suffixe `_jpg.rf.<hash>` retiré) puis pool → split par vidéo (SHA-256) :

```powershell
& '.\.venv\python.exe' scripts\audit_training_export.py --export 'Detection_retail_2027-*\Detection_retail_2027\dataset' --upload-pool 'D:\Master2\dataset' --split data\processed\yolo_video_split --out runs\audit_training_export.json
```

| Notre split (§1.9) | Images | Vues dans `train` de l'export | Vues dans `val` de l'export | Non vues | Boîtes vues / total |
|---|---:|---:|---:|---:|---|
| train | 128 | 104 | 20 | 4 | 1 183 / 1 240 (95 %) |
| val | 18 | 11 | 5 | 2 | 175 / 200 (88 %) |
| **test (V03)** | **197** | **95** | **32** | **70** | **157 / 163 (96 %)** |

Au total, **267 des 343 images (78 %) et 1 515 des 1 603 boîtes (94,5 %)** de notre split sont des frames présentes dans l'export d'entraînement. **96 % des boîtes de test V03 ont donc été vues** par ce modèle : le test V03 n'est pas un holdout pour lui.

**Mesure sur le split par vidéo, séparée en vu / non vu** (détection seule, images et labels identiques pour les deux modèles) :

| Sous-ensemble V03 | Images | Boîtes | Modèle | P | R | mAP50 | mAP50-95 |
|---|---|---:|---|---:|---:|---:|---:|
| vues par l'export | 127 | 157 | `best.pt` | 0,991 | 0,834 | 0,923 | 0,569 |
| vues par l'export | 127 | 157 | `yolo11n_person_conf050` | 0,981 | 0,979 | **0,994** | **0,770** |
| non vues | 70 | 6 (+64 négatifs) | `best.pt` | 0,667 | 0,667 | 0,648 | 0,312 |
| non vues | 70 | 6 (+64 négatifs) | `yolo11n_person_conf050` | 0,992 | 1,000 | 0,995 | 0,582 |

- Le score global du nouveau modèle (0,994 / 0,758) est porté par les 127 images mémorisées : sur les 70 images non vues, il ne reste que **6 boîtes positives**.
- Sur les **64 images négatives non vues**, le nouveau modèle ne produit aucun faux positif (P 0,992 sur les 70 images) là où `best.pt` en produit environ deux (P 0,667) ; sur les 6 boîtes positives non vues, les deux modèles détectent, sans base statistique pour conclure (mAP50-95 0,582 contre 0,312).
- Le `val` interne du nouveau modèle (0,888 / 0,648) est lui aussi optimiste : **100 %** de ses frames de validation ont une frame d'entraînement à ±2 s (même séquence à 1 img/s, split aléatoire).
- `val` de notre split (fin de V01) est vu à 88 % : les 0,892 / 0,488 du nouveau modèle n'y mesurent pas non plus la généralisation.

**Décision (D-17) :** le modèle `yolo11n_person_conf050.pt` **n'est pas adopté** ; `models/best.pt` reste le modèle de production. Le gain apparent sur V03 est de la mémorisation (96 % des boîtes), et les 6 boîtes réellement non vues ne permettent pas de trancher, même si le comportement sur les 64 négatifs est meilleur. Le dossier fourni reste **hors dépôt** (`.gitignore`, `/models-*/`, `/runs-*/`, `/Detection_retail_2027-*/`) ; mesures dans `runs/eval_new_model_3videos/` (`new_on_val`, `new_on_test`, `old_on_val`, `old_on_test`, `test_seen`, `test_unseen`, `subset_manifest.json`) et `runs/audit_training_export.json`, tous non versionnés.

**Voie d'adoption (exécutée le 2026-11-13, non adoptée).** L'export apporte les annotations de V03 : appliquer la règle §1.9 à ses 293 images donne `train` = V01 début (74) + V02 (61) = 135, `val` = fin de V01 (19), `test` = V03 (139), puis réentraîner 50 epochs (123 s sur T4). V03 est alors réellement hors entraînement et la comparaison avec `best.pt` est légitime : le modèle obtenu fait **0,852 / 0,372** sur ces 139 images contre **0,911 / 0,594** pour `best.pt`, donc il n'est pas adopté (§1.12, D-19).

---

### 1.11 Split §1.9 dérivé de l'export, 293 images (2026-11-12) — construit et mesuré

**Objet.** Rendre D-17 testable : réentraîner les **293 images annotées de l'export** (`dataset/`, §1.10) avec le protocole §1.9, pour que V03 soit réellement hors entraînement. Le split est construit ; **le réentraînement a été exécuté le 2026-11-13 et rejeté (§1.12, D-19)**.

**Préparation de l'export.** `scripts/build_export_split.py` (10 tests) enchaîne :

1. renommage `V01_frame_000012_jpg.rf.<hash>.jpg` → `V01_000012.jpg` (nom d'origine) ;
2. conversion des **2 046 polygones** en boîtes `cls cx cy w h` ;
3. filtre de la classe 0 (`data.yaml` déclare `nc=1`, `Person`) : **7 objets classe 1 et 1 objet classe 2 écartés** ; `V02_000002` et `V03_000160` deviennent des **négatifs explicites** ;
4. suppression des **24 doublons exacts** produits par la conversion (Ultralytics les retirait déjà, mais les comptait comme labels dupliqués) ;
5. **redimensionnement 512×512 → 640×360** : Roboflow a **étiré** les JPEG (ni letterbox ni crop), donc le modèle fourni a appris une géométrie déformée ;
6. écriture de `resplit.json` puis application de la règle §1.9 par `scripts/build_video_split.py`.

```powershell
& '.\.venv\python.exe' scripts\build_export_split.py --source dataset --staging data\processed\export_293 --out data\processed\yolo_video_split_293 --resize 640x360
```

| Split | Images | Labels non vides | Négatifs | Boîtes | Composition |
|---|---:|---:|---:|---:|---|
| train | 135 | 134 | 1 | 1 707 | V01 début (74) + V02 (61) |
| val | 19 | 19 | 0 | 317 | V01, indices 78–98 |
| test | 139 | 138 | 1 | 172 | V03 entier (1 img/s, indices 8–204) |
| **Total** | **293** | **291** | **2** | **2 196** | 93 V01 + 61 V02 + 139 V03 |

La frontière de `val` est l'indice **78** (19 dernières frames V01) ; `train` s'arrête à 72. Aucun index V01 n'est commun aux deux.

**Baseline `best.pt` sur ce test (mêmes 139 images, mêmes labels) :**

| Split | Images | Boîtes | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| val | 19 | 317 | 0,961 | 0,630 | 0,731 | 0,479 |
| test | 139 | 172 | 0,946 | 0,855 | **0,911** | **0,594** |

- Ces valeurs sont **proches du test §1.9** (0,912 / 0,558 sur 197 images) alors que le test 139 n'en reprend que 127 : le sous-ensemble est représentatif.
- **Sans le retour à 640×360, `best.pt` tombe à 0,439 / 0,183** sur le même test : l'étirement 512×512 détruit la géométrie et rendrait toute comparaison fausse. C'est la raison du `--resize 640x360`.
- Les 139 images de test sont **toutes disjointes** du nouveau `train` ; 127 figurent aussi dans le test de référence, 12 sont hors de notre split. Le nouveau `train` recoupe le `train` de référence (123/135) mais cela n'affecte pas le test V03.
- Le `val` (19 frames, fin de V01) est disjoint du nouveau `train` : il sert au réglage, pas à la généralisation.

**Procédure de réentraînement (exécutée le 2026-11-13, §1.12).** Archive prête : `data/processed/yolo_video_split_293.zip` (35,72 Mo, `data.yaml` à chemins relatifs). Le notebook **`notebooks/train_export_video_split.ipynb`** (8 cellules, 4 tests) automatise la procédure : il monte Drive, localise le dataset par `data.yaml` dont `images/train` compte 135 JPEG, vérifie les comptes 135/19/139, **copie le dataset en local** (ne lit pas Drive à chaque batch), localise `best.pt`, entraîne, évalue les deux modèles sur `val` et `test`, écrit `verdict.json` selon D-18 puis recopie les artefacts dans Drive.

Prérequis : runtime **T4 GPU**, `MyDrive/PFEPFR/yolo_video_split_293/` extrait du zip, **le `best.pt` de production** (`models/best.pt`, 5 484 506 octets, SHA-256 `a097ec742a5babc58e0edc525f75dc62ec0b84dade77616a212adf8a0047d98b`) dans `MyDrive/PFEPFR/`. Le notebook échoue explicitement si le GPU manque, si les comptes de split diffèrent, si `best.pt` est introuvable **ou si son SHA-256 n'est pas celui du modèle de production** — c'est ce qui empêche de confondre la baseline avec `yolo11n_person_conf050.pt` (5 505 626 octets, `runs/yolo11n_T4_T44`).

**Coût mesuré.** Un entraînement de 2 epochs sur la machine locale (CPU i7-7500U, 2 cœurs, `cache='ram'`) prend **151 s par epoch** (validation incluse) : 50 epochs y coûteraient **≈ 2 h 05**. Sur T4, le run réel du 2026-11-13 a pris **123 s** pour 48 epochs (§1.12). Colab est donc la voie nominale ; le CPU local ne sert qu'à vérifier que la boucle tourne (2 epochs : mAP50 0,438 / 0,177, valeur non interprétable).

```python
# cellules 4 et 5 du notebook, résumées
model = YOLO('yolo11n.pt')                       # poids COCO, comme le run T4_T44
model.train(
    data=str(DATA / 'data.yaml'),
    epochs=50, imgsz=640, batch=16, device=0, workers=2,
    optimizer='AdamW', lr0=0.002, lrf=0.01,      # hyperparamètres résolus de T4_T44
    patience=20, seed=0, deterministic=True, close_mosaic=10,
    project='/content/runs', name='yolo11n_export_video_split',
)

# mêmes 139 images, mêmes labels, pour les deux modèles
for tag, weights in (('best_pt', BEST_PT), ('export_video_split', NEW_PT)):
    for split in ('val', 'test'):
        metrics = YOLO(str(weights)).val(data=str(DATA / 'data.yaml'), split=split,
                                         imgsz=640, device=0, workers=0, plots=False)
```

Sorties attendues dans `MyDrive/PFEPFR/runs_export_video_split/` : `best.pt`, `last.pt`, `results.csv`, `results.png`, `args.yaml`, `verdict.json`. Le notebook ne modifie ni le dépôt ni `models/best.pt` : l'adoption reste une décision manuelle après audit.

Évaluation locale d'un modèle téléchargé (CPU, ~30 s par split) :

```powershell
& '.\.venv\python.exe' -c "from ultralytics import YOLO; YOLO('best.pt').val(data='data/processed/yolo_video_split_293/data.yaml', split='test', imgsz=640, device='cpu')"
```

**Décision (D-18) :** le split ci-dessus est le seul jeu d'adoption. Le modèle réentraîné ne remplace `best.pt` que s'il dépasse **0,911 / 0,594** sur ces 139 images **et** ne régresse pas sur `val` (0,731 / 0,479). Sinon `best.pt` reste en production. Le run exécuté le 2026-11-13 échoue sur ce test et est rejeté : résultat mesuré en §1.12.

### 1.12 Réentraînement du split 293 exécuté (2026-11-13) — non adopté

**Run.** `yolo11n_export_video_split` sur Colab T4, protocole D-18. `args.yaml` confirme les hyperparamètres : `yolo11n.pt` COCO, `epochs 50`, `batch 16`, `imgsz 640`, `AdamW`, `lr0 0,002`, `lrf 0,01`, `seed 0`, `deterministic true`, `close_mosaic 10`, `amp true`. Le run s'arrête à **48/50 epochs** par `patience 20`, **meilleur epoch 28** ; durée **123 s**. L'arrêt anticipé exclut un sous-entraînement : la boucle a convergé puis plafonné.

**Résultat (mêmes 139 images, mêmes labels, split disjoint du train) :**

| Modèle | Split | Images | Boîtes | P | R | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| `best.pt` (production) | val | 19 | 317 | 0,961 | 0,630 | **0,731** | **0,479** |
| `export_video_split` | val | 19 | 317 | 0,896 | 0,669 | 0,803 | 0,540 |
| `best.pt` (production) | test | 139 | 172 | 0,946 | 0,855 | **0,911** | **0,594** |
| `export_video_split` | test | 139 | 172 | 0,902 | 0,799 | 0,852 | 0,372 |

**Lecture.**

- Sur `val` (fin de V01, même distribution que 74 des 135 images d'entraînement), le nouveau modèle **progresse** : +0,072 mAP50, +0,061 mAP50-95. C'est attendu : il voit cette caméra à l'entraînement.
- Sur `test` V03, il **régresse** : −0,059 mAP50 (−6,5 %) et surtout **−0,222 mAP50-95 (−37 %)**. La précision et le rappel baissent aussi (−0,045 / −0,055).
- L'écart entre les deux colonnes est le point clé : le modèle **trouve** encore les personnes sur V03 (mAP50 0,852) mais **localise mal** (mAP50-95 0,372). C'est un décalage de domaine (caméra, lumière, échelle) que 135 images d'une autre scène ne corrigent pas, pas un sous-entraînement — l'arrêt anticipé à l'epoch 48 et le plateau de `val` depuis l'epoch 28 le confirment.
- `best.pt` dispose de plus d'images d'entraînement (dataset v1, provenance non versionnée, §1.7) : le nouveau run n'en a que **135**, et son `val` meilleur (0,804 / 0,541) ne se transfère pas à V03.
- **Le score du modèle externe est maintenant expliqué** : ses 0,994 / 0,758 sur V03 venaient de la mémorisation (§1.10, D-17) ; la généralisation honnête du **même export**, mesurée ici sans recouvrement, est **0,852 / 0,372**, très en dessous de `best.pt`.
- **Reproductibilité** : le `best.pt` réévalué dans le notebook donne 0,9108 / 0,5939, identique à la mesure locale (0,910825 / 0,593919) ; la comparaison porte donc bien sur le même fichier et le même jeu.

**Décision (D-19) : `best.pt` reste le modèle de production.** Le run ne dépasse aucun des deux seuils de test (0,911 / 0,594). Ses poids ne sont **pas** adoptés ; le pipeline produit reste `same_clip` (D-11). Aucune nouvelle tentative n'est planifiée : pour battre `best.pt` il faudrait plus d'images annotées de V03 ou un réglage de domaine, pas un autre run sur les 135 mêmes images.

**Artefacts** (hors dépôt, `runs/` ignoré) : `runs/train_export_video_split_293/` contient `results.csv`, `results.png`, `args.yaml`, `verdict.json` et `audit.json` (compteurs, meilleur epoch, SHA-256 des fichiers). `args.yaml` : `879c60cf…cae02f` ; `results.csv` : `f6d70ffa…596e35` ; `verdict.json` : `c2e8a34b…f56534`.

### 1.13 MS3 — tracking ByteTrack épinglé, instrumenté et évaluable (2026-11-13)

**Objet.** MS2 est validé par l'auteur. MS3 demande des tracks stables, les paramètres du tracker dans le manifeste, des métriques MOT et une reproductibilité à ±1 %. Le code de tracking existait déjà (wrapper Ultralytics) ; cette étape le rend **auditable** et fournit l'outillage de mesure, sans inventer les scores qui exigent une vérité terrain absente.

**Livré.**

- `src/shopsight/perception/` remplace `perception.py` : `detector.py` (wrapper YOLO11 + ByteTrack, contrat public inchangé), `tracker.py` (parseur YAML plat, validation des sept clés ByteTrack, SHA-256, conversion du buffer en secondes) et `__init__.py` (ré-export). Le chemin `perception/tracker.py` demandé par la feuille de route est donc respecté ; `from shopsight.perception import Detection, PersonDetector` continue de fonctionner.
- `config/bytetrack.yaml` reste la configuration épinglée : `track_high_thresh 0,35`, `track_low_thresh 0,10`, `new_track_thresh 0,45`, `track_buffer 26`, `match_thresh 0,80`, `fuse_score true`. SHA-256 : `f1b0c21c98e9f6071859111671d2f4792ebf351eb075e36049e831de7e857197`. À 13,09 fps, `track_buffer` vaut **1,986 s** (et non les 6,9 s du legacy, §1.5).
- Le manifeste contient désormais un bloc `tracking` : chemin, SHA-256, type, paramètres résolus, `track_buffer_frames`, `track_buffer_s` calculé avec le FPS **effectif** (après `sample_stride`), point de pied (`bottom_center`), portée `same_clip`, et `metrics_status = "PENDING"` avec sa raison. Le détecteur résout le tracker sur la racine du dépôt, donc le fichier hashé est exactement celui chargé.
- `src/shopsight/tracking_metrics.py` implémente CLEAR-MOT et IDF1 **purs** : appariement hongrois par IoU, MOTA, MOTP (IoU moyen), IDSW, IDSW %, IDF1/IDP/IDR, fragmentation et compteurs. Les entrées vides ou non annotées donnent `None`, jamais zéro. **HOTA est explicitement `PENDING` dans le moteur interne** (non implémenté, hors porte MS3) plutôt que approximé ; D-41 l'a rendu mesurable via TrackEval sur MOT17 public (§1.33), sans modifier ce moteur.
- `scripts/evaluate_tracking.py` mesure un run contre un `gt.txt` MOTChallenge, ou écrit un rapport `PENDING` sans aucun chiffre si la GT manque (code de sortie 2). Le mode `--repro A B` compare les compteurs de deux runs à ±1 %. 38 tests ajoutés (144 au total), Ruff propre.
- **D-41 (2026-11-29) :** `src/shopsight/mot_eval.py` convertit `tracks.parquet` en MOTChallenge 1-based (`class = 1`, `visibility = -1`) et appelle TrackEval 1.3.0 (`CLEAR`, `Identity`, `HOTA`) via `--backend trackeval`, sans remplacer le moteur interne ni son défaut `internal`. Le rapport porte `evaluation_scope = "mot17_public_benchmark"` (§1.33).

**Reproductibilité (porte ±1 %) — atteinte.** Deux paires indépendantes, rapport généré par l'outil :

| Paire | Frames | `n_tracks` | `n_observations` | Segments F/C | Engagés / décidés | Écart max |
|---|---:|---:|---:|---:|---:|---:|
| `runs/ms3_repro/…82f260` / `…b2d7d0` (préfixe V01) | 120 | 19 / 19 | 1 497 / 1 497 | 23 / 23 | 2 / 32 | **0,0 %** |
| E3 `…171ff1` / `…974a7f` (clip complet) | 1 283 | 97 / 97 | 14 586 / 14 586 | 254 / 254 | 68 / 196 | **0,0 %** |

Les deux comparaisons retournent `PASS` ; le taux d'engagement est identique (0,0625 sur le préfixe, 0,3469 sur le clip complet). Ceci vérifie la porte « mêmes compteurs à ±1 % », pas la justesse du tracking.

**Porte métrique — `PENDING`, pas inventée.** Aucune vérité terrain MOT n'existe : les annotations disponibles sont des boîtes de détection à environ 1 image/s, **sans identités**. IDF1, MOTA et IDSW ne peuvent donc pas être calculés. Le manifeste et l'outil le déclarent explicitement : `runs/tracking_eval/tracking_metrics.json` (hors dépôt) porte `status = "PENDING"`, `metrics = null`, `gate_reached = false` et le code de sortie 2. Aucun chiffre de performance n'est publié.

Spécification d'annotation nécessaire pour clore la porte :

- format **MOTChallenge** `gt.txt`, colonnes `frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility`, séparateur virgule ou espace ;
- frame **1-based** (l'outil applique `--gt-frame-offset 1` vers l'index 0 de `tracks.parquet`) ;
- une identité **stable et unique** par personne, une ligne par personne et par frame, sans saut ;
- régions à ignorer : `id = -1` ou `conf = 0` ; `class = 0` uniquement ;
- durée minimale **5 minutes continues** (environ 3 000 frames à 13,09 fps), au moins **2 personnes simultanées** ;
- chemin attendu `annotations/gt.txt` ou `<dossier>/gt/gt.txt`.

Une fois la GT fournie, la même commande calcule IDF1/MOTA/IDSW/Frag et applique les seuils **IDF1 ≥ 0,65**, **MOTA ≥ 0,60**, **IDSW ≤ 15 %** des identités GT. Tant que la GT manque, MS3 reste livré côté outillage et **PENDING** côté métrique.

**Décision (D-20) :** le tracking est évalué uniquement contre une GT MOT explicite ; sans elle, aucun score n'est produit. La reproductibilité ±1 % est vérifiée sur les compteurs, les paramètres du tracker sont hashés dans chaque manifeste, et HOTA reste `PENDING` dans le moteur interne (non requis par la porte) ; D-41 ajoute la mesure HOTA via TrackEval sur MOT17 public (§1.33), sans changement de portée.

### 1.14 MS4 — indicateurs spatiaux vérifiés (2026-11-13)

**Objet.** MS3 est livré. MS4 demande dwell, revisites, flux, footfall et heatmap avec une **sémantique vérifiée**. Les calculs existaient déjà ; cette étape les rend auditables, ajoute les deux artefacts manquants (`events.parquet`, `flow_matrix.parquet`) et outille le contrôle manuel.

**Livré.**

- `src/shopsight/spatial/` remplace `spatial.py`, comme `perception/` en MS3 : `zones.py` (`Observation`, `assign_zones`, hystérésis par couche) et `indicators.py` (`Segment`, `build_segments`, `zone_metrics`, `zone_transitions`, `flow_matrix`, `zone_events`, `segment_evidence`, `total_tracks`). `from shopsight.spatial import …` reste inchangé.
- **`events.parquet`** : une ligne par événement de zone, colonnes `layer, track_id, zone_id, zone_name, event, frame_idx, ts`. Quatre types seulement : `enter`, `exit`, `gap`, `end_of_clip`.
  - `enter` = première frame d'un segment ; **un seul `enter` par visite**, donc `Σ enter = n_visits`.
  - `exit` = dernière frame du segment **si** le track est encore observé ensuite et a changé d'état pour cette couche.
  - `gap` = le track réapparaît dans la **même** zone après une interruption : ce n'est pas une sortie observée.
  - `end_of_clip` = plus aucune observation du track après le segment : la visite reste ouverte, **aucune sortie n'est affirmée**.
  - La frame d'`exit` est la dernière frame observée dans la zone : `dwell = (exit_frame − enter_frame + 1) / fps_effectif`.
- **`flow_matrix.parquet`** : matrice de flux en **format long** (`layer, from_zone, from_zone_name, to_zone, to_zone_name, count, share_from_origin`). `from_zone = None` devient `OUTSIDE` ; `share_from_origin` est la part de l'arête dans les sorties de l'origine. Une arête `0 → 0` est une **revisite** après interruption, pas un déplacement. Le format long est préféré à une matrice large parce qu'il reste lisible et testable quand une zone n'a aucun flux. `transitions.csv` reste écrit pour le dashboard.
- `scripts/audit_spatial.py` recalcule les invariants **depuis les artefacts**, puis compare éventuellement un CSV de comptage manuel (`layer,zone_id,entries`) avec une tolérance de **5 %** et une durée minimale de **300 s**. Sans CSV : rapport `PENDING`, `manual_control = null` côté écart, code de sortie 2. Clip trop court, CSV incomplet ou zone inconnue : `ERROR` explicite, jamais un `PASS` de complaisance.
- 15 tests ajoutés (159 au total), Ruff propre.

**Invariants vérifiés sur un run réel** (V01, 120 frames, `runs/ms4_audit/20261113T082452Z_7c7c61`, hors dépôt) :

| Invariant | Valeur mesurée |
|---|---|
| `Σ enter` = `Σ n_visits` par couche | **23 = 23** (fonctionnelle et commerciale) |
| Flux total par couche = nombre de segments | **23 = 23** |
| Dwell d'un track ≤ durée du track + 1 frame | **0 violation** |
| Somme brute de la heatmap = `n_points` = `n_observations` | **1 497 = 1 497 = 1 497** |
| `Σ share_from_origin` = 1 par origine | **0 violation** |

Le run reproduit exactement les compteurs MS3 (19 tracks, 1 497 observations, 23 + 23 segments, 2 engagés / 32 décidés) : la refactorisation ne change pas les résultats.

**Contrôle manuel 5 min — `PENDING`, pas inventé.** Aucun comptage humain n'existe. Le protocole pour clore la porte est publié dans le rapport et dans `scripts/audit_spatial.py` :

- clip **continu d'au moins 5 minutes** (300 s) ;
- compter à la main les entrées de **chaque zone**, par couche indépendante ;
- une entrée = passage observé de l'extérieur vers la zone ; une revisite après sortie observable compte comme une nouvelle entrée ;
- une ligne par `(layer, zone_id)`, zones à zéro incluses ;
- **ne jamais déduire le comptage du tracking** : le comptage manuel est la référence ;
- commande : `python scripts/audit_spatial.py --run runs/<id> --manual annotations/entries.csv` ; `PASS` seulement si **tous** les écarts sont ≤ 5 %.

Tant que ce CSV manque, MS4 est livré côté artefacts et invariants, et **`PENDING`** côté contrôle manuel. Aucune distance n'est exprimée en mètres : le produit n'a pas de calibration métrique.

**Décision (D-21) :** les artefacts spatiaux ont une sémantique explicite et testée ; un `enter` par visite, une sortie seulement si elle est observée, une fin de clip jamais transformée en sortie. Les invariants dwell/flux/heatmap sont recalculés par `scripts/audit_spatial.py`. Le contrôle manuel de 5 min reste `PENDING` jusqu'à fourniture d'un comptage humain indépendant ; aucune métrique métrique n'est produite.

---

### 1.15 MS5 — Re-ID same-camera et linkage post-hoc (2026-11-14)

**Objet.** MS4 est livré. MS5 demande de reconstruire des visites à partir de tracklets fragmentés, avec preuve et limites. Le choix retenu est un **descripteur d'apparence déterministe**, sans poids téléchargé, et un **linkage post-hoc** dont chaque arête est auditable. Aucune identité de personne n'est revendiquée : le produit chaîne des tracklets, il ne reconnaît pas des individus.

**Livré.**

- `src/shopsight/perception/reid.py` : descripteur **histogramme HSV** sur 3 bandes horizontales (tête, torse, jambes), 12 × 8 × 4 bins par bande, soit **1 152 dimensions**, L2-normalisé. `describe_crop` rejette les crops de largeur < 32 px ou de confiance < 0,5 ; aucun crop n'est persisté, seule la moyenne par track est écrite. Aucun visage, aucune biométrie, aucun téléchargement.
- `src/shopsight/perception/linkage.py` : `build_tracklets` (résumé temporel/spatial par track brut), `candidate_links` (portes), `select_links` (matching glouton), `build_visits` (chaînage en visites). Une arête `a → b` exige `a.end_frame < b.start_frame`, un gap dans **[0,5 s ; 600 s]**, une distance de réapparition normalisée ≤ 0,5 et une similarité cosinus ≥ 0,75. Score : `0,7 × similarité + 0,2 × exp(−gap/60) + 0,1 × (1 − distance_norm)`.
- Invariants par construction et vérifiés à l'exécution : **une arête va toujours du passé vers le futur** (donc aucun cycle), **un successeur et un prédécesseur au plus** par tracklet, **aucun chevauchement temporel** dans une visite, et **toutes les tracklets couvertes par exactement une visite**.
- `src/shopsight/reid_metrics.py` + `scripts/evaluate_reid.py` : Rank-1, mAP, précision/rappel sur paires annotées. Sans paires, `metrics = null`, statut `PENDING`, code de sortie 2 ; jeu < 100 paires ou mono-classe : `PENDING` ; porte `précision ≥ 0,90` **et** `rappel ≥ 0,60` ; erreur d'entrée : code 4. Rapport par défaut dans `<run>/evaluation/reid_metrics.json`.
- Le pipeline écrit **`reid.parquet`** (un descripteur par track), **`links.parquet`** (une arête acceptée par ligne) et **`visits.parquet`** (une visite par chaîne), et le manifeste porte un bloc `reid` : backend, dimensions, seuils, poids, `n_tracklets`, `n_tracks_with_descriptor`, `n_links`, `n_visits`, `link_rate`, `cross_camera_status = PENDING`, `metrics_status = PENDING` et le motif. Nouveau chrono `stage_seconds.reid_linkage` ; limites mises à jour.

**Résultats sur runs réels** (hors dépôt) :

| Run | Tracklets | Descripteurs | Liens | Visites | `link_rate` |
|---|---:|---:|---:|---:|---:|
| V01, 120 frames (`20261114T052824Z_631e42`) | 19 | 17 | **0** | 19 | 0,0 |
| V01, clip complet (`20261114T052921Z_73527d`) | 97 | 77 | **15** | **82** | **0,154639** |

Sur le clip complet, les 15 liens vont de similarité **0,767** à **0,970**, de gap **0,99 s** à **60,80 s**, de distance normalisée **0,001** à **0,414**, pour un score de **0,686** à **0,976** ; chaque ligne porte `from_track`, `to_track`, zones de départ/arrivée, similarité, gap, distance et score. Les invariants de visite passent : couverture complète, aucun chevauchement, un successeur/prédécesseur au plus, aucun cycle, et `Σ n_observations = 14 586`. Les compteurs M3 sont **identiques à MS3/MS4** (68 engagés / 196 décidés, taux 0,3469) : le linkage ne modifie pas les indicateurs existants.

**Ce que MS5 ne prouve pas.** Aucune paire same-camera n'est annotée : le rapport réel écrit par `scripts/evaluate_reid.py` est **`PENDING`** avec `metrics = null` (code 2). Le `link_rate` de 15,5 % est un **taux de fragmentation reconstituée**, pas une précision d'identité. La porte de liaison (précision ≥ 0,90 @ rappel ≥ 0,60) reste **`PENDING`** jusqu'à un jeu ≥ 100 paires, positives et négatives, annotées visuellement. Le cross-camera reste **hors périmètre v1** et `PENDING`.

**Décision (D-22) :** le linkage same-camera est livré comme **extension documentée** avec descripteurs HSV, portes temporelles/spatiales/apparence et visites auditables ; il ne devient pas une revendication d'identité v1. L'évaluation par paires et le cross-camera restent `PENDING`, sans score inventé.

### 1.16 MS6 — M3 : score pondéré vs Dempster-Shafer (2026-11-14)

**Objet.** MS5 est livré. MS6 demande d'implémenter et de comparer deux lectures construites sur les **mêmes** évidences, avec gestion explicite de l'incertitude : score pondéré de référence et fusion Dempster-Shafer. Le livrable central est `observations.parquet`, secondé par un rapport d'accord et une calibration conditionnelle.

**Livré.**

- `src/shopsight/fusion/` : l'ancien module plat devient un paquet. `fusion/m3.py` porte les masses, la combinaison de Dempster, les décisions tri-état, `weighted_decision` (référence additive) et `agreement` ; `fusion/__init__.py` conserve le contrat public `from shopsight.fusion import ...`.
- Garde d'indétermination **`u_max = 0,50`** (`FusionConfig.u_max`, validé dans `[0,1]`) : aucune décision ferme (`E` **ou** `not_E`) n'est produite quand `U > u_max`. Le seuil est symétrique et l'incertitude reste exposée.
- `observations.parquet` : une ligne par couple `(couche, zone, track)` avec **24 colonnes** — identifiant stable `layer:zone_id:track_uid`, visite rattachée (`visit_id`), indices `T/D/V`, score pondéré et sa décision, masses `m_e/m_n/m_u`, `Bel/Pl/U/K` DST, décision compacte `E/not_E/undecided`, accord `agree/partial/disagree`. `engagement.parquet` reste écrit pour la compatibilité du dashboard et de l'ablation E5.
- `src/shopsight/m3_metrics.py` + `scripts/evaluate_m3.py` : 17 invariants (masses normalisées, `Bel = m(E)`, `U = m(Θ)`, `Pl = Bel + U`, `K` et score dans `[0,1]`, domaines de décision, aucune décision `E` au-delà de `u_max`, identifiants uniques, visite rattachée), compteurs d'accord et taux d'indétermination. Avec un CSV `observation_id,label` (≥ 50 étiquettes, deux classes), le rapport ajoute AUC et Brier pour le score pondéré et `Bel(E)` ; sans labels, `metrics = null` et calibration `PENDING`, code de sortie 0 tant que les invariants passent.
- Le manifeste porte un bloc `m3` : seuils, poids normalisés, fiabilités, compteurs d'accord, `n_high_uncertainty`, `indeterminacy_rate`, `calibration_status = PENDING` et son motif.

**Résultats sur runs réels** (hors dépôt, `u_max = 0,50`) :

| Run | Observations | DST `E / not_E / indécises` | Score pondéré `E / not_E / indécises` | Accord | `U` max | Décisions changées par `u_max` |
|---|---:|---|---|---:|---:|---:|
| V01, 120 frames (`20261114T054801Z_c2584c`) | 38 | 2 / 30 / 6 | 0 / 34 / 4 | 32 `agree`, 6 `partial`, 0 `disagree` (0,8421) | 0,0557 | **0** |
| V01, clip complet (`20261114T054847Z_5e2d12`) | 220 | 68 / 128 / 24 | 50 / 136 / 34 | 196 `agree`, 22 `partial`, 2 `disagree` (0,8909) | 0,0689 | **0** |

Sur le clip complet, l'ignorance moyenne est **0,0376** (max 0,0689) et le conflit moyen **0,4209** (max 0,6579). Les 22 accords partiels sont mécaniques : 16 observations où le score pondéré est indécis alors que DST décide `E`, et 6 où le score dit `not_E` alors que DST reste indécis. Les 2 désaccords francs sont des cas où le score pondéré dit `not_E` alors que DST décide `E`. `u_max = 0,50` ne modifie **aucune** décision : l'ignorance observée reste très inférieure au seuil. Les invariants passent **17/17** et l'ablation E5 reste identique (accord pondéré/DST 0,891 ; accord consensus/DST 0,918 ; indécis 15,5 % / 19,1 %). Les compteurs MS3/MS4/MS5 sont inchangés (68 engagés / 196 décidés, taux 0,3469 ; 15 liens / 82 visites).

**Ce que MS6 ne prouve pas.** Aucune étiquette d'engagement n'existe : le rapport réel écrit par `scripts/evaluate_m3.py` laisse `metrics = null` et la calibration **`PENDING`**. L'accord score/DST mesure la **cohérence interne** de deux heuristiques, pas leur justesse. Un AUC ou un Brier ne pourra être revendiqué qu'après annotation d'observations des deux classes, avec le protocole `observation_id,label` ; MS6 ne définit d'ailleurs aucune porte de qualité sur ces mesures.

**Décision (D-23) :** la fusion M3 est livrée comme **paquet `fusion/`** avec `observations.parquet` canonique, garde `u_max`, rapport d'accord et calibration conditionnelle. Le score pondéré reste la référence additive ; DST expose l'incertitude. La calibration et les métriques de justesse restent `PENDING` sans labels, sans score inventé.

### 1.17 MS7 — Dashboard analytique (2026-11-14)

**Objet.** MS6 est livré. MS7 demande une GUI locale stable pour restituer les artefacts, avec cinq vues analytiques (une sixième vue Démonstration est ajoutée en D-49), des états vides explicites et des messages de qualité. L'avertissement « engagement observé ≠ intention d'achat » faisait partie de la demande initiale mais a été retiré de l'en-tête à la demande de l'auteur (D-33).

**Livré.**

- `src/shopsight/dashboard/data.py` : couche de données pure, sans Streamlit — chargement tolérant aux artefacts absents ou corrompus, filtres `video_id`/couche/catégorie/zone/décision/accord, normalisation M3 (`observations.parquet` prioritaire, repli `engagement.parquet` avec les **mêmes** fonctions que le pipeline), compteurs d'accord, lecture de la heatmap brute et détection de colonnes PII.
- `src/shopsight/dashboard/app.py` : rendu Streamlit seul, cinq vues analytiques **Synthèse, Zones, Heatmap, Trajectoires, Preuves M3**, complétées par la vue **Démonstration** (D-49) qui affiche l'`overlay.mp4` du run courant. La barre latérale filtre d'abord par `video_id` (regroupement des runs partageant la même vidéo et le même SHA-256), puis par run. Depuis D-34, l'option « Parcourir une vidéo… » permet de saisir le chemin d'une vidéo locale et de retrouver le run correspondant par SHA-256, sans relancer le pipeline.
- États vides et messages explicites : manifeste absent, artefact absent ou illisible, run vide, filtres sans résultat. Aucun chiffre n'est fabriqué pour combler une absence.
- Transparence (après D-33) : alerte sur les artefacts absents conservée, bloc de qualité (statuts tracking/Re-ID/calibration, `evaluation_scope`), limites et traçabilité (hashes, configuration, versions). Les deux bandeaux conceptuels de l'en-tête ont été retirés ; les garde-fous restent dans la documentation (§1.21).
- Confidentialité : seules des tables agrégées et la matrice de densité `heatmap.npz` sont lues par les vues analytiques. La vue Démonstration (D-49) affiche explicitement l'`overlay.mp4` du run courant, sans crop ni descripteur biométrique, avec un avertissement `same_clip` ; hors cette vue, aucune frame vidéo, aucun visage et aucun descripteur biométrique ne sont affichés. Une colonne interdite (`face`, `crop`, `image`, `embedding`, etc.) interrompt l'affichage et est signalée.
- `scripts/bench_dashboard.py` : tuilage d'un run réel court jusqu'à une échelle 1 h, puis exécution du script complet via `streamlit.testing.v1.AppTest` (six onglets, données et figures Plotly), à froid puis à chaud.
- `docs/MS7_ACCEPTANCE.md` : checklist d'acceptation manuelle, volontairement **non signée**.

**Performance mesurée.** Run source V01 complet (`20261114T054847Z_5e2d12`, 97,991 s), tuilé **×37** pour obtenir **3 625,678 s** (1 h 00 min 25 s) : 539 682 lignes de tracks, 18 796 segments, 37 592 événements, 3 034 visites, 8 140 observations M3. Sur cette base, `AppTest` exécute les six onglets sans exception : premier passage à froid **2,4346 s**, puis médiane à chaud **0,4427 s** et maximum **0,4566 s** — sous la porte de **2 s**. Le temps total des six onglets majore le temps de chaque vue. Détail : `runs/dashboard_bench/ms7_20261114/benchmark.json` (hors dépôt).

**Ce que MS7 ne prouve pas.** Le benchmark porte sur des artefacts **synthétiques d'échelle 1 h**, pas sur une vraie vidéo de 1 h ; il mesure l'exécution headless, pas la peinture du navigateur. Ces deux points restent **`PENDING`** (§5). La checklist d'acceptation manuelle n'est pas signée : l'assistant ne peut pas attester à la place de l'auteur. Aucune de ces limites n'autorise à déclarer la porte MS7 entièrement franchie.

**Décision (D-24) :** le dashboard est livré comme **couche de données testable + rendu Streamlit**, avec cinq vues analytiques (une sixième vue Démonstration ajoutée en D-49), filtres `video_id`/couche/catégorie/zone, états vides explicites, garde PII et, à l'origine, un avertissement sémantique (retiré de l'en-tête par D-33). La performance est vérifiée sur des artefacts tuilés à l'échelle 1 h ; la validation sur une vraie vidéo de 1 h, le rendu navigateur et la signature manuelle restent `PENDING`.

### 1.18 Correction ciblée des métriques legacy (2026-11-15)

**Objet.** La baseline legacy produisait des métriques **arithmétiquement impossibles** : temps de séjour de 244,56 s et 251,66 s pour un clip de 97,99 s, distances de 3 827 m et 6 105 m, 872 revisites pour une seule piste. Ces valeurs interdisaient toute comparaison défendable avec le produit. L'auteur a explicitement autorisé une correction **ciblée du legacy** (D-25), sans en faire le produit livré.

**Causes identifiées.**

1. Le Re-ID et le linker pouvaient attribuer le **même ID résolu à plusieurs boîtes de la même frame**. Chaque boîte incrémentait `frame_count`, la distance et les revisites : un ID pouvait donc « vivre » plus longtemps que le clip.
2. `dwell_time_seconds = frame_count / fps` comptait des **mises à jour**, pas des frames distinctes.
3. La distance cumulait **tous** les sauts de centroïde, y compris les réapparitions après occlusion et les collisions d'ID.
4. Une « revisite » était comptée à **chaque oscillation** du point de pied sur une frontière de zone.
5. `zone_counts()` comptait des pistes **disparues** de la frame courante.
6. `t.bboxes.append(t.bboxes)` et `t.appearances.append(t.appearances)` créaient des listes **auto-référentes**.
7. `core/tracker_config.yaml` ignorait `fuse_score` (défaut #11) et la console Windows cp1252 provoquait un `UnicodeEncodeError`.

**Correction appliquée (métriques seulement).**

- `dedupe_detections()` : une seule détection par `track_id` et par frame, celle de plus haute confiance. Appelée dans `main.py` après Re-ID/linkage et avant le moteur de métriques, donc aussi avant la heatmap.
- Présence comptée **une fois par frame et par ID** ; `dwell = frame_count / fps` ne peut plus dépasser la durée observée.
- Distance accumulée **uniquement entre deux frames consécutives** et sous le garde-fou `MAX_STEP_BBOX_HEIGHTS = 2,0 × hauteur de boîte` ; un saut au-delà est traité comme une collision d'ID, pas comme une marche.
- Revisite comptée seulement après une **absence réelle de 0,5 s** (`MIN_REVISIT_GAP_SECONDS`) hors de la zone ; la première entrée n'est jamais une revisite.
- `zone_counts()` ne retourne que les pistes **vues dans la frame courante**.
- `t.bboxes` reçoit désormais la boîte de la détection, sans auto-référence ; `appearances` n'est plus alimenté par une référence circulaire.
- `fuse_score: True` ajouté au YAML ; `main.py` force UTF-8 sur `stdout`/`stderr`.
- `tests/test_legacy_metrics.py` : 15 tests de non-régression (déduplication, dwell, distance, occlusion, saut impossible, revisites, anti-rebond, zones visibles).

**Preuve avant / après (clip complet, 1 283 frames, 97,99 s).**

| Indicateur | Avant (06:47:23) | Après #1, sans anti-rebond (07:43:35) | Après #2, anti-rebond et chemin direct (07:52:24) |
|---|---:|---:|---:|
| Pistes | 17 | 18 | 18 |
| Dwell max | 251,66 s | 96,77 s | **93,56 s** |
| Pistes au-delà de 97,99 s | 2 | **0** | **0** |
| Distance max | 6 104,74 m | 153,46 m | **199,29 m** |
| Distance moyenne | 628,81 m | 20,28 m | 19,67 m |
| Revisites max | 872 | 80 | **45** |
| Revisites totales | 1 007 | 155 | 105 |
| Niveaux `high`/`medium`/`low` | 0 / 6 / 11 | 3 / 6 / 9 | 3 / 5 / 10 |
| Score moyen | 0,2083 | 0,3171 | 0,3656 |

Les deux runs d'après diffèrent : l'anti-rebond de 0,5 s a été ajouté entre les deux (d'où la baisse des revisites), et ils **précèdent** la correction D-26, donc le Re-ID/le linker dépendaient encore de `time.time()` et les identités variaient d'un run à l'autre. Ces deux runs ne constituent donc pas une preuve de reproductibilité ; la preuve post-D-26 est fournie en §1.19 (deux runs, trois artefacts byte-identiques).

**Ce que la correction ne prouve pas.** Les valeurs corrigées sont **cohérentes avec la durée du clip**, pas **exactes** : aucune vérité terrain MOT n'existe, donc aucune accuracy, aucun MOTA/IDF1 n'est revendiqué. Une piste peut encore fusionner plusieurs personnes (`tracklet_linking.py`). Le legacy reste une baseline de comparaison, pas le produit. La non-reproductibilité liée à l'horloge est en revanche levée depuis D-26 (§1.19) : deux runs identiques donnent des artefacts byte-identiques, mais la **déterminisme n'est pas la justesse**.

**Décision (D-25) :** correction **ciblée et documentée** des métriques legacy, autorisée par l'auteur le 2026-11-15. La baseline pré-correction reste archivée dans `runs/legacy_baseline/` ; le code corrigé est couvert par des tests ; aucune autre correction du legacy n'est engagée sans nouvel accord explicite.

### 1.19 Re-ID legacy déterministe (2026-11-15)

**Objet.** Après D-25, les métriques étaient arithmétiquement cohérentes mais deux runs identiques donnaient encore des identités différentes : le Re-ID et le linker legacy consultaient `time.time()`. La Re-ID n'était donc pas reproductible en traitement offline. L'auteur a explicitement autorisé ce correctif d'exécution (D-26), distinct de la correction de métriques.

**Cause.** `core/reid.py` mémorisait `lost_time = time.time()` et expirait une piste perdue quand `now - lost_time > max_age` (3,0 s d'horloge murale). Sur un run CPU à débit variable, la fenêtre de récupération couvrait un nombre de frames différent d'un run à l'autre : une piste pouvait être retrouvée dans un run et pas dans l'autre. `core/tracklet_linking.py` importait `time` sans l'utiliser ; ce seul import a été retiré.

**Correction appliquée (horloge seulement, aucune métrique retouchée).**

- `LostTrack.lost_time` devient `lost_frame: int` ; `ReIDManager` calcule `max_age_frames = max(1, round(max_lost_age_seconds × fps))` (39 frames à 13,093 fps pour 3,0 s).
- `update_active(active_raw_ids, frame_idx=None)` accepte l'index de frame ; s'il est omis, un compteur interne est incrémenté à chaque appel. Aucune horloge murale ne subsiste.
- `main.py` transmet `frame_idx` (déjà incrémenté dans la boucle) à `reid.update_active(...)`, donc la décision dépend uniquement de la séquence de frames.
- `tests/test_legacy_reid.py` : 5 tests (absence d'import d'horloge, scénarios identiques → mappings identiques, expiration à `max_age_frames`, mise à l'échelle par fps, équivalence explicite/implicite de l'index).

**Preuve de reproductibilité (deux runs complets, clip entier).**

Deux exécutions consignes de `main.py` sur `HD_CCTV.mp4` (`20261115_repro_a`, `20261115_repro_b`), code identique, machine identique. Les trois artefacts sont **byte-identiques** :

| Artefact | SHA-256 | Égalité |
|---|---|---|
| `metrics_summary.csv` | `3563ca1524a8346f307dd0b42b3fe830d609914dd3b23b138bca64be106759a0` | identique |
| `heatmap_final.png` | `0ce4d5003f8562699aa5f64b63b4efc603caff9b88832c91fc208923bed5b8b5` | identique |
| `output_tracked.mp4` | `8a51997e8150054cc361d3a4a3e849b0518277b5db8b0e67ccf09d22ac304d4e` | identique |

Métriques du run reproductible : **15** pistes, dwell max **93,41 s** (≤ 97,99 s), distance max **139,33 m** (moyenne 25,04 m), revisites 41 max / 92 au total, niveaux 3 `high` / 3 `medium` / 9 `low`, score moyen **0,394**. Le nombre de pistes passe de 18 à 15 parce que la fenêtre de récupération vaut désormais exactement 39 frames au lieu d'une durée d'horloge dépendante de la charge.

**Ce que cette preuve ne dit pas.** Elle prouve que le legacy est **déterministe**, pas que ses identités sont **correctes** : sans vérité terrain MOT, `tracklet_linking.py` peut encore fusionner deux personnes et aucun MOTA/IDF1 n'est calculé. Les bornes arithmétiques sont garanties par D-25 ; la justesse d'identité reste `PENDING`. Le legacy reste une baseline de comparaison, pas le produit livré.

**Décision (D-26) :** suppression de l'horloge murale du Re-ID legacy par un temps exprimé en frames, autorisée par l'auteur le 2026-11-15. Aucun autre comportement legacy n'est modifié ; le correctif est couvert par `tests/test_legacy_reid.py`.

### 1.20 Diagnostic `best.pt` sur le clip V01 (2026-11-15) — contaminé, non référence

**Objet.** Vérifier ce que donne le modèle produit `models/best.pt` dans le pipeline legacy, et si le déterminisme D-26 tient avec d'autres poids. Ce run est un **diagnostic**, pas une mesure de généralisation.

**Pourquoi il est contaminé.** `HD_CCTV.mp4` **est V01** (§1.7, §1.8). Or `models/best.pt` a été entraîné sur le **début de V01 + V02** (split de référence, D-16/D-18). Les frames d'entraînement recouvrent donc le clip évalué : les détections sont **en distribution** et les compteurs qui en dérivent sont optimistes. La baseline de référence reste `yolo11n.pt` (COCO), non contaminée, et les chiffres ci-dessous ne la remplacent pas.

**Protocole.** Deux exécutions identiques de `main.py` sur le clip entier, `--model models/best.pt`, `--no-display --device cpu`, sorties dans `20261115_bestpt_a` et `20261115_bestpt_b`. Les deux runs sortent en code 0 (275,5 s et 277,3 s).

| Artefact | SHA-256 | Égalité A/B |
|---|---|---|
| `metrics_summary.csv` | `51ce9cf7af2f4ca27e7f502ec8a7ddaa97ca401f559fb043c070b305f9fdb5ba` | identique |
| `heatmap_final.png` | `126ac0fd7d4f05f1338fbefb66d9530b0b53e12faa8a53881861b41c010dae79` | identique |
| `output_tracked.mp4` | `d5a2374f5e96b28762f2d9d9c324f99b84e6afe907e1efd46ce68af1f593db23` | identique |

Le déterminisme est donc **indépendant des poids** : la Re-ID n'utilise plus d'horloge et l'inférence CPU est stable.

**Comparaison avec la baseline COCO (même code, même clip).**

| Indicateur | `yolo11n.pt` COCO (référence, §1.19) | `best.pt` (diagnostic, contaminé) |
|---|---:|---:|
| Pistes | 15 | **22** |
| Dwell max | 93,41 s | 93,10 s |
| Pistes au-delà de 97,99 s | 0 | 0 |
| Distance max | 139,33 m | 133,08 m |
| Distance moyenne | 25,04 m | 14,85 m |
| Revisites max / totales | 41 / 92 | 37 / 104 |
| Niveaux `high`/`medium`/`low` | 3 / 3 / 9 | 7 / 7 / 8 |
| Score moyen | 0,394 | 0,4336 |

**Lecture.** Le modèle fine-tuné produit **plus de pistes** (22 contre 15) et déplace la distribution vers `high` (7 contre 3). Ce n'est pas une amélioration démontrée : le clip est en distribution d'entraînement, donc le modèle y détecte plus facilement, et aucune vérité terrain ne permet de dire quelles pistes sont correctes. Les bornes arithmétiques de D-25 tiennent (aucun dwell ne dépasse le clip). Les identités restent non évaluées (pas de GT MOT).

**Décision (D-27) :** le run `best.pt` sur V01 reste un **diagnostic étiqueté contaminé**, non versionné (`runs/` ignoré) et non utilisé comme référence. La référence legacy demeure `yolo11n.pt` (§1.19). La qualité de `best.pt` est évaluée sur V03 (split par vidéo, D-18/D-19), pas sur ce clip.

### 1.21 Registre des revendications (2026-11-15)

**Objet.** Fixer, sans ambiguïté, ce que le projet **revendique**, ce qu'il **mesure sans le revendiquer**, et ce qu'il **ne peut pas revendiquer**. Toute documentation publique doit se conformer à ce registre. Une revendication n'entre dans la colonne « revendiquée » qu'avec une mesure sur un protocole défendable.

| Revendication | Statut | Preuve / mesure | Condition pour la revendiquer |
|---|---|---|---|
| Détection **cross-vidéo** (V03) | **Revendiquée, portée limitée** | `best.pt` sur 139 images / 172 boîtes V03, split disjoint : P 0,946, R 0,855, mAP50 **0,911**, mAP50-95 **0,594** (§1.12) | Déjà mesurée ; limite explicite : une seule vidéo de test, une classe `Person`. |
| Généralisation du **pipeline complet** | **Non revendiquée** | Le pipeline n'a été exécuté que sur V01 (`HD_CCTV.mp4`) ; toutes les métriques d'engagement sont `evaluation_scope = "same_clip"` (D-11) | Exécuter le pipeline complet sur une vidéo **non vue**, avec annotations de zones et de visites, puis publier les métriques correspondantes. |
| Généralisation du modèle externe `yolo11n_person_conf050.pt` | **Non revendiquée — contaminée** | 96 % des boîtes V03 vues à l'entraînement ; 0,994 / 0,758 non valides ; même export sans recouvrement : **0,852 / 0,372** (D-17, D-19) ; byte-identique à `T44` | Le modèle devrait battre `best.pt` sur V03 sans recouvrement. Il ne le fait pas. |
| **Justesse d'identité** (tracking MOT) | **Non mesurée — `PENDING`** | Aucune GT MOT : `metrics = null`, sortie 2 (D-20). Aucun MOTA / IDF1 / IDSW. Le déterminisme D-26 prouve la reproductibilité, **pas** la justesse ; `tracklet_linking.py` peut fusionner deux personnes | Fournir une GT MOT (identités stables) sur au moins un clip, puis atteindre IDF1 ≥ 0,65, MOTA ≥ 0,60, IDSW ≤ 15 %. |
| Identité **Re-ID same-camera** | **Non mesurée — `PENDING`** | Aucune paire annotée (≥ 100, deux classes) : gates précision ≥ 0,90 @ rappel ≥ 0,60 non évaluées ; `link_rate` mesure le chaînage, pas l'exactitude (D-22) | Fournir les paires annotées et exécuter `scripts/evaluate_reid.py` ; cross-camera reste hors périmètre et `PENDING`. |
| Identité de **personne** / biométrie | **Non revendiquée et hors périmètre** | Aucun visage, aucun crop brut, aucun descripteur biométrique ; le compteur est `n_tracks`, jamais « visiteurs uniques » (D-11, §1.17) | Ne peut pas être revendiquée dans ce périmètre produit. |
| Calibration **M3** (AUC, Brier) | **Non revendiquée — `PENDING`** | Sans `observation_id,label` (≥ 50, deux classes), `metrics = null` ; l'accord score/DST mesure la cohérence interne, pas la justesse (D-23) | Fournir les labels d'engagement, puis publier AUC/Brier avec le protocole §1.16. |
| Performance **dashboard 1 h** | **Revendiquée sur artefacts synthétiques uniquement** | Médiane à chaud 0,4427 s, max **0,4566 s** < 2 s sur `synthetic_1h_scale` (D-24) | Vraie vidéo de 1 h, rendu navigateur et checklist `docs/MS7_ACCEPTANCE.md` signée restent `PENDING`. |
| **Démonstration live** (`scripts/live_preview.py`) | **Hors produit, non évaluée** | Aucun artefact, watermark `DEMO LIVE - NON EVALUEE`, zones instantanées, identifiants du tracker (D-30) | Ne peut pas être présentée comme le produit, comme une mesure de temps réel ou comme une preuve d'identité ; une revendication exigerait un débit mesuré sur la machine cible et un protocole dédié. |
| **Reproductibilité legacy** | **Revendiquée** | Deux runs byte-identiques, trois SHA-256 (§1.19) ; indépendant des poids (§1.20) | Déjà mesurée. Ne dit rien de la justesse. |
| **KPI « Tracks observés dans au moins une zone »** | **Mesuré sur artefacts — non revendiqué comme identité** | Comptage dédié des `track_uid` distincts avec observation en zone valide dans `observations.parquet`, **toutes les pistes incluses depuis D-40** (§1.25, D-32) ; 10 tests dédiés | Ne peut pas être présenté comme un nombre de clients uniques : une piste n'est pas nécessairement une personne ; la justesse du Re-ID reste `PENDING`. |

**Règle.** Une revendication de **généralisation du pipeline** ou de **justesse d'identité** ne peut être ajoutée que si la ligne correspondante passe de `PENDING` à « revendiquée » avec sa mesure et son protocole. Le déterminisme, la cohérence arithmétique et la cohérence interne entre deux heuristiques **ne sont pas** des preuves de justesse. Le modèle externe `yolo11n_person_conf050.pt` reste **non adopté** : identique à `T44` (D-17) et inférieur à `best.pt` sur le seul split défendable (0,852 / 0,372 contre 0,911 / 0,594, D-19).

**Décision (D-28) :** registre des revendications adopté ; aucune mention de « généralisation » ou de « justesse d'identité » n'est ajoutée sans la mesure correspondante. `models/best.pt` reste le modèle de production ; le modèle externe n'est pas adopté.

**Mise en œuvre dans l'interface (D-33) :** les bandeaux `same_clip` et « engagement observé ≠ intention d'achat » ne sont plus affichés en haut du dashboard ; l'alerte sur les artefacts absents reste visible et `evaluation_scope` demeure dans le bloc « Qualité, limites et traçabilité ». Le registre ci-dessus reste la référence opposable.

### 1.22 Port ciblé depuis le zip externe (2026-11-16)

**Objet.** L'archive `cctv_heatmap_corrige(5).zip` a été auditée comme source
d'idées, pas comme base de code. Elle n'est pas adoptée et le legacy reste figé
comme baseline.

**Constats d'audit.** Tests exécutés dans un environnement UTF-8 :
**22/22** passent ; sans `PYTHONIOENCODING=utf-8`, **12/22** échouent en cp1252
car `main.py` imprime des caractères Unicode (`═`). Un run de 300 frames ne
démarre qu'après ajout de `fuse_score` à `tracker_config.yaml`. Sur ce run :
25 pistes, dont **8 identifiants ≥ 10 000** créés par `UniqueIdGuard`, et
**259 corrections d'identifiant** ; `zone_counts()` reste périmé après cinq
frames d'absence ; `distance_m` est produite sans calibration en divisant par
100 px/m par défaut. Ces défauts interdisent d'utiliser l'archive telle quelle.

**Trois idées retenues, portées dans `src/shopsight/` avec tests :**

| Apport | Implémentation | Invariant testé |
|---|---|---|
| Hystérésis temporelle de zone | `spatial/zones.py` : machine à états `_ZoneState` ; `zone_enter_frames = 3`, `zone_exit_frames = 3` dans `PipelineConfig` | une oscillation d'une frame ne crée ni entrée ni sortie ; une entrée non confirmée reste hors zone ; `Σ dwell` d'un track ≤ sa durée |
| Revisite seuillée | `spatial/indicators.py` : `Segment.revisit`, `_mark_revisits`, `zone_min_revisit_absence_s = 3.0` | un retour sous le seuil n'est pas une revisite ; `zone_metrics.revisits` somme les segments marqués |
| Couverture caméra | `coverage.py` : polygone JSON validé (format liste ou `{"polygon": ...}`) ; `heatmap.py` rejette les points hors couverture et grise les angles morts ; `--coverage` | points rejetés comptés, `heatmap.npz` porte le masque et les compteurs, `manifest.coverage` est auditable |
| Distance optionnelle | `spatial/distance.py` : `distance_px` toujours produit ; `distance_m` **seulement** si `--ppm` ; pas inférieur à `2 px` ignoré, saut supérieur à `2,0` hauteurs de boîte ignoré, trou non comblé ; `track_metrics.parquet` | sans calibration, la colonne `distance_m` n'existe pas ; avec `--ppm`, `distance_m = distance_px / ppm` |

**Décision (D-29) :** l'archive externe n'est **pas adoptée**. Seules les trois
idées ci-dessus entrent dans le produit, sous leurs propres invariants et avec
des tests ; le legacy n'est pas modifié. Le nombre de tests passe de **280 à
326** (0 échec, Ruff 0 erreur). Aucune nouvelle revendication : la couverture
est un masque manuel, `--ppm` reste une approximation de perspective unique, et
la justesse d'identité ou la généralisation du pipeline demeurent non mesurées
(§1.21). `manifest.json` expose `coverage`, `calibration` et
`zone_hysteresis` ; `calibration.metric_distance_available = false` interdit
d'interpréter une colonne `distance_m` non calibrée.

### 1.23 Démonstration live séparée, hors produit (2026-11-16)

**Objet.** Répondre à la demande initiale de « tracking en temps réel » sans
changer le périmètre du produit. `scripts/live_preview.py` est une démonstration
visuelle indépendante : webcam, flux RTSP ou fichier → YOLO11 + ByteTrack →
overlay des zones → bandeau débit/latence. Elle n'écrit **aucun artefact
canonique** et ne calcule ni segments, ni revisites, ni engagement, ni identité.
Le produit reste le pipeline batch décrit au §2 ; aucun mode `shopsight live`
n'est ajouté.

**Périmètre exact.**

| Aspect | Démonstration live | Produit offline |
|---|---|---|
| Source | webcam, RTSP ou fichier | fichier vidéo validé + `zones.json` |
| Sortie | fenêtre OpenCV, aucune écriture disque | `runs/<run_id>/` complet |
| Zones | affectation instantanée, sans hystérésis | affectation confirmée, segments, revisites |
| Identifiants | IDs du tracker affichés | `track_uid`, `visit_id` auditables |
| Métriques | débit et latence d'inférence locales | engagement M3, artefacts, manifeste |
| Statut | `DEMO LIVE - NON EVALUEE` | `evaluation_scope = "same_clip"` |

**Garde-fous.** Le bandeau commence toujours par `DEMO LIVE - NON EVALUEE` ; les
identifiants d'une URL RTSP sont retirés ; les zones affichées sont instantanées,
donc différentes de l'affectation avec hystérésis du produit ; les identifiants
sont ceux du tracker, jamais des visiteurs uniques. `config/zones.json` (634×360)
ne s'applique qu'à une source de même résolution : sinon fournir un `zones.json`
adapté ou `--no-zones`.

**Validation exécutée.** `tests/test_live_preview.py` couvre 10 cas sans modèle
réel (parsing et masquage de source, statistiques, bandeau, dessin, contrôle de
résolution, boucle headless, entrées invalides). La suite passe de **329 à 339
tests** (0 échec, Ruff 0 erreur). Un smoke test sur `videos/V01.mp4`,
`config/zones.json` et `models/best.pt`, limité à 2 frames, donne
`frames=2`, `durée=3,77 s`, `débit=0,53 fps`, `latence_moy=1881,9 ms`,
`latence_p95=3560,8 ms`. Ce chiffre sert uniquement de preuve d'intégration :
chargement du modèle à froid, CPU 2 cœurs, aucune valeur de benchmark.

**Décision (D-30) :** la démonstration live reste **hors produit** et non
évaluée. Aucune revendication de temps réel, de débit, de latence ou d'identité
n'est ajoutée : le produit conserve son périmètre batch et ses limites
`same_clip` / `PENDING`. La fenêtre webcam/RTSP et un éventuel GPU restent à
valider sur la machine cible.

### 1.24 Suppression de la classification par zone (D-40, 2026-11-26)

**Statut.** La règle adoptée en D-31 le 2026-11-18 est **intégralement révoquée**
dans le produit, le legacy, les runs existants et l'interface. Aucune piste n'est
classée ni exclue selon une zone : les compteurs de zones, `zone_engagement.csv`,
le taux d'engagement et les preuves M3 incluent **toutes** les observations, y
compris celles de la zone fonctionnelle `caisse`. D-23 et D-31 sont révoqués par
D-40 pour la partie « colonne de classification » ; le contrat M3 canonique à 24
colonnes est conservé.

| Aspect | État après D-40 |
|---|---|
| Configuration | `employee_zone` retiré de `config/zones.json`, `config/zones_V02.json` et `legacy/cctv_heatmap/zones.json` ; `Zone` (Pydantic, `extra = "forbid"`) refuse le champ |
| Produit | `src/shopsight/employee.py` supprimé ; plus de colonne `is_employee`, d'artefact `employee_tracks.parquet` / `zone_metrics_customer.parquet`, ni de bloc `manifest.employee_zone`, `summary.n_employees` ou `summary.n_customer_tracks` |
| Dashboard | lecture seule, cinq vues analytiques inchangées, plus la vue Démonstration ajoutée en D-49 ; plus de filtre, d'avertissement ni de couleur liée à une classe de personne ; KPI « Engagement » calculé sur toutes les observations, aide « toutes les observations du run sont comptées » |
| Legacy | `core/employee.py` supprimé ; `main.py`, `core/zone_manager.py` et `utils/dashboard.py` ne séparent plus aucune détection |
| Runs existants | quatre runs (`20261105T090422Z_171ff1`, `20261105T091145Z_974a7f`, `20261120T073221Z_208a94`, `20261120T082434Z_5f8da7`) réécrits après sauvegarde complète : colonnes et artefacts supprimés, manifestes nettoyés, `m3` et `zone_engagement.csv` recalculés sur toutes les pistes ; `evaluation_scope = "same_clip"` conservé |

**Arbitrage P0/P1.** Trois options étaient ouvertes : conserver la règle en la
masquant à la lecture, ignorer les champs aux artefacts à la lecture, ou
réécrire les runs. L'option « réécrire » est retenue : la sauvegarde des 882
fichiers (0,467 GiB) précède toute modification, les runs non versionnés sont
nettoyés en place et les fichiers non suivis du dépôt restent intacts. Le
comptage inclut toutes les pistes, y compris celles passant par la caisse.

**Limite opposable.** Aucune classification de personne, aucun visage, aucun
crop et aucun descripteur biométrique ne sont utilisés. Un `track_id` reste un
identifiant de suivi pseudonyme : `n_tracks` n'est pas un nombre de visiteurs
uniques et la justesse du Re-ID reste `PENDING` (§1.21, §5).

**Validation exécutée.** Sept tests de verrouillage écrits **rouges** avant
toute modification dans `tests/test_no_employee_rule.py` (configuration, modèle
`Zone`, modules supprimés, sources sans règle, artefacts du pipeline, lecture du
dashboard, runs existants) ; les tests de l'ancienne règle
(`test_employee.py`, `test_legacy_employee.py`) sont supprimés et les tests du
dashboard/KPI adaptés. Suite ciblée : 75 tests verts. Suite complète, Ruff et
`git diff --check` consignés au moment du commit.

**Décision (D-40) :** suppression complète, à la demande de l'auteur (accord
explicite pour la mise à jour de `README.md`). Aucune règle de personnel, aucun
artefact dérivé et aucun filtre ne subsistent. D-23 et D-31 sont révoqués en ce
qu'ils introduisaient la colonne `is_employee` et les artefacts associés ; D-32
et D-39 sont alignés sur le comptage intégral. Détail : §1.25, §1.32, §2.1, §3.3,
§5, §7.2.

### 1.25 KPI « Tracks observés dans au moins une zone » (2026-11-19)

**Objet.** À la demande de l'auteur, ajouter un KPI de réconciliation qui compte
les pistes observées dans au moins une zone du magasin, sans toucher au KPI
historique `Tracks detected in the areas`.

| Aspect | Comportement retenu |
|---|---|
| Libellé | Nouveau KPI français `Tracks observés dans au moins une zone`, affiché à côté du libellé anglais inchangé ; 7 colonnes à la livraison (D-32), réorganisé en sections par D-33. |
| Calcul | `tracks_observed_in_zone()` dans `dashboard/data.py`, **dédié** : dénombre les `track_uid` distincts ayant au moins une observation en zone valide. `tracks_in_zones()` garde son calcul historique (`None` sur artefact vide, aucun filtre de validité de zone). |
| Zone valide | `layer` et `zone_id` non nuls ; repli sur `zone_name` pour les runs anciens sans `zone_id`. `zone_id = 0` est une valeur valide (test de non-nullité, pas de vérité). |
| Cas limites | Une piste vue dans plusieurs zones est comptée une fois ; sans zone valide elle est exclue ; un fichier vide donne `0` ; l'absence d'identifiant de piste exploitable donne `None` (« n/d »), jamais une valeur inventée. |
| Compatibilité | depuis D-40, **toutes les pistes sont comptées** et aucune colonne ni artefact de classification ne subsiste. Aucun changement de détection, de tracking ou de Re-ID ; aucun artefact ni schéma modifié. |

**Limite opposable.** Ce KPI mesure des **pistes**, pas des personnes : il n'est
ni un nombre de clients uniques, ni une preuve que deux observations d'un même
`track_uid` appartiennent à un même individu. La justesse d'identité reste
`PENDING` (§1.21, §5) ; aucune affirmation de ce type n'est ajoutée.

**Validation exécutée.** `tests/test_tracks_in_zones_kpi.py` (10 tests :
invariance de l'ancien KPI, libellé, déduplication, zone invalide, `zone_id = 0`,
fichier vide, données manquantes, repli `zone_name`, comptage intégral depuis
D-40), rouge avant implémentation puis vert. Suite **356 → 366 tests**, 0 échec,
Ruff 0 erreur.

**Décision (D-32) :** calcul dédié sous libellé français, sans altérer le KPI
historique ; le comptage intégral est aligné par D-40. Détail : §7.2, D-32.

### 1.26 Refonte de lisibilité du dashboard (2026-11-19)

**Objet.** À la demande de l'auteur, rendre l'interface plus lisible et claire
dans les **cinq vues**, sans changer les calculs ni les artefacts.

| Vue | Adaptation |
|---|---|
| En-tête | Les deux bandeaux conceptuels (`same_clip`, « engagement observé ≠ intention d'achat ») sont retirés ; l'alerte sur les artefacts absents est conservée. `evaluation_scope` reste dans le bloc « Qualité, limites et traçabilité » (§1.21). |
| Synthèse | 7 métriques sur une seule ligne remplacées par « Volume et traitement » (4), « Engagement et réconciliation » (3) et « Preuves M3 ». Libellés courts à l'affichage ; noms exacts D-32 conservés dans l'aide. La section « Personnel » de D-33 a été retirée en D-39 puis supprimée avec la règle en D-40. |
| Zones / Trajectoires / Preuves M3 | Filtres regroupés sous un titre « Filtres » et alignés en colonnes. |
| Toutes les vues | Paires libellé/valeur affichées sous forme de tableau au lieu de dictionnaires Python bruts ; orthographe et accents corrigés. |

**Limite opposable.** Aucune valeur ni méthode de calcul n'est modifiée par D-33
: les deux KPI de pistes gardent leurs libellés exacts dans l'aide et les
documents (D-32), et le retrait des bandeaux n'ajoute aucune revendication
(§1.21). Depuis D-40, toutes les pistes sont comptées et aucune classe de
personne n'est signalée.

**Validation exécutée.** 5 tests de structure ajoutés à
`tests/test_dashboard.py` (sections de la Synthèse, libellés courts et noms
exacts, absence de dictionnaires bruts, contenu de l'en-tête, groupement des
filtres), rouges avant implémentation puis verts. Suite **366 → 371 tests**,
0 échec, Ruff 0 erreur.

**Décision (D-33) :** refonte présentationnelle seule ; détail : §7.2, D-33.

### 1.27 Sélection d'une vidéo locale depuis le dashboard (2026-11-19)

**Objet.** À la demande de l'auteur, permettre de choisir une vidéo de son
disque depuis le filtre `Vidéo (video_id)` du dashboard, sans transformer le
dashboard en outil de traitement.

| Élément | Comportement retenu |
|---|---|
| Contrôle | Option « Parcourir une vidéo… » ajoutée au `selectbox` `Vidéo (video_id)` ; saisie d'un chemin local côté serveur. |
| Validation | Fichier existant + extension `.mp4/.avi/.mov/.mkv/.webm` ; chemin revalidé côté serveur (un widget n'est pas une frontière de sécurité). |
| Correspondance | SHA-256 calculé en flux et comparé à `manifest.video.sha256` des runs ; le run correspondant est sélectionné. |
| Absence de run | Message explicite : le dashboard ne relance pas le pipeline ; commande CLI indicative `shopsight run --video … --zones …`. |

**Arbitrage P0/P1.** L'auteur avait d'abord demandé la relance du pipeline
depuis le dashboard. Le conflit avec D-24 (dashboard lecture seule) et H-08
(pas de frontend/API de traitement), ainsi que le blocage technique du
`zones.json` calibré sur 634×360 (`pipeline.py:233-238`), ont été arbitrés en
faveur du maintien du dashboard lecture seule : aucun avenant, aucun appel à
`pipeline.run()`, aucun champ `zones.json` ; `README.md` est depuis mis à jour en D-40 avec l'accord explicite de l'auteur.

**Limite opposable.** Aucune frame n'est affichée, aucune métrique calculée,
aucun artefact écrit. Le produit reste offline batch ; la portée
`evaluation_scope = "same_clip"` et le registre §1.21 sont inchangés.

**Validation exécutée.** 3 tests ajoutés à `tests/test_dashboard.py`
(option de parcours et garde-fou lecture seule, validation du chemin,
SHA-256 en flux), rouges avant implémentation puis verts. Suite
**373 → 376 tests**, 0 échec, Ruff 0 erreur.

**Décision (D-34) :** ajout d'un parcours de vidéo locale en lecture seule ;
détail : §7.2, D-34.

### 1.28 Run V02 et zones dérivées (2026-11-20)

**Objet.** Rendre `videos/V02.mp4` analysable par le pipeline batch et
retrouvable par le dashboard, sans toucher au modèle ni à l'interface.

| Élément | Valeur retenue |
|---|---|
| Vidéo | `videos/V02.mp4` : 640×360, 30 fps, 1 810 frames (60,33 s), 3 430 029 octets, SHA-256 `432309a65e5a310443e679f62616cb26f2c4b2b5182f23389f4d14dffb374513`. |
| Zones | `config/zones_V02.json` : 6 zones dérivées de `config/zones.json` (634×360) par mise à l'échelle des seules coordonnées x, `round(x × 640/634)` ; y, `zone_id`, noms, couches, catégories, priorités et couleurs inchangés. Aucun champ de classification de personne (D-40). |
| Hypothèse | Géométrie supposée identique à la résolution près : aucun redessin manuel, aucune vérité terrain de zones. Le champ `source` du nouveau fichier trace la dérivation. |
| Validation | `shopsight validate-zones --zones config/zones_V02.json --video videos/V02.mp4` : 6 zones valides, SHA-256 des zones `369080528c2b79e7c6d746e6451260c634b00777b5bb58d364fcdf8192386f01`. |
| Run | `runs/20261120T073221Z_208a94` (non versionné) : 1 810 frames, 40 pistes, 308,148 s à 5,874 fps sur CPU ; les 40 pistes sont comptées sans distinction (run réécrit en D-40). |
| Découvrabilité | `available_runs()` liste le run ; `video_id()` donne `V02.mp4 (432309a6)` ; `manifest.video.sha256` vaut `432309a65e5a310443e679f62616cb26f2c4b2b5182f23389f4d14dffb374513`. |

**Portée.** Aucun changement de code, de modèle (`models/best.pt` inchangé) ni
d'interface : le dashboard reste lecture seule (D-24/D-34) et c'est la CLI qui
produit le run. Le run porte `evaluation_scope = "same_clip"` : ses compteurs
décrivent ce clip, ni une généralisation, ni un nombre de clients uniques.
`README.md` est depuis mis à jour en D-40.

**Validation exécutée.** Dérivation vérifiée mécaniquement (y et métadonnées
identiques, x = arrondi de x×640/634), `validate-zones` vert, run complet,
retrouvable par `available_runs()` et par SHA-256. Suite **376 tests**, 0 échec,
Ruff 0 erreur, `git diff --check` propre.

**Décision (D-35) :** config de zones dérivée et run V02 produits par CLI, hors
du dashboard ; l'hypothèse géométrique est documentée, non revendiquée comme
calibration terrain.

### 1.29 Régénération complète du run HD_CCTV (2026-11-20)

**Objet.** Combler les artefacts absents du run de démonstration
`20261105T090422Z_171ff1` sans écraser ce dernier ni modifier le produit.

| Élément | Valeur retenue |
|---|---|
| Constat | Le run du 05/11 précède MS3/MS4/MS5/D-31 : manifeste sans bloc `tracking`, zones SHA `27cf48fc…`, 10 artefacts seulement. `load_run()` signale à juste titre `flow_matrix`, `events`, `observations`, `visits` absents. |
| Vidéo | `legacy/cctv_heatmap/HD_CCTV.mp4` : 634×360, 13,093 fps, 1 283 frames, SHA-256 `2e2b3f67d1ac594d31a78fb775501212079057b4cd178493f4e7ff2ef2a2cfc6`. |
| Commande | `shopsight run --video legacy/cctv_heatmap/HD_CCTV.mp4 --zones config/zones.json --out runs` — aucun code, config ni modèle modifié. |
| Run | `runs/20261120T082434Z_5f8da7` (non versionné) : 1 283 frames, 97 pistes, 261,228 s à 4,911 fps sur CPU ; `missing = ()`, 13 fichiers parquet, bloc `tracking` présent, zones SHA `42947c99…`. |
| Ancien run | Conservé tel quel : ses quatre artefacts manquants restent signalés. Les deux runs sont regroupés sous `HD_CCTV.mp4 (2e2b3f67)`. |

**Garde de portée.** HD_CCTV est V01, utilisé à l'entraînement (§1.18) : les
nouveaux compteurs sont **en distribution** et le run reste
`evaluation_scope = "same_clip"`. Aucune revendication de justesse, de
généralisation ou de nombre de clients uniques n'est ajoutée. Le dashboard
reste lecture seule (D-24/D-34) ; sans `--run`, `available_runs()` sélectionne
le run le plus récent, donc le run régénéré.

**Validation exécutée.** `load_run()` : `missing = ()` sur le nouveau run,
4 artefacts manquants confirmés sur l'ancien ; `video_id()` et le SHA-256
vidéo vérifiés ; suite **376 tests**, 0 échec, Ruff 0 erreur,
`git diff --check` propre. `README.md` est depuis mis à jour en D-40.

**Décision (D-36) :** régénération par CLI du run HD_CCTV avec le pipeline
actuel, ancien run conservé pour traçabilité.

### 1.30 Ouverture contrôlée des portes PENDING (2026-11-20)

**Objet.** À la demande de l'auteur, traiter tout ce qui est closable sans
donnée externe, sans jamais déclarer `PASS` une mesure absente.

| Élément | Résultat |
|---|---|
| Rendu navigateur | Cinq vues exercées dans le navigateur sur `20261120T082434Z_5f8da7`. Latence mesurée : réponse 148 ms, DCL/load 1 591/1 594 ms, 135 ressources, changement d'onglet 218 ms ; trace 1 883 ms, 6 tâches longues (1 110 ms cumulés, max 742 ms). |
| Repli et garde-fous | Run ancien `20261105T090422Z_171ff1` : bandeau d'artefacts absents et avertissement de repli M3 affichés ; cellule `evaluation_scope = same_clip` confirmée dans le DOM. |
| Checklist MS7 | Contrôles 1–17 consignés comme `OBSERVÉ` ou `PENDING` dans `docs/MS7_ACCEPTANCE.md` ; **aucune signature ajoutée** : elle appartient à l'auteur. |
| Gabarits | `annotations/entries.csv`, `reid_pairs.csv`, `m3_labels.csv` (en-têtes seuls) et `annotations/README.md` (formats, seuils, commandes, règle d'indépendance de l'annotation). |

**Portes non closes.** Aucun `gt.txt` ni vidéo de 1 h n'existent ; l'auteur a
indiqué ne pas fournir ces deux jeux. La mesure de peinture reste partielle :
Paint Timing vide et `requestAnimationFrame` bridé dans le navigateur intégré,
LCP/INP/CLS non calculés par l'outil de trace. MS3, la performance sur vraie
vidéo de 1 h, HOTA, le cross-camera et la signature MS7 restent donc `PENDING`
sur le clip magasin (§5). D-41 (2026-11-29) outille HOTA et CLEAR/Identity sur
MOT17 public avec TrackEval 1.3.0, sans fournir de GT ni publier de score réel
(§1.33). La porte de vérité terrain de l'ancienne règle de personnel est retirée
du registre en D-40.

**Validation exécutée.** Suite **376 tests**, 0 échec, Ruff 0 erreur,
`git diff --check` propre. Aucune métrique de qualité inventée.

**Décision (D-37) :** clôture partielle et documentée des portes observables ;
les gabarits permettent à l'auteur de fournir les trois jeux annoncés (entrées,
paires Re-ID, labels M3), après quoi les scripts existants produiront les
rapports de mesure.

### 1.31 Vue vectorielle des détections dans le dashboard (2026-11-21)

**Objet.** À la demande de l'auteur, afficher des « images de détection et de
tracking » sans introduire de frame vidéo ni de crop de personne dans le
dashboard.

| Élément | Détail |
|---|---|
| P0 arbitré | Rendu vectoriel retenu (boîtes + identifiants de suivi + polygones de zones). Les frames de `overlay.mp4` sont écartées de l'onglet `Trajectoires` : elles contrediraient D-24/D-34 et les contrôles MS7 n°10–11. Cette exclusion est révisée par D-49 : l'overlay est affiché dans une vue Démonstration séparée, sans frame dans `Trajectoires`. |
| P1 arbitré | Intégration dans l'onglet `Trajectoires` existant ; les cinq vues et la checklist MS7 restent inchangées. La vue Démonstration est ajoutée en D-49 sans modifier le rendu vectoriel de `Trajectoires`. |
| Données | `tracks.parquet` (1 283 frames, `x1/y1/x2/y2`, `track_id`, `conf`) et le `zones.json` déclaré dans le manifeste. Aucune lecture vidéo, aucun crop, aucun descripteur biométrique. |
| Rendu | `tracking_figure()` ne produit que des `shapes` rectangulaires/polygonales et des annotations `#track_id` : **0 trace d'image**. Toutes les boîtes ont la même couleur depuis D-40 ; aucune légende ne distingue une classe de personne. |
| Tolérance | frames et boîtes invalides ignorées, colonnes interdites refusées, polygones absents signalés par un message explicite. |
| Vérification | 6 tests écrits rouges puis verts ; suite **402 tests**, 0 échec, 1 skip, Ruff 0 erreur. Onglet Trajectoires rendu sur `20261120T082434Z_5f8da7` : console navigateur sans erreur. |

**Décision (D-38) :** la vue vectorielle remplace l'affichage de frames brutes dans `Trajectoires` ;
aucun artefact n'est écrit, aucun pipeline n'est relancé, aucune métrique ni
revendication nouvelle n'est ajoutée. `README.md` est depuis mis à jour en
D-40 ; `docs/MS7_ACCEPTANCE.md` reste inchangé. **Révisée par D-49 (2026-12-05)** :
l'overlay est affiché dans une vue Démonstration séparée, sans réintroduire de
frame dans `Trajectoires`. Détail : §1.31, §1.40.

### 1.32 Retrait des compteurs employés du dashboard (2026-11-21) — **révoqué par D-40**

**Statut historique.** À la demande de l'auteur, l'affichage « Employés (zones
personnel) » a été retiré de `Synthèse` (bloc, KPI et caption) et de `Zones`
(tableau et message d'état vide). Le retrait ne concernait que l'interface :
les données et les garde-fous de D-31 restaient alors produits, avec une
distinction orange des pistes dans `Trajectoires`.

**Décision (D-39) :** retrait d'affichage, pas de fonction ; D-31 restait vrai
côté données et sa description de §1.24 était corrigée pour ne plus annoncer de
KPI dashboard. `README.md` et `docs/MS7_ACCEPTANCE.md` étaient inchangés.
**D-40 (2026-11-26) révoque cet état intermédiaire** : la règle, ses artefacts,
ses filtres et sa couleur sont supprimés partout ; voir §1.24 pour l'état courant.
Les 2 tests rouges puis verts de D-39 et la suite **404 tests** de l'époque sont
consignés à titre historique.

### 1.33 Évaluation MOT publique reproductible — MOT17 / TrackEval (2026-11-29)

**Objet.** À la demande de l'auteur : choisir un dataset public annoté, installer
TrackEval, préparer le pipeline de métriques et documenter le format exact des
annotations. La demande sur la distance au trait d'étagère (métrique DST) reste
une question séparée : aucune géométrie n'a été fournie ni validée.

**Arbitrage P0/P1 validé avant code.**

- **P0 :** MOT17, split `train`, séquence `MOT17-04-FRCNN` ; TrackEval **1.3.0** ;
  métriques `CLEAR`, `Identity`, `HOTA` ; backend `--backend trackeval` ajouté
  à côté du moteur interne, rapport JSON distinct, défaut `internal` inchangé.
- **P1 :** aucun téléchargement automatique (licence MOTChallenge à accepter par
  l'auteur), aucun score publié sans GT, aucun rapport présenté comme une preuve
  de généralisation ou de justesse Re-ID. Touch-list fermée :
  `src/shopsight/mot_eval.py`, `scripts/evaluate_tracking.py`, leurs tests,
  `requirements.txt`, `requirements.lock.txt`, `annotations/README.md` et
  `PROJECT_MAP.md`. `README.md` non modifié (accord explicite requis).

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/mot_eval.py` | conversion de `tracks.parquet` en MOTChallenge 1-based (`class = 1 = pedestrian`, `visibility = -1`), layout temporaire pour TrackEval, rapport avec version, empreintes SHA-256 des entrées, longueur de séquence et métriques `HOTA/DetA/AssA/MOTA/MOTP/IDF1/IDP/IDR/IDSW/Frag`. |
| `scripts/evaluate_tracking.py` | `--backend trackeval`, `--seq-name`, `--seq-length` ; garde-fou d'entrées et rapports `PENDING`/`ERROR` sans chiffre si la GT manque ; le backend interne et le mode `--repro` restent inchangés. |
| Dépendances | `trackeval==1.3.0`, `pycocotools==2.0.11`, `tabulate==0.10.0` épinglés dans `requirements.txt` et `requirements.lock.txt`. L'installation avait monté `numpy` et `opencv-python` au-delà des versions du projet (`2.2.6`, `4.12.0.88`), qui ont été restaurées ; l'import TrackEval a été vérifié. |
| `annotations/README.md` | arborescence MOT17, format exact `frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility`, règles d'identité et de visibilité, commande de mesure. |
| Conflit TrackEval | `Evaluator.evaluate()` retourne `(results, messages)` ; `HOTA` est un vecteur de seuils, moyenné dans le rapport. |

**Validation exécutée.** Douze tests écrits **rouges** avant le code dans
`tests/test_mot_eval.py` et `tests/test_evaluate_tracking.py`, puis verts :
conversion 1-based/classe 1, rapport sur pistes parfaites (HOTA/MOTA/IDF1 = 1,
IDSW = 0), entrées absentes, backend CLI. Suite ciblée **12 passed** ; suite
complète **398 passed, 1 skipped** ; Ruff 0 erreur ; `git diff --check` propre.
Aucun fichier non suivi préexistant n'est indexé.

**Limites et portée.** Aucune GT MOT17 n'a été fournie : l'outillage est prêt,
mais **aucune métrique réelle n'est publiée** et la porte de vérité terrain du
clip magasin reste `PENDING`. Le rapport porte explicitement
`evaluation_scope = "mot17_public_benchmark"` : MOT17 est un benchmark piéton
urbain, pas un magasin. Une mesure sur cette séquence ne prouve ni la
généralisation du pipeline au domaine retail, ni la justesse du Re-ID, ni la
qualité des comptages clients.

**Décision (D-41) :** dataset public MOT17 (split `train`), TrackEval 1.3.0 en
backend optionnel et format MOTChallenge documenté comme contrat d'entrée ; le
moteur interne et son périmètre `same_clip` ne sont pas remplacés. Détail du
format et commande de mesure : `annotations/README.md` ; état des portes : §4 et
§5.

### 1.34 Distance du client au trait d'étagère — V1 pixels (2026-11-29)

**Objet.** À la demande de l'auteur, ajouter une métrique de distance entre le
client et le trait dessiné dans l'étagère. Choix actés : **segment à deux
extrémités** et **position du client = centre inférieur de la boîte** (point de
pied déjà produit par le détecteur). L'auteur ayant demandé de poursuivre
l'implémentation sans arbitrer les deux dernières questions, la V1 retient les
options proposées par défaut : distance **normalisée en pixels**, calibration
en mètres dans une **deuxième étape**.

**Arbitrage P0/P1 validé avant code.**

- **P0 :** segment fourni par un JSON optionnel `--shelf-line` ; distance
  euclidienne au segment avec projection bornée dans `[0, 1]` ; normalisation
  par la diagonale de l'image ; artefact dédié et bloc manifeste distinct.
- **P1 :** aucune coordonnée inventée (sans fichier, bloc `PENDING` et aucun
  artefact), aucun mètre ni calibration dans cette version, aucun changement de
  schéma pour `tracks.parquet` et `observations.parquet`, aucune revendication
  d'engagement ou de généralisation. `README.md` inchangé (accord explicite
  requis). Touch-list fermée : `src/shopsight/shelf_distance.py`,
  `src/shopsight/pipeline.py`, `src/shopsight/cli.py`, leurs tests et
  `PROJECT_MAP.md`.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/shelf_distance.py` | `ShelfSegment` (quatre coordonnées finies, extrémités distinctes, dans l'image, champs interdits en plus), chargement JSON strict, distance point–segment, tri déterministe par `(frame_idx, track_id)`, résumé sans valeur inventée (`None` si aucune observation), blocs manifeste `MEASURED`/`PENDING`. |
| `src/shopsight/pipeline.py` | `run(..., shelf_line_path=None)` ; calcul à partir des `TrackPoint` (pied), écriture optionnelle de `shelf_distance.parquet`, bloc `shelf_line_distance` avec géométrie, empreinte SHA-256 du fichier, point, normalisation, statistiques et `evaluation_scope = "same_clip"`. |
| `src/shopsight/cli.py` | option `--shelf-line <fichier.json>` ; configuration invalide = échec explicite du run, jamais une géométrie par défaut. |
| `shelf_distance.parquet` | `frame_idx, track_id, point_x, point_y, projection_t, distance_px, distance_norm_diag` ; `distance_norm_diag = distance_px / hypot(largeur, hauteur)` ; aucune colonne `distance_m`. |
| Manifeste | `distance_unit = "pixels"`, `distance_m = null`, `calibration_status = "PENDING"` ; sans segment, `status = "PENDING"` avec raison et `artifact = null`. |

**Géométrie à fournir par l'auteur** (aucune valeur par défaut). Exemple de
syntaxe uniquement, **pas un tracé recommandé** :

```json
{"x1": 0, "y1": 50, "x2": 634, "y2": 50}
```

Les quatre nombres sont des pixels de l'image source (`634×360` pour
`HD_CCTV.mp4`). Le tracé doit être validé par l'auteur avant toute mesure
publiée ; `zones.json` reste inchangé.

```powershell
& '.\.venv\python.exe' -m shopsight run --video legacy\cctv_heatmap\HD_CCTV.mp4 `
  --zones config\zones.json --shelf-line config\shelf_line.json --out runs
```

**Validation exécutée.** Quatorze tests écrits **rouges** avant le code (11
géométrie/configuration, 3 intégration pipeline), puis verts : distance au
segment avec projection bornée, segment diagonal, JSON valide/invalide, tri et
normalisation, résumé sans observation, artefact et manifeste avec/sans
segment, refus d'une configuration dégénérée. Suite ciblée **14 passed** ; suite complète **412 passed, 1 skipped** ; Ruff 0
erreur ; `git diff --check` propre.

**Limites.** Aucune coordonnée d'étagère n'a été fournie : aucun résultat réel
n'est publié et le bloc manifeste reste `PENDING` sans `--shelf-line`. La V1
ne produit pas de mètres : la calibration (homographie ou échelle) est une
deuxième étape. Une distance au trait ne mesure ni l'engagement, ni une
présence « face à l'étagère » validée, ni la généralisation à un autre magasin ;
le périmètre reste `same_clip` sur une seule vidéo.

**Décision (D-42) :** métrique de distance au trait livrée comme extension
optionnelle en pixels normalisés, avec géométrie explicitement fournie et
garde-fou `PENDING` ; aucun artefact canonique existant n'est modifié. Détail :
`src/shopsight/shelf_distance.py` ; portée : §5.

### 1.35 Distance au trait d'étagère — garde-fou de validation et score `v_D` préparé (2026-11-29)

**Objet.** La mission suivante supersède D-42 sur un point précis : D-42
acceptait quatre coordonnées seules comme géométrie « fournie » et produisait
alors une mesure. La mission impose désormais que les coordonnées restent
**nulles** tant que la géométrie réelle n'est pas validée par une **preuve
visuelle**, et qu'aucun score ne soit calculé dans cet état. Le calcul doit être
partagé entre batch et streaming, et la calibration physique reste reportée.

**Audit initial consigné avant code.**

- `config/zones.json` : `version 2`, `634×360`, six zones, aucun champ de trait ;
  `ZoneSet` interdit les champs supplémentaires (`extra="forbid"`).
- `Detection.bbox = (x1, y1, x2, y2)` et `Detection.foot = ((x1+x2)/2, y2)` :
  le bottom-center existe déjà et sert de point client (`detector.py:21-35`).
- `v_D` historique dans `segment_evidence()` (`indicators.py:344-384`) :
  `exp(-reach_k * mean_dist_norm)` au centroïde de zone, `reach_k = 1.5`.
  Aucun `d_ref` n'existe et aucune valeur de seuil expérimental n'est fournie.
- D-42 produisait `distance_norm_diag` mais pas les quatre champs demandés,
  et ne disposait d'aucun contrôle de preuve visuelle.
- Streaming audité en lecture seule (`src/shopsight/streaming/**`, tests et docs
  non suivis) : aucun artefact Parquet, aucun manifeste, aucune fonction de
  distance/proximité. Le module géométrique doit donc rester pur et l'artefact
  additif pour ne casser ni le socle actuel ni une future intégration B1/B3.

**Arbitrage P0/P1 validé avant code.**

- **P0 :** calcul pur dans `src/shopsight/geometry/` (`shelf_line.py`,
  `distance.py`, `validation.py`) ; validation stricte avec preuve visuelle ;
  projection orthogonale bornée ; normalisation par la diagonale ; `d_ref`
  explicite ; champs `shelf_distance_norm`, `shelf_proximity_score`,
  `shelf_geometry_valid`, `shelf_line_id`.
- **P1 :** coordonnées nulles et aucun score sans validation ; distance jamais
  présentée en mètres ; `v_D` DST/M3 historique inchangé ; schémas
  `tracks.parquet` et `observations.parquet` inchangés ; `README.md` inchangé ;
  fichiers non suivis préexistants non indexés.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/geometry/shelf_line.py` | `ShelfLineGeometry` : `validated=False` par défaut, coordonnées masquées à `None` tant que la validation n'est pas prouvée, `d_ref` sans valeur par défaut. |
| `src/shopsight/geometry/validation.py` | `validate_shelf_line()` / `load_shelf_line()` : quatre coordonnées finies, extrémités distinctes, dans l'image et fichier de preuve visuelle présent ; sinon géométrie non validée. |
| `src/shopsight/geometry/distance.py` | `bottom_center()`, `project_to_segment()`, `normalized_distance()`, `shelf_proximity_vd()` et `compute_shelf_distance*()`. Score `exp(-d/d_ref)` uniquement avec `d_ref` explicite ; jamais de mètres. |
| `src/shopsight/shelf_distance.py` | Pont D-42 : conserve `shelf_distance.parquet`, ajoute les quatre champs demandés et un bloc manifeste `PENDING` sans chiffre. |
| `src/shopsight/pipeline.py` | `run(..., shelf_line_path=None, shelf_d_ref=None)` : sans preuve visuelle, aucun artefact, `PENDING` avec raison ; avec preuve, artefact dédié et bloc `MEASURED`. |
| `src/shopsight/cli.py` | `--shelf-line` exige une géométrie validée ; `--shelf-d-ref` optionnel, sans valeur par défaut. |

**Champs de sortie.** `shelf_distance_norm` (pixels normalisés par
`hypot(largeur, hauteur)`), `shelf_proximity_score` (score `v_D` candidat, `null`
sans géométrie validée ou sans `d_ref`), `shelf_geometry_valid`,
`shelf_line_id`. Le bloc manifeste porte `v_D_semantics` pour indiquer que le
score n'est **pas** injecté dans le `v_D` historique : toute intégration DST/M3
devra faire l'objet d'un arbitrage explicite distinct.

**Validation exécutée.** Douze tests unitaires nommés T01 à T12, écrits rouges
avant le code, puis verts, couvrent : schéma `zones.json`, géométrie nulle par
défaut, bottom-center, validation, preuve visuelle, projection bornée, segment
oblique, normalisation pixels, `d_ref` absent/explicite, garde-fou et
non-régression DST/M3. Sept tests d'intégration vérifient l'artefact, le
manifeste, les options CLI et l'absence de colonnes de proximité dans
`observations.parquet`. Suite ciblée **19 passed** ; suite complète **417 passed,
1 skipped** ; Ruff 0 erreur ; `git diff --check` propre.

**Limites.** Aucune coordonnée réelle ni preuve visuelle de l'étagère n'a été
fournie : la géométrie reste non validée sur la vidéo source et aucun résultat
terrain n'est publié. La calibration mètres, la décision d'injecter le score
dans la fusion DST/M3 et le seuil éventuel restent des arbitrages futurs.

**Décision (D-43) :** garde-fou de validation ajouté à la distance au trait ;
le score de proximité est préparé comme champ distinct, sans modifier les
résultats historiques ni la compatibilité batch/streaming. Détail : §1.35.

### 1.36 Dessin du trait dans l'annotateur de zones (2026-11-30)

**Objet.** À la demande de l'auteur, le trait d'étagère ne doit plus être saisi
sous forme de coordonnées manuscrites : il est dessiné directement dans
l'interface d'annotation des zones. Audit préalable : le dashboard Streamlit
reste strictement lecture seule (tests `test_dashboard.py`), et le seul
annotateur interactif est `legacy/cctv_heatmap/core/zone_manager.py` (OpenCV,
`cv2.setMouseCallback`). Le nouveau flux l'utilise donc sans transformer le
dashboard ni `zones.json`.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/shelf_annotation.py` | Persistance pure du dessin : `draw_shelf_line()`, `evidence_path_for()`, `save_shelf_line_annotation()`. Les deux points cliqués sont validés avant écriture ; l'image annotée est sauvegardée comme preuve visuelle, puis le JSON est validé par `shopsight.geometry`. |
| `legacy/cctv_heatmap/core/zone_manager.py` | Après la validation des zones, un second écran demande deux clics pour les extrémités, `N`/`Entrée` pour valider, `Z` pour annuler, `Q` pour abandonner. `line_id` et `d_ref` sont saisis explicitement ou restent `null`. Aucune coordonnée n'est tapée à la main. |
| `legacy/cctv_heatmap/main.py` | Option `--shelf-line` : active l'étape de dessin et écrit le JSON à côté de la preuve image. Sans cette option, le comportement historique est inchangé. |

**Chaîne de preuve.** Deux clics → `save_shelf_line_annotation()` → image
`*_evidence.png` → `validate_shelf_line(..., validated=True,
visual_evidence_ref=<image>)` → JSON `shelf_line.json` exploitable par
`--shelf-line`. Le champ `d_ref` reste explicitement `null` sauf saisie ; aucun
score n'est calculé sans géométrie validée et aucune coordonnée n'est inventée.
Le JSON du trait reste distinct de `zones.json` (schéma figé, `extra="forbid"`).

**Validation exécutée.** Sept tests headless (`tests/test_shelf_annotation.py`)
couvrent le non-mutation de la frame source, le chemin de preuve dérivé,
l'écriture d'une géométrie validée avec preuve, la conservation d'un `d_ref`
explicite et le rejet d'un dessin dégénéré ou hors image sans fichier orphelin.
Suite ciblée **26 passed** (7 annotation + 12 T01–T12 + 7 intégration) ; suite
complète et Ruff consignés au moment du commit.

**Limites.** Le dessin reste dans l'annotateur OpenCV legacy, pas dans le
dashboard Streamlit (lecture seule). La validation visuelle est produite par
l'outil lui-même ; elle doit tout de même être confirmée par l'auteur sur la
vidéo source avant publication d'un résultat. Aucune coordonnée réelle n'est
fournie ni validée dans ce dépôt.

**Décision (D-44) :** dessin du trait intégré à l'annotateur de zones, avec
preuve image automatique ; aucun changement de schéma `zones.json`, du dashboard
lecture seule ni des fichiers non suivis préexistants. Détail : §1.36.

### 1.37 Configuration en écran unique : polygone, segment, sélection (2026-11-30)

**Objet.** Suite à la recommandation d'interface de l'auteur, les deux
annotations sont dessinées dans le **même écran** : la zone commerciale reste un
polygone et la façade de rayonnage devient un segment à deux extrémités. Le
dashboard Streamlit demeure lecture seule ; l'écran de configuration est
l'annotateur OpenCV `legacy/cctv_heatmap/core/zone_manager.py`.

**Outils.** Trois modes affichés dans la barre d'outils et activés au clavier :

| Touche | Outil | Action |
|---|---|---|
| `1` | Polygone | Cliquer pour poser les sommets, `N` pour valider la zone, `Z` pour annuler. |
| `2` | Ligne d'étagère | Deux clics posent les extrémités ; glisser pour les déplacer ; `N` enregistre après validation. |
| `3` | Sélection | Glisser une extrémité du trait ou un sommet de zone ; `Suppr`/`D` efface l'élément sélectionné. |

Un troisième clic sur le segment recommence un nouveau trait. `Suppr`/`D` sans
sélection supprime le trait, son JSON et sa preuve. `N` n'écrit que si la
géométrie est valide ; `Q` sauvegarde les zones et refuse silencieusement tout
trait dessiné mais non validé. Les coordonnées sont générées par les clics,
jamais saisies ; `line_id` et `d_ref` restent les seules saisies optionnelles.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/shelf_annotation.py` | `ShelfLineDraft` (pose, déplacement borné, suppression, validité live), `validate_drawing_points()`, `nearest_point_index()`, `delete_shelf_line_annotation()`. La sauvegarde réutilise ces contrôles puis `validate_shelf_line()` avec la preuve image. |
| `legacy/cctv_heatmap/core/zone_manager.py` | Annotateur unique avec barre d'outils, rendu simultané des polygones et du segment, glisser-déposer des extrémités et des sommets, suppression/redessin et état de validation affiché. |
| `legacy/cctv_heatmap/main.py` | Option `--annotation-image` : charge une image représentative. Sa résolution doit être identique à celle de la vidéo, sinon la configuration est refusée (espace de coordonnées unique). Le JSON validé continue d'être transmis au calcul de distance via `--shelf-line`. |

**Chaîne de preuve.** Deux clics → `ShelfLineDraft` → image de preuve composée
(zones + segment) → `validate_shelf_line(..., validated=True,
visual_evidence_ref=<image>)` → `shelf_line.json` → `load_shelf_line()` → calcul
de distance normalisée. Toute modification après validation marque le trait
comme périmé et exige un nouveau `N`. `zones.json` n'est jamais enrichi.

**Validation.** Tests headless étendus dans `tests/test_shelf_annotation.py` :
validité live, troisième clic, déplacement borné, sélection par rayon,
suppression idempotente du JSON et de la preuve, et persistance d'une extrémité
déplacée réutilisable par le module de distance. Suite complète et Ruff
consignés au moment du commit.

**Limites.** La validation affichée est géométrique et automatique ; elle ne
remplace pas la confirmation visuelle de l'auteur sur la vidéo source avant
publication d'un résultat. Aucune coordonnée réelle n'est fournie ni validée
dans ce dépôt. Le dashboard reste lecture seule et les fichiers non suivis
préexistants ne sont pas indexés.

**Décision (D-45) :** configuration unique des zones et du trait d'étagère avec
outils Polygone / Ligne / Sélection, déplacement et suppression des extrémités,
preuve image automatique et garde-fou de validation conservé. Détail : §1.37.

### 1.38 Segments de rayonnage multiples par zone (2026-11-30)

**Objet.** Une zone commerciale peut contenir plusieurs segments ; pour chaque
observation, la distance minimale au segment publiables de sa zone est calculée
et l'identifiant du segment retenu est enregistré. Audit VERY THOROUGH réalisé
avant modification sur les axes géométrie/pipeline et zones/streaming ; rapport
complet dans `docs/SEGMENTS_RAYONNAGE_AUDIT.md`.

**Séparation des validations (non négociable).** (A) Validation géométrique
automatique : coordonnées normalisées `0..1`, extrémités distinctes, résolution
cohérente — aucun score n'en découle seul. (B) Confirmation visuelle humaine :
note explicite et référence de preuve existante, révoquée automatiquement à tout
déplacement d'extrémité. Un segment n'est utilisé que si A **et** B sont vrais.
Sans segment publiable, bloc `PENDING`, aucun chiffre ni artefact.

**Livré.**

| Élément | Détail |
|---|---|
| `geometry/shelf_segments.py` | `ShelfSegmentGeometry` (masquage des coordonnées tant que `geometry_valid` est faux, `visual_confirmed` indépendant) et `ShelfSegmentSet` (résolution, zones, unicité des identifiants). |
| `geometry/validation.py` | `validate_shelf_segment_set()` et `load_shelf_segment_set()` : bornes `0..1`, résolution, preuve et note pour la confirmation. |
| `geometry/distance.py` | `_projection()` bornée, `project_to_normalized_segment()`, `compute_zone_shelf_distance_from_point()` : filtre `(layer, zone_id)`, minimum déterministe (départage lexicographique), normalisation par la diagonale, `d_ref` explicite. |
| `shelf_distance.py` | Cinq champs ajoutés **en fin de** `SHELF_DISTANCE_COLUMNS` : `shelf_nearest_id`, `shelf_segments_count`, `shelf_visual_confirmed`, `zone_layer`, `zone_id`. `measured_segments_block()` et `pending_block()` étendus. |
| `pipeline.py`, `cli.py` | `--shelf-segments`, `zone_lookup` issu des `Observation` existantes, bloc manifeste multi-segments. `--shelf-line` conservé mais mutuellement exclusif et non publiable (`shelf_visual_confirmed=False`). |
| `shelf_segment_annotation.py`, `zone_manager.py`, `main.py` | Outil 2 = segments indépendant du polygone, outil 3 = sélection de zone/segment, `N` ajoute, `C` confirme avec note, `Suppr` supprime, glisser déplace et invalide la confirmation, `H` masque/réaffiche la barre d'aide, barre HUD cliquable pour les cas où le focus clavier n'est pas capté. Rendu et preuve image communs. |
| `config/shelf_segments_example.json` | Exemple **fictif non publiable** : 634×360, 3 segments, `visual_confirmed=false`, `d_ref=null` ; chargement vérifié (0 publiable). |

**Chaîne de preuve.** Clics → coordonnées `0..1` → validation géométrique →
image `*_evidence.png` → confirmation humaine explicite avec note → segments
publiables → distance minimale par zone → `shelf_distance.parquet` + manifeste.
Aucune coordonnée n'a été déduite de l'image `Trait_distance.jpg` jointe : son
contenu n'est pas lisible par le modèle et aucune confirmation n'est déclarée.

**Validation.** T13 et T14 ajoutés, plus déterminisme, projections bornées,
normalisation, multi-zones/multicouche, non-régression DST/M3, batch et streaming.
Suite ciblée **13 + 6 passed** ; non-régression **44 passed** ; suite complète
**480 passed, 1 skipped** avec les 13 tests du pied cliqué (après correctifs du
chemin de preuve relatif, du chargement `zones.json` v2, du préchargement
`--preload-zones` non destructif, de la touche `H`, de la barre HUD cliquable
avec `DEL` et du `NaN` filtré dans le manifeste) ; Ruff et `py_compile` verts.
Rapport : `docs/SEGMENTS_RAYONNAGE_RAPPORT_TESTS.md`. Validations terrain
restantes : `docs/SEGMENTS_RAYONNAGE_VALIDATION_TERRAIN.md`.

**Solution B — pied réel cliqué (D-47).** La comparaison exploratoire du
2026-12-01 donne 10 accords / 5 désaccords / 0 ambigu sur 15 observations ; les
5 désaccords `S011`–`S015` sont classés `point_issue` (point machine sur
l'épaule, le buste, le haut du dos ou la tête, jamais aux pieds), avec
`geometry_plausible=not_evaluated`. Aucune modification de `Reyon_c` n'en est
déduite. Pour séparer point et géométrie, `src/shopsight/foot_point.py` fournit
`FootPointDraft`, le rendu, la persistance `foot_point_review.csv` et le
recalcul `recompute_foot_results()` ; `scripts/annotate_shelf_foot_points.py`
(clic gauche, panneau souris, `SAVE / SUIVANT`, `EFFACER`, `PIED NON VISIBLE`,
`PRECEDENT`, `QUITTER`) enregistre les clics, et
`scripts/recompute_shelf_foot_distances.py` produit `foot_point_results.csv` +
`foot_point_report.md` en pixels et diagonale, jamais en mètres. 18 tests
(`tests/test_foot_point.py`). L'interface encadre la personne cible en orange et
refuse un clic hors de son axe, pour éviter de valider le pied d'une autre
personne. Le panneau latéral est repliable avec `H` ou `MASQUER PANNEAU (H)` ;
un onglet étroit `AIDE` permet de le rouvrir sans masquer les clients.
**Validation au pied du 2026-12-03 (après reprise de `S013`)** : 4 clics
(`S011`, `S012`, `S014`, `S015`) sont acceptés par le garde-fou ; `S013` est
marqué `PIED NON VISIBLE`, sans coordonnées. Le recalcul donne `human_only` 4 et
`foot_not_visible` 1 : `Reyon_D` (humain) est le plus proche au pied pour
`S011`, `S012`, `S014` et `S015` (44,47 / 44,42 / 205,82 / 64,71 px), alors que
`Reyon_c` (machine) reste à 201,33 / 190,67 / 246,07 / 128,27 px. Ces 4 cas
confirment `point_issue`. `S013` reste non arbitré : aucun pied visible n'a pu
être cliqué sur cette frame, aucun chiffre n'est calculé. Aucun KPI terrain
n'est publié. Le premier essai non exploitable reste archivé sous
`*_attempt1_wrong_person.*`.

**Audit géométrique direct du 2026-12-03.** Le pack
`scripts/audit_shelf_segment_geometry.py` (5 frames, tolérance 14,58 px = 2 % de
la diagonale de 729 px) et le lecteur guidé
`scripts/review_shelf_segment_geometry.py` ont été exécutés sur les 6 segments.
L'auteur a confirmé visuellement `Reyon_c`, `Reyon_D`, `Reyon_B`, `Reyon_E`,
`Reyon_A1` et `Reyon_A2` sur la frame 26 ; `geometry_audit_decisions.csv` porte
6 décisions `confirmed` (relecteur SABIT Nacera, 03/12/2026). La géométrie de
`Reyon_c` est donc confirmée par audit direct, avec preuve datée
(`geometry_audit_confirmation.md`), sans modifier
`config/shelf_segments_reel.json`. 11 tests (`tests/test_geometry_audit.py`).
Les 10 accords de la comparaison exploratoire n'ont pas été vérifiés au pied :
aucun KPI terrain publiable n'est produit.

**Retrait de `Reyon_c` (2026-12-04, à la demande de l'auteur).** Le segment
`Reyon_c` a été retiré de `config/shelf_segments_reel.json` (fichier non suivi,
non indexé) ; la configuration active contient désormais 5 segments publiables.
La version antérieure à 6 segments est archivée dans
`runs/20261201T101244Z_becc10/human_validation/geometry_audit/shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json`.
Les preuves d'audit, `foot_point_results*.csv`, `shelf_kpi*` et les rapports
historiques ne sont pas réécrits : ils mentionnent encore `Reyon_c`. Un recalcul
historique doit passer explicitement `--segments <archive>`.

**Recalcul sur la configuration active (2026-12-04).**
`recompute_foot_results()` résout le segment machine dans la configuration
active, sinon dans une archive datée fournie explicitement ; la résolution est
tracée par `machine_segment_source` (`active`, `archived`, `unresolved`,
`not_evaluated`). Les candidats au pied restent **toujours** les segments
publiables actifs de la zone : l'archive fournit la zone et la géométrie de
référence du segment machine retiré pour la colonne diagnostique `d(machine)`,
mais jamais un candidat au segment le plus proche. Un segment introuvable
produit `machine_segment_unresolved` sans zone ni chiffre inventés ; le KPI
exclut aussi `no_publishable_segment`. Sur les
15 observations, le recalcul avec `--segments config/shelf_segments_reel.json`
et `--archived-segments <archive>` reproduit les mêmes comptes (`n=9`, `k=9`,
6 pieds non visibles) avec `archived` pour `S011`, `S012`, `S014`, `S015` ;
artefacts `foot_point_results_active_config.csv`,
`foot_point_report_active_config.md`, `shelf_kpi_active_config.csv` et
`shelf_kpi_active_config_report.md`. Le rejeu purement historique avec l'archive
comme configuration active reste identique aux résultats d'origine, à la colonne
de source près.

**Protocole KPI et calibration sol (2026-12-03).**
`docs/SEGMENTS_RAYONNAGE_KPI_TERRAIN.md` fige la métrique (accord au pied,
`n` / `k` / `p`, intervalle de Wilson 95 %, inclusions et exclusions
pré-enregistrées, biais de sélection explicite) et `scripts/compute_shelf_kpi.py`
(7 tests) produit le CSV par observation et le rapport. Le jeu de travail
`foot_point_review_all15_source.csv` réunit les 15 observations (10 accords,
5 désaccords) et `foot_point_review_all15.csv` précharge les 5 clics canoniques
sans modifier `review_sheet.csv`. `src/shopsight/geometry/ground_plane.py`
(8 tests) fournit le DLT image → plan sol, la distance planaire et le chargement
JSON strict, sans aucune valeur inventée : `distance_m` reste `null`.

**Gabarit de calibration sol (2026-12-04).**
`config/ground_plane_measurements_template.csv` prépare 6 lignes de calage
(`P1`–`P6`) et 1 ligne de contrôle (`C1`), toutes vides : aucune mesure n'est
préremplie. `scripts/convert_ground_plane_measurements.py` (12 tests) convertit
la fiche remplie en JSON compatible avec `load_ground_plane()`. Il refuse
en-tête incomplet, rôle inconnu, identifiant dupliqué, valeur manquante ou non
finie, frame incohérente, point hors image, moins de 4 points de calage, absence
de contrôle et points alignés ; il affiche l'erreur de contrôle maximale sans
fixer de tolérance. Sans mesures réelles, `distance_m` reste `null` et `v_D`
inchangé.

**Limites.** Aucun résultat terrain publiable : les 15 observations au pied sont
incomplètes (6 pieds non visibles) et `S013` reste non arbitré. Le KPI du
2026-12-04 est exploratoire (`n=9`, `k=9`, 6 exclusions) et ne vaut pas
performance terrain. Calibration mètres et injection dans `v_D` sont reportées :
le gabarit de saisie est prêt, mais aucune mesure réelle au mètre ruban n'est
disponible, donc `distance_m` reste `null`.
Le tracé des 6 segments a été confirmé le 2026-12-03 ; `Reyon_c` a ensuite été
retiré de la configuration active le 2026-12-04, avec archive datée, sans
réécriture des preuves. `zones.json`, `observations.parquet`, `v_D`, le dashboard
lecture seule, `README.md` et les autres fichiers non suivis préexistants sont
inchangés.

**Décision (D-46) :** multi-segments par zone, coordonnées normalisées, distance
minimale et identifiant du segment retenu, séparation stricte entre validation
géométrique et confirmation visuelle ; sensibilité DST/M3 et calibration mètres
reportées. Détail : §1.38.

### 1.39 Runner MOT17 reproductible — split verrouillé et pistes évaluables (2026-12-05)

**Objet.** Rendre une séquence MOT17 locale directement mesurable : lire
`img1/*.jpg`, appliquer le détecteur YOLO suivi de ByteTrack, écrire
`tracks.parquet` au schéma attendu par `scripts/evaluate_tracking.py`, puis
produire un manifeste qui identifie les entrées et le split utilisé.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/mot17_runner.py` | Chargement et validation du split, lecture de `seqinfo.ini`, découverte stricte des frames `1..seqLength`, empreinte SHA-256 des frames, exécution séquence par séquence, validation des boîtes et écriture `tracks.parquet` + `manifest.json`. |
| `scripts/run_mot17.py` | CLI `--sequence` / `--split`, `--model`, `--tracker`, `--conf`, `--iou`, `--imgsz`, `--max-frames`, `--dry-run` et `--confirm-test`. La confirmation et le split sont vérifiés avant toute création de dossier. |
| `config/mot17_split.json` | `dev` = `MOT17-02/04/05/09-FRCNN` ; `test` = `MOT17-10/11/13-FRCNN` ; `test_locked = true`. `MOT17-04-FRCNN` reste en `dev` car il a déjà servi au run exploratoire. |
| `tests/test_mot17_runner.py` | 19 tests : split, recouvrement, séquence inconnue, confirmation test, `seqinfo.ini`, frames manquantes, hash, configuration détecteur, exécution avec détecteur factice, manifeste, refus d'écrasement, `max_frames`, boîte invalide, CLI et validité du split réel. |
| `docs/MOT17_RUNNER.md` | Usage, arborescence, protocole dev/test, options, sorties, commande d'évaluation, reproductibilité et portée explicite. |
| `annotations/README.md` | Section MOT17 complétée : runner, arborescence `img1`, split et rappel que le run 04 est exploratoire. |

**Protocole.** Le réglage se fait uniquement sur `dev`. Une exécution `test` ou
`all` exige `--confirm-test` ; les métriques de test ne doivent pas guider les
choix. Le split est refusé s'il recouvre `dev` et `test`, contient une séquence
MOT17 inconnue ou une variante différente de `FRCNN`. Le manifeste porte
`evaluation_scope = "mot17_public_benchmark"`, le rôle `dev`/`test`, les
empreintes du modèle, du tracker, du split et de `tracks.parquet`.

**Run exploratoire déjà mesuré.** Le run
`runs/mot17_yolo11n_1280_conf025/` (ignoré par Git) porte sur
`MOT17-04-FRCNN` avec `yolo11n.pt`, `imgsz=1280`, `conf=0.25` et ByteTrack
épinglé. Il donne `HOTA ≈ 0,483`, `MOTA ≈ 0,479`, `IDF1 ≈ 0,574` et
`IDSW_rate ≈ 0,892` : les trois seuils MS3 ne sont pas atteints. Ce résultat est
**exploratoire et non publiable comme KPI produit** ; il ne mesure ni le
magasin, ni le Re-ID, ni un comptage client. Les autres séquences du split
exigent leurs images locales avant toute mesure.

**Validation.** 19 tests ciblés verts. Suite complète **547 passed, 1 skipped** ;
Ruff 0 erreur sur `src`, `scripts` et `tests` ; `git diff --check` propre. Aucun
téléchargement, aucun fichier de `datasets/` ou `runs/` indexé, `README.md` non
modifié, fichiers non suivis préexistants non indexés.

**Décision (D-48) :** runner MOT17 dédié et split dev/test verrouillé ; le run
04 reste une base de diagnostic `dev`, jamais la référence finale. Un score
MOT17 reste un benchmark public, sans revendication magasin, Re-ID ou KPI
client. Détail : `docs/MOT17_RUNNER.md` et `annotations/README.md`.

### 1.40 Vue Démonstration — overlay de tracking dans le dashboard (2026-12-05)

**Objet.** À la demande de l'auteur, ajouter la vidéo de tracking du run
ShopSight comme démonstration explicite dans le dashboard.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/dashboard/app.py` | Sixième onglet **Démonstration** : lit `artifacts.overlay` du manifeste, avec repli `overlay.mp4` du run ; un fichier absent ou vide produit un message explicite ; `st.video` n'est appelé que dans cette vue. |
| `src/shopsight/dashboard/overlay.py` | Détection du codec (`mp4v`/`FMP4` historique contre H.264, VP8/VP9, AV1) et conversion locale mise en cache pour les overlays non lisibles par les navigateurs ; les segments d'étagère déclarés par le run sont tracés pendant la conversion ; aucun fichier écrit dans `runs/`. |
| `src/shopsight/pipeline.py` | `_open_overlay_writer()` encode désormais l'overlay en H.264 (`avc1`) quand l'encodeur est disponible, avec repli `mp4v` ; l'artefact reste `overlay.mp4`. |
| Portée | Bandeau `same_clip` : vidéo de démonstration locale, résultats en distribution sur un seul clip, aucune performance produit, aucune preuve de généralisation, aucun identifiant de personne. |
| Tests | `tests/test_dashboard.py` : six vues déclarées, `overlay_path()` (manifeste, repli, absence, fichier vide), détection de codec, conversion d'un overlay MPEG-4 Part 2 et réutilisation du cache, source H.264 laissée intacte, présence de `st.video` uniquement dans la vue Démonstration ; `scripts/bench_dashboard.py` aligné sur six onglets. |
| Documentation | `README.md` et `PROJECT_MAP.md` mis à jour avec l'accord explicite de l'auteur. |

**Validation.** Tests ciblés dashboard et banc verts. `AppTest` sur le run
`20261205T135318Z_0eddb2` : aucune exception, six onglets, élément `video`
présent. Démonstration rejouée dans un navigateur Chromium local : l'overlay
hérité (`FMP4`) est converti en H.264 en 5,43 s (34,82 Mo, cache réutilisé en
0,02 s) ; l'élément `video` expose `videoWidth = 634`, `videoHeight = 360`,
`readyState = 4`, aucune erreur de décodage, et `currentTime` progresse de
0 à 2,51 s pendant la lecture. Suite complète : seul
`test_stage_timings_are_disjoint_and_reported` échoue au premier passage
(somme des chronos 0,346 s pour un mur 0,342 s) puis passe seul au second ; ce
test de timing n'est pas lié à cette vue. Ruff 0 erreur, `git diff --check`
propre.

**Limite opposable.** L'overlay montre les personnes de la vidéo source. Il ne
prouve ni la justesse du tracking, ni le Re-ID, ni un comptage client. D-38
reste valable pour `Trajectoires` : aucune frame n'y est réintroduite.

**Décision (D-49) :** ajout d'une vue Démonstration séparée, révisant
l'exclusion totale de l'overlay décidée en D-38. La vue est explicitement
non-KPI et conserve `same_clip` ; les cinq vues analytiques, leurs calculs et
les artefacts sont inchangés. L'overlay est servi en H.264 lisible par le
navigateur ; les artefacts hérités en MPEG-4 Part 2 sont convertis localement
dans un cache temporaire, sans réécriture du run.

### 1.41 Segments d'étagère tracés dans la vue Démonstration (2026-12-06)

**Objet.** À la demande de l'auteur, rendre visibles dans la vidéo de
démonstration les segments d'étagère (`Reyon_*`) utilisés par la distance
bbox-segment. Les boîtes et numéros de suivi étaient déjà présents ; ce sont les
segments qui manquaient à l'image.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/dashboard/app.py` | `declared_shelf_segments()` ne retient que les segments `geometry_valid` **et** `visual_confirmed` du manifeste (`shelf_line_distance.segments`), en coordonnées normalisées ; la vue Démonstration les passe à la conversion et affiche leurs identifiants. |
| `src/shopsight/dashboard/overlay.py` | `draw_shelf_segments()` trace chaque segment (liseré sombre + trait vert, extrémités, identifiant) sur les frames de la copie H.264 mise en cache ; la clé de cache inclut la géométrie et la version du rendu. Aucun fichier du run n'est modifié. |
| Portée | Le tracé ne recalcule aucune distance et ne crée aucun indicateur : il réaffiche la géométrie déjà déclarée par le run. Un run sans segments publiables reste affiché sans trait, avec le même avertissement `same_clip`. |
| Tests | `tests/test_dashboard.py` : tracé effectif d'un segment sur une vidéo synthétique, cache distinct avec et sans segments, filtrage des segments non confirmés ou incomplets. |
| Documentation | `README.md`, `PROJECT_MAP.md` et `docs/MS7_ACCEPTANCE.md` mis à jour. |

**Validation.** Un run de démonstration `20261206T121243Z_c262d4` (même clip) a
été régénéré le 2026-12-06 avec `--shelf-segments config/shelf_segments_reel.json`
(5 segments actifs) : `shelf_line_distance.status=MEASURED`,
`shelf_segments_count=5`, 13 036 observations zonées toutes valides et recalcul
indépendant sans écart sur 201 lignes. Dans Chromium, la copie H.264 servie trace
les 5 segments (100 % des points échantillonnés) et conserve les boîtes de suivi,
sans erreur console. Le run historique `20261201T101244Z_becc10` (6 segments dont
`Reyon_c`) reste lisible avec ses six traits. Le run de référence
`20261205T135318Z_0eddb2` ne déclare aucune géométrie d'étagère : sa vidéo reste
donc sans segments, conformément à ce que le run a réellement mesuré.

**Décision (D-50) :** le tracé des segments est une **couche de présentation**
de la vue Démonstration, pas un recalcul. Seuls les segments publiables du
manifeste sont dessinés, dans le cache temporaire, et jamais dans `runs/`.

### 1.42 Lecture navigateur fiabilisée : MP4 H.264 faststart (2026-12-07)

**Objet.** La vidéo de démonstration pouvait afficher `00:00` puis ouvrir une
fenêtre de téléchargement sur les navigateurs qui n'exploitent pas les requêtes
`Range` (Safari notamment), parce que la copie lisible produite par OpenCV était
soit un WebM (non universel), soit un MP4 dont l'atome `moov` suivait `mdat`.

**Livré.**

| Élément | Détail |
|---|---|
| `src/shopsight/dashboard/overlay.py` | Remux MP4 **faststart** (`moov` avant `mdat`) avec correction des tables `stco`/`co64`, sans réencodage ni modification de la source. Conversion H.264 via FFmpeg lorsque disponible (`SHOPSIGHT_FFMPEG`, `PATH`, installations Conda locales), sinon encodeurs d'OpenCV puis repli WebM. FFmpeg reçoit les frames BGR brutes (segments déjà tracés) et écrit un MP4 `+faststart`. |
| `src/shopsight/dashboard/app.py` | `st.video(..., format=...)` déclare le MIME réel (`video/mp4` ou `video/webm`) pour éviter le téléchargement forcé. |
| Cache | La clé inclut la version du conteneur (`ffmpeg-faststart-v1`) ; les copies restent dans le dossier temporaire, hors `runs/`. |
| Tests | Conversion d'un overlay MP4v en MP4 H.264 faststart, préférence FFmpeg, remux sans réencodage, conservation exacte des frames décodées, tracé des segments. |

**Validation.** Sur le run `20261206T121243Z_c262d4` (5 segments), la copie
`overlay-21b9fcb7cca3995d-h264.mp4` (30,9 Mo) est en H.264 faststart ; dans
Chromium, `duration=97,991 s` est connue dès `loadedmetadata` et la lecture
démarre sans téléchargement. Le point de media Streamlit répond `206 Partial
Content`, `Content-Type: video/mp4`, `Accept-Ranges: bytes`.

**Décision (D-51) :** une copie de démonstration doit être un **MP4 H.264
faststart** quand un encodeur H.264 est disponible. Le WebM ne reste qu'un
repli explicite ; le dashboard ne modifie toujours aucun artefact du run.

---

## 2. [SYSTEM_FLOW]

### 2.1 Flux de données (cible vérifiable)

```text
CCTV MP4
  │
  ├─[1] ingest/probe ──> métadonnées vidéo + hash SHA-256 + manifeste
  │
  ├─[2] YOLO11 (person class) ──> détections par frame
  │
  ├─[3] ByteTrack (Ultralytics) ──> tracks.parquet
  │                                   │
  │                                   ├─ crops temporaires (non persistés)
  │                                   ├─ descripteurs HSV 1 152 dims (MS5)
  │                                   ▼
  │                              reid.py + linkage.py
  │                                   │
  │                                   ├─ reid.parquet, links.parquet
  │                                   ▼
  │                              visits.parquet
  │
  ├─[4] zones.json ──> jointure spatiale (functional + commercial)
  │                       │
  │                       ▼
  │                  events.parquet (dwell, entrées/sorties, revisites)
  │
  ├─[5] indicators.py ──> zone_metrics.parquet, flow_matrix.parquet, heatmap.npz
  │
  ├─[5b] shelf_line.json valide (preuve visuelle) ──> shelf_distance.parquet (pied -> segment, pixels)
  │
  ├─[6] fusion/m3.py ──> engagement.parquet + observations.parquet (24 colonnes, score pondéré vs DST)
  │
  └─[7] dashboard/ (Streamlit, lecture seule) ──> GUI : data.py (chargement/filtres) + app.py (6 vues, dont Démonstration)
```

Invariants :
- Aucun artefact n'est écrit hors de `runs/{run_id}/`.
- Chaque artefact est accompagné d'un `manifest.json` (versions, hashes, paramètres).
- Le pipeline est **idempotent** : même entrée + même config ⇒ mêmes artefacts (overlay et journal exclus du hash, timestamps non déterministes).
- Le dashboard ne déclenche jamais le pipeline ; il lit uniquement des artefacts validés.
- Le dashboard ne lit ni vidéo source, ni crop, ni descripteur biométrique ; une colonne PII détectée interrompt l'affichage (MS7).

### 2.2 Parcours utilisateur GUI (cible vérifiable)

1. L'analyste lance `& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py` ; l'interface s'ouvre sur `127.0.0.1:8501`.
2. Il filtre d'abord par `video_id` (un groupe de runs partageant la même vidéo), puis sélectionne le run.
3. **Vue Synthèse** : compteurs du run, taux d'engagement, résumé M3 (observations, accord, partiel, désaccord), caractéristiques de la vidéo, temps par étape, bloc qualité/limites/traçabilité.
4. **Vue Démonstration** : overlay `overlay.mp4` du run courant (repli explicite si absent), avertissement `same_clip` et rappel que les numéros sont des identifiants de suivi, pas des personnes identifiées.
5. **Vue Zones** : filtres couche/catégorie/zone, tableau des indicateurs, temps de séjour cumulé, taux de présence, transitions entre zones.
6. **Vue Heatmap** : matrice brute interactive + rendu gaussien PNG, nombre de points de pied et de cellules non nulles. Aucune frame vidéo.
7. **Vue Trajectoires** : filtres couche/zone, affichage limité à 30 tracks, coordonnées en pixels, liste des visites reconstituées en repli.
8. **Vue Preuves M3** : filtres couche/catégorie/zone/décision/accord, compteurs d'accord, table détaillée, nuage score pondéré vs `Bel(E)`, agrégation par zone.
9. Toute vue affiche un état vide explicite si l'artefact est absent ou illisible ; aucune vue ne crashe. Les avertissements `same_clip` et « engagement observé ≠ intention d'achat » sont visibles. Hors la vue Démonstration, aucune image brute de personne ni colonne PII n'est affichée.

### 2.3 Sémantique des indicateurs (à figer avant MS4)

| Indicateur | Définition | Limite explicite |
|---|---|---|
| `footfall` | Nombre de visites reconstruites contenant au moins une entrée dans la zone fonctionnelle `entrance`. | Ne mesure pas des personnes uniques au sens biométrique. |
| `visit` | Séquence de tracklets reliés par Re-ID + contraintes temporelles/spatiales ; à défaut, un track brut = une visite. | La liaison peut être incomplète ; le taux de liaison est affiché. |
| `dwell` | Durée entre entrée et sortie confirmées d'une zone, avec hystérésis. | Pas de conversion en mètres ; coordonnées image. |
| `revisit` | Nombre de segments distincts d'une même visite dans une même zone, moins 1. | Dépend de la qualité du tracking/linkage. |
| `engagement` | Preuve observée de présence soutenue dans une zone commerciale (M3). | **Pas une intention d'achat.** |
| `interaction potentielle` | Engagement au-dessus du seuil, dans une zone commerciale. | Pas de détection de produit saisi, pas de panier. |
| `heatmap` | Histogramme 2D des points de pied, normalisé par durée et surface de zone. | Espace image, pas plan métrique. |

---

## 3. [ARCHITECTURE]

### 3.1 Principe directeur

**Simplicity First.** Un seul processus batch, des artefacts fichiers, un dashboard lecture seule. Pas de couche d'abstraction générique, pas de repository pattern, pas de plugin system, pas d'interface anticipée. Le noyau partagé est limité à trois responsabilités réellement récurrentes : configuration/validation, journalisation asynchrone, I/O d'artefacts.

### 3.2 Arborescence cible

```text
PFE_STRARTUP_RETAIL2027/
├─ pyproject.toml                 # paquet + config ruff/pytest
├─ requirements.txt               # versions epinglees (D-12)
├─ requirements.lock.txt          # pip freeze du venv livre
├─ conda-explicit.txt             # conda list --explicit du venv livre
├─ .condarc                       # pkgs/envs sur D:
├─ PROJECT_MAP.md
├─ README.md
├─ docs/MS7_ACCEPTANCE.md          # checklist manuelle du dashboard (observations 2026-11-20, signature PENDING)
├─ annotations/                    # gabarits vides + protocole (D-37)
├─ .gitignore
├─ cctv_heatmap.rar               # archive d'origine (intacte)
├─ config/
│  ├─ zones.json                  # 3 zones fonctionnelles + 3 commerciales, 634x360
│  ├─ zones_V02.json              # memes zones, x mis a l'echelle 640/634 pour V02 (D-35)
│  └─ bytetrack.yaml              # track_buffer 26 frames (2 s a 13,09 fps)
├─ models/
│  ├─ best.pt                     # modele fine-tune (principal)
│  └─ yolo11n.pt                  # poids COCO (repli)
├─ legacy/cctv_heatmap/           # prototype d'origine, corrige ciblement (D-25 §1.18, D-26 §1.19)
├─ runs/<run_id>/                 # artefacts generes (non versionnes)
├─ scripts/
│  ├─ evaluate.py                 # E1-E5 (coherence, ablation, comparaison)
│  ├─ evaluate_tracking.py        # MS3 : CLEAR-MOT/IDF1, PENDING sans GT, repro ±1 %
│  ├─ audit_spatial.py            # MS4 : invariants spatiaux + controle manuel 5 min
│  ├─ evaluate_reid.py            # MS5 : paires annotees, PENDING sans paires
│  ├─ evaluate_m3.py              # MS6 : invariants M3, accord, AUC/Brier conditionnels
│  ├─ bench_dashboard.py          # MS7 : tuilage 1 h, AppTest, verdict < 2 s
│  ├─ prepare_dataset.py          # LabelMe -> YOLO
│  └─ build_video_split.py        # split par video (train V01+V02 / val V01 / test V03)
├─ src/shopsight/
│  ├─ __init__.py                 # version du paquet
│  ├─ __main__.py                 # python -m shopsight
│  ├─ config.py                   # Pydantic : Detector, Fusion, Reid, PipelineConfig
│  ├─ zones.py                    # Zone/ZoneSet, double couche, hysteresis, sha256
│  ├─ video.py                    # probe, iter_frames, sha256
│  ├─ logging_setup.py            # JSONL asynchrone (QueueHandler + QueueListener)
│  ├─ artifacts.py                # JSON/Parquet/CSV, hashes, versions
│  ├─ spatial/
│  │  ├─ __init__.py               # contrat public : Observation, segments, flux, distance
│  │  ├─ zones.py                  # affectation point -> zone, hysteresis geo + temporelle
│  │  ├─ indicators.py             # segments, revisites, dwell, flux, evenements, evidences
│  │  └─ distance.py               # chemin par track : pixels, metres si --ppm
│  ├─ coverage.py                 # polygone de couverture camera, validation, masque
│  ├─ heatmap.py                  # accumulateur de points de pied + rendu + couverture
│  ├─ fusion/
│  │  ├─ __init__.py               # contrat public : masses, decisions, accord
│  │  └─ m3.py                     # score pondere + Dempster-Shafer + u_max
│  ├─ perception/
│  │  ├─ __init__.py               # contrat public : Detection, PersonDetector
│  │  ├─ detector.py               # YOLO11 + ByteTrack, resolution des poids
│  │  ├─ tracker.py                # config ByteTrack, validation, SHA-256
│  │  ├─ reid.py                   # descripteur HSV 1 152 dims, qualite des crops
│  │  └─ linkage.py                # tracklets, portes, matching glouton, visites
│  ├─ tracking_metrics.py          # CLEAR-MOT + IDF1 (sans GT = PENDING)
│  ├─ reid_metrics.py              # Rank-1, mAP, precision/rappel (sans paires = PENDING)
│  ├─ m3_metrics.py                # invariants M3, accord, AUC/Brier conditionnels
│  ├─ pipeline.py                 # orchestration bout en bout + manifeste
│  ├─ cli.py                      # run, validate-zones, bench-logging
│  └─ dashboard/
│     ├─ app.py                   # Streamlit, 6 vues dont Démonstration, lecture seule
│     ├─ overlay.py               # lecture navigateur : codec, conversion H.264 en cache
│     └─ data.py                  # MS7 : chargement, filtres, repli M3, garde PII
└─ tests/
   ├─ conftest.py
   ├─ test_config.py
   ├─ test_zones.py
   ├─ test_video.py
   ├─ test_spatial.py
   ├─ test_audit_spatial.py        # invariants et controle manuel MS4
   ├─ test_coverage.py             # polygone de couverture, validation, masque
   ├─ test_distance.py             # pixels toujours, metres seulement si calibre
   ├─ test_heatmap.py
   ├─ test_fusion.py
   ├─ test_m3_metrics.py          # invariants M3, accord, calibration PENDING
   ├─ test_evaluate_m3.py         # CLI PASS/FAIL/ERROR et labels conditionnels
   ├─ test_artifacts.py
   ├─ test_logging_setup.py
   ├─ test_perception.py
   ├─ test_tracker_config.py       # config ByteTrack epinglee
   ├─ test_tracking_metrics.py     # CLEAR-MOT/IDF1 sur cas synthetiques
   ├─ test_evaluate_tracking.py    # PENDING, mesure, reproductibilite
   ├─ test_reid.py                 # descripteur HSV, qualite, normalisation
   ├─ test_linkage.py              # portes temporelles, glouton, invariants de visite
   ├─ test_reid_metrics.py         # Rank-1/mAP, porte precision/rappel, PENDING
   ├─ test_evaluate_reid.py        # CLI PENDING/PASS/FAIL/ERROR
   ├─ test_dashboard.py            # MS7 : chargement, filtres, PII, etats vides
   ├─ test_bench_dashboard.py      # MS7 : tuilage 1 h, verdict, rapport
   └─ test_pipeline.py            # integration avec detecteur simule
```

Règles anti-fragmentation :
- Un fichier = une capacité métier cohérente ; pas de fichier de 20 lignes par fonction.
- Pas de `utils.py` fourre-tout, pas de couche d'abstraction sans seconde implémentation.
- Le legacy n'est jamais importé par le produit : il sert de baseline et de référence de comparaison.

### 3.3 Contrats de données

#### `zones.json`

```json
{
  "schema_version": "1.0",
  "store_id": "store_001",
  "camera_id": "cam_01",
  "image_width": 1920,
  "image_height": 1080,
  "reference_frame": "data/raw/cam_01_frame_000000.jpg",
  "zones": [
    {
      "id": "entrance_main",
      "name": "Entrée principale",
      "layer": "functional",
      "category": "entrance",
      "polygon": [[120, 800], [420, 800], [420, 1040], [120, 1040]],
      "priority": 10
    },
    {
      "id": "aisle_beverages",
      "name": "Rayon boissons",
      "layer": "commercial",
      "category": "aisle",
      "polygon": [[800, 300], [1200, 300], [1200, 700], [800, 700]],
      "priority": 5
    }
  ]
}
```

Contraintes validées par Pydantic :
- `schema_version == "1.0"`, IDs uniques, noms non vides.
- `layer ∈ {functional, commercial}` ; taxonomies fermées :
  - fonctionnelle : `entrance`, `circulation`, `checkout`, `exit`, `other` ;
  - commerciale : `aisle`, `promotion`, `product`, `display`, `other`.
- Polygone : 3 à 32 sommets, coordonnées dans `[0, width] × [0, height]`, aire > 0.
- Une couche est **non chevauchante** ; en cas de chevauchement résiduel, la zone de plus forte `priority` gagne, puis la plus petite aire (déterminisme).
- Un point de pied peut appartenir à exactement une zone fonctionnelle et une zone commerciale.

#### `tracks.parquet`

| Colonne | Type | Sens |
|---|---|---|
| `video_id` | string | Identifiant de session. |
| `track_uid` | string | `{video_id}:{track_id}`. |
| `frame_id` | int32 | Index de frame. |
| `ts_ms` | int64 | Timestamp vidéo. |
| `x1,y1,x2,y2` | float32 | BBox image. |
| `conf` | float32 | Confiance détection. |
| `foot_x,foot_y` | float32 | Point de pied `(cx, y2)`. |
| `class_id` | int16 | 0 = person. |

#### `events.parquet`

`event_id`, `track_uid`, `zone_id`, `layer`, `category`, `enter_ts_ms`, `exit_ts_ms`, `dwell_ms`, `exit_reason ∈ {left, video_end, lost}`, `detection_coverage`, `mean_conf`.

#### `reid.parquet` (MS5)

`track_id`, `camera_id`, `backend` (`hsv_histogram`), `descriptor_dims` (1 152), `n_crops` (crops retenus par les portes de qualité), `descriptor` (liste L2-normalisée). Un track sans crop valide n'a pas de ligne : il reste non liable, jamais complété artificiellement.

#### `links.parquet` (MS5)

`link_id`, `camera_id`, `from_track`, `to_track`, `score`, `similarity`, `gap_frames`, `gap_s`, `distance_px`, `distance_norm`, `time_score`, `space_score`, `from_zone_id`, `from_zone_name`, `to_zone_id`, `to_zone_name`, `method` (`reid_gates`). Chaque arête acceptée va strictement du passé vers le futur ; `OUTSIDE` désigne l'absence de zone.

#### `visits.parquet` (MS5)

`visit_id`, `camera_id`, `track_uids` (liste ordonnée), `n_tracklets`, `n_observations`, `start_frame`, `end_frame`, `start_ts`, `end_ts`, `start_ts_ms`, `end_ts_ms`, `zone_sequence`, `revisit_count`, `link_confidence` (score minimal de la chaîne, `null` si un seul tracklet), `link_method ∈ {raw, reid_gates}`. `revisit_count = len(zone_sequence) − len(set(zone_sequence))`. Couverture complète des tracklets, aucun chevauchement temporel.

#### `observations.parquet` (M3)

Une ligne par couple `(couche, zone, track)` — **24 colonnes** :

- identité et rattachement : `observation_id` (`layer:zone_id:track_uid`, stable), `layer`, `zone_id`, `zone_name`, `track_uid`, `visit_id` (visite MS5 contenant le tracklet) ;
- indices observés : `n_visits`, `revisits`, `dwell_s`, `mean_dist_norm`, `v_T`, `v_D`, `v_V` ;
- lecture additive : `weighted_score`, `weighted_decision ∈ {E, not_E, undecided}` ;
- lecture DST : `m_e`, `m_n`, `m_u`, `dst_belief`, `dst_plausibility`, `dst_uncertainty`, `dst_conflict`, `decision ∈ {E, not_E, undecided}` ;
- comparaison : `agreement ∈ {agree, partial, disagree}` (`partial` = une seule lecture indécise).

`engagement.parquet` reste écrit avec les libellés longs (`engaged`, `not_engaged`, `undecided`) pour la compatibilité du dashboard et de l'ablation E5 ; `observations.parquet` est le contrat M3 canonique et porte les codes compacts imposés ci-dessus.

#### Artefacts agrégés

- `zone_metrics.parquet` : par zone et par couche, toutes les pistes incluses ; les compteurs correspondent aux observations du run (D-40).
- `flow_matrix.parquet` : transitions `from_zone → to_zone`.
- `heatmap.npz` : matrice, extent, frame de référence.
- `metrics.json` : footfall, visites, fragmentation, taux de liaison, taux d'indécision M3.
- `manifest.json` : versions, hashes, config, hôte, compteurs, warnings.

#### Contrat du dashboard (MS7)

Le dashboard est **strictement en lecture seule** : il ne lance ni détection, ni tracking, ni fusion, et n'écrit aucun artefact.

- Entrées : `manifest.json`, `tracks.parquet`, `segments.parquet`, `zone_metrics.parquet`, `flow_matrix.parquet`, `events.parquet`, `engagement.parquet`, `observations.parquet`, `visits.parquet`, `zone_engagement.csv`, `transitions.csv`, `heatmap.npz` (optionnel), `heatmap.png` (optionnel). Aucune table de classification de personne (D-40).
- `observations.parquet` est la source M3 prioritaire ; sans lui, `engagement.parquet` est relu et les codes/décisions/accords sont recalculés avec les **mêmes** fonctions que le pipeline (`weighted_decision`, `short_decision`, `agreement`). Aucune décision n'est inventée.
- Un artefact absent ou illisible produit un message explicite et une vue dégradée ; aucune exception ne remonte à l'utilisateur.
- Le dashboard ne lit **aucune** vidéo, aucun crop, aucun visage et aucun descripteur biométrique. Il ne manipule que des tables agrégées et la matrice de points de pied. Une colonne dont le nom contient `face`, `crop`, `image`, `biometric`, `embedding` ou `person_patch` interrompt l'affichage et est signalée.
- Toute vue rappelle que l'engagement est **observé** et que les chiffres ne mesurent pas une intention d'achat.

### 3.4 M3 — spécification implémentée (D-07)

**Cible :** pour chaque couple `(track_id, zone_id)`, estimer la croyance que l'observation soutient un **engagement réel dans la zone** (`E`) plutôt qu'une simple traversée ou une observation erronée (`N = ¬E`). Ce n'est pas une intention d'achat.

**Trois évidences seulement**, car ce sont les seules observables sans annotation d'interaction produit (la source `I` du legacy est abandonnée) :

| Évidence | Définition | Paramètre |
|---|---|---|
| `v_T` | `t / (t + τ)` (saturation du temps de séjour) | `τ = 10 s` |
| `v_D` | `exp(-k · d_norm)`, `d_norm` = distance au centre / rayon de zone | `k = 1,5` |
| `v_V` | `1 - exp(-revisites)` (visites répétées dans la même zone) | — |

**Calibration de `τ` (mesurée, pas arbitraire) :** sur le run complet, les séjours par segment ont une médiane de 3,9 s, un p75 de 11,4 s et un p90 de 23,7 s. `τ` est la demi-saturation (`v_T = 0,5` à `t = τ`) : `τ = 10 s` place le point neutre entre le passage (médiane) et l'arrêt (p75). L'ancienne valeur `τ = 30 s`, héritée d'une hypothèse de visite longue, rendait `v_T < 0,5` pour plus de 95 % des visites et neutralisait la source `T` sur un clip de 98 s.

**`V` est une source unilatérale :** une revisite soutient `E`, mais l'absence de revisite ne prouve pas `N` (un client peut s'arrêter longuement une seule fois). Quand `revisites = 0`, la source `V` reçoit une masse vide `m(Θ) = 1` (`r_V = 0`) au lieu d'une masse `m(N)`. C'est le traitement standard de l'évidence manquante en DST.

**Score pondéré** (référence linéaire, sert de ranking) :

```text
S = (0,50·v_T + 0,30·v_D + 0,20·v_V) / (0,50 + 0,30 + 0,20)
```

**DST :** cadre `Θ = {E, N}`, masses `m(E)=r·v`, `m(N)=r·(1-v)`, `m(Θ)=1-r`, avec `r = {T: 0,85, D: 0,75, V: 0,70}`. Combinaison de Dempster sur les trois sources :

```text
K     = Σ_{B∩C=∅} m_1(B)·m_2(C)
m(A)  = (1 / (1 - K)) · Σ_{B∩C=A} m_1(B)·m_2(C)
```

Sorties : `Bel(E) = m(E)`, `Pl(E) = Bel(E) + m(Θ)`, `U = m(Θ)`, `K`. Si `K = 1`, la combinaison est indéterminée : on retourne l'ignorance totale et le run continue (pas de crash).

**Décision tri-état** : `engaged` si `Bel(E) ≥ 0,50` **et** `Bel(E) - Bel(N) ≥ 0,10` ; `not_engaged` si le symétrique est vrai ; sinon `undecided`. L'incertitude est exposée, pas masquée. Le score pondéré est décidé par la **même règle** appliquée à `S` et `1-S` (`weighted_decision`), ce qui rend l'ablation E5 reproductible avec une implémentation unique.

**Garde d'indétermination `u_max = 0,50`** : si `U > u_max`, aucune décision ferme n'est produite (`undecided`), même si `Bel(E)` dépasse le seuil. Sur le clip complet, `U` plafonne à **0,0689** : la garde ne change **aucune** décision, elle interdit seulement une conclusion téméraire sur un futur clip plus incertain.

**Accord et calibration :** `agreement` compare les deux décisions (`agree`, `partial` si une seule est indécise, `disagree` sinon). Sur le clip complet : 196 `agree`, 22 `partial`, 2 `disagree` (taux 0,8909). Sans étiquettes `observation_id,label`, AUC et Brier ne sont **pas** calculés et la calibration reste `PENDING` ; MS6 ne définit aucune porte de qualité sur ces mesures.

**Agrégation de zone :** le produit expose `engagement_rate = n_engaged / (n_engaged + n_not_engaged)` (visites indécises exclues du dénominateur). Une étiquette binaire majoritaire est conservée à titre indicatif, mais le taux est le KPI : sur le run complet, `caisse` = 42,6 %, `centre` = 28,6 %, `entrée` = 11,1 %, ce qui discrimine correctement les zones. Le score pondéré et la décision DST sont comparés dans l'ablation E5.

**Ce que M3 ne prétend pas :** mesurer une intention d'achat, une émotion ou une interaction produit. Toute formulation en ce sens est exclue de la soutenance.

### 3.5 Re-ID et linkage post-hoc — extension livrée, **pas une identité v1**

Le protocole ci-dessous est **implémenté** (MS5, §1.15). Il reste une **extension documentée** : aucune paire annotée n'existe, donc aucune métrique Re-ID n'est revendiquée, et le produit ne compte jamais des « visiteurs uniques ».

- **Descripteur :** histogramme HSV déterministe sur 3 bandes horizontales, 1 152 dimensions, L2-normalisé ; aucun poids téléchargé, aucune reconnaissance faciale, aucun stockage de crops.
- **Qualité des crops :** rejet des bbox < 32 px de large ou conf < 0,5 ; seuls les descripteurs agrégés par track sont écrits.
- **Paires candidates :** même caméra, gap temporel `[0,5 s, 600 s]`, porte spatiale (distance normalisée ≤ 0,5), similarité cosinus ≥ 0,75.
- **Sélection :** matching glouton par score décroissant ; un successeur et un prédécesseur au plus, aucun cycle, aucun chevauchement temporel.
- **Évaluation :** Rank-1 / mAP / précision / rappel via `scripts/evaluate_reid.py` sur un CSV `track_a,track_b,label` (≥ 100 paires, deux classes) ; sans paires, `PENDING` et `metrics = null`. **Cross-camera = `PENDING`**, hors périmètre v1.
- **Limite :** aucune conclusion d'identité ; le linkage reconstruit des séquences de visite, pas des personnes. `link_rate` mesure la fragmentation reconstituée, pas une précision.

**Conséquence immédiate :** le compteur du produit s'appelle `n_tracks`, jamais « visiteurs uniques ».

### 3.6 Journalisation asynchrone et sécurité (Protocole IV)
- `QueueHandler` + `QueueListener` ; l'appelant ne fait qu'un `put_nowait`.
- `TimedRotatingFileHandler` JSONL, rotation quotidienne, `backupCount=14`, 10 Mo max par fichier.
- Niveaux : `DEBUG`, `INFO`, `WARNING`, `ERROR` uniquement. Pas de niveau custom, pas de log par frame.
- Champs : `ts` UTC ISO-8601, `level`, `event`, `run_id`, `video_id`, `track_uid`, `zone_id`, `duration_ms`, `error_type`, `path` relatif.
- File bornée (`maxsize=10_000`) : en cas de saturation, incrémenter un compteur `dropped` et émettre un unique `WARNING` ; ne jamais bloquer le pipeline.
- Événements de sécurité : `zones.invalid`, `path.escape`, `video.codec_error`, `artifact.hash_mismatch`, `dashboard.non_loopback_bind`, `dependency.import_error`.
- Interdits dans les logs : frames, crops, embeddings, noms, visages, données démographiques, secrets.
- Benchmark de sortie MS0 : `p95 enqueue < 1 ms`, `dropped = 0` sur 10 000 événements, impact FPS < 2 %.
- Dashboard : bind `127.0.0.1` par défaut ; pas d'authentification (hors périmètre, documenté) ; aucune exposition réseau.

### 3.7 Stratégie de reprise du prototype (à approuver)

Trois options, à trancher avant MS0 :

| Option | Principe | Avantage | Risque |
|---|---|---|---|
| **A — Strangler (recommandée)** | Nouveau paquet `src/shopsight/` offline ; le prototype est conservé intact sous `legacy/cctv_heatmap/` et sert de baseline ; les modules utiles sont portés un par un. | Aucune régression de démo ; refonte progressive ; comparaison baseline vs cible. | Duplication temporaire contrôlée. |
| B — Refactor en place | Réécriture des modules dans `cctv_heatmap/`, suppression progressive de l'online. | Pas de duplication. | Mélange legacy/cible, tests impossibles à isoler, régressions silencieuses. |
| C — Réécriture complète | Nouveau projet, prototype jeté. | Architecture propre immédiate. | Perte de la seule démo fonctionnelle ; risque de planning élevé. |

**Option A — mapping de reprise :**

| Source legacy | Cible | Action |
|---|---|---|
| `core/detector.py` | `perception/detector.py` | Porter, ajouter device/imgsz explicites et filtre `person`. |
| `core/heatmap.py` | `spatial/heatmap.py` | Porter, séparer matrice brute et rendu, export `.npz`. |
| `core/zone_manager.py` (annotateur) | `scripts/annotate_zones.py` | Conserver l'outil interactif, migrer vers le schéma dual. |
| `zone_manager.Zone` | `core/config.py:Zone` | Remplacer par Pydantic + couche/catégorie/priorité. |
| `metrics_DST.py` (BPA/Dempster) | `fusion/m3.py` | Extraire les fonctions pures, ajouter Bel/Pl/U/K et décision. |
| `metrics_DST.MetricsEngine` | `spatial/indicators.py` | Remplacer par un moteur event-based offline. |
| `reid.py` + `tracklet_linking.py` | `perception/reid.py` + `linkage.py` | Remplacer par embeddings ResNet50 + linkage post-hoc auditable. |
| `utils/dashboard_streamlit.py` | `dashboard.py` | Remplacer par lecture d'artefacts, 6 vues dont Démonstration. |
| `kalman_filter.py`, `lrp_explainability.py`, `app.py` | — | Ne pas porter ; conserver dans `legacy/` pour traçabilité. |

**Règle :** aucun fichier legacy n'est supprimé ou écrasé avant validation de la baseline MS0 et accord explicite. Le prototype doit d'abord être exécuté tel quel sur `HD_CCTV.mp4`, avec ses métriques consignées.

---

## 4. [MILESTONES] — objectifs vérifiables

> **⚠ Reclassé le 2026-11-04 : MS0–MS8 est la feuille de route POST-SOUTENANCE.** Le sprint de soutenance (§0) est le seul plan actif. Aucun jalon ci-dessous n'est une promesse pour le 2026-11-08.

> Les dates seront ancrées après communication de la date de soutenance et de la capacité hebdomadaire. Les durées sont des estimations de travail effectif (1 développeur, environnement déjà opérationnel).

**Séquence imposée :** MS0 → MS1 → MS2 → MS3 → MS4 → MS5 → MS6 → MS7 → MS8. Un milestone ne démarre pas si la porte binaire du précédent n'est pas franchie ; un échec de porte se traduit par un statut `PENDING` documenté, jamais par une métrique inventée.

| MS | Dépend de | Effort indicatif | Porte binaire (résumé) | Dépendance externe |
|---|---|---:|---|---|
| MS0 | — | 3–4 j | versions exactes importées, `pytest`/`ruff` verts, p95 enqueue < 1 ms, baseline legacy exécutée | autorisation Python 3.13 |
| MS1 | MS0 | 3–4 j | 100 % fixtures invalides rejetées, overlay signé, hashes présents | `zones.json` ou validation du schéma |
| MS2 | MS1 | 6–10 j | mAP50 ≥ 0.80, recall ≥ 0.75 sur hold-out, ≥ 1,5 FPS CPU | vidéos + annotations à produire + Colab |
| MS3 | MS2 | 4–6 j | IDF1 ≥ 0.65, MOTA ≥ 0.60, IDSW ≤ 15 %, runs reproductibles ±1 % | ground truth MOT à annoter |
| MS4 | MS3 | 5–7 j | tests synthétiques verts, sommes dwell cohérentes, écart manuel ≤ 5 % | vidéo de 5 min exploitable |
| MS5 | MS3, MS4 | 6–9 j | ≥ 100 paires ou `PENDING`, précision ≥ 0.90 @ rappel ≥ 0.60, zéro cycle | paires same-camera à annoter |
| MS6 | MS4, MS5 | 4–6 j | Bel/Pl/U/K finis ∈ [0,1], tests DST verts, rapport d'accord | spec M3 approuvée |
| MS7 | MS4, MS5, MS6 | 5–7 j | 5 vues analytiques < 2 s à cache chaud, vue Démonstration, états vides, checklist signée | artefacts complets |
| MS8 | tous | 3–4 j | pipeline 1 h sans OOM, démo 10 min rejouable, checklist sécurité | machine de démo |

**Total indicatif : 39–57 jours de travail effectif**, hors annotation manuelle et hors entraînement cloud. Ce total n'inclut ni les délais d'accès aux données ni les allers-retours de validation.

### MS0 — Environnement reproductible, baseline legacy et journalisation
**Objectif :** disposer d'un environnement Python 3.13.18 reproductible, versionné, avec journalisation async opérationnelle, et avoir mesuré le prototype existant avant toute refonte.

Livrables :
- `pyproject.toml` ; `.gitignore` ; `requirements.txt` verrouillé (`conda list --explicit` + `pip freeze`).
- `src/shopsight/logging_setup.py` (JSONL asynchrone) + sous-commande `bench-logging`.
- Squelette `src/shopsight/` et `tests/`.
- `legacy/cctv_heatmap/` extrait de l'archive et **non modifié au moment de MS0**, avec `HD_CCTV.mp4` et `zones.json`. Une correction ciblée des métriques est intervenue après MS7 (D-25, §1.18) ; la baseline d'origine reste archivée.
- Rapport de baseline : commande exacte, versions, FPS moyen, nombre de tracks bruts, clients après Re-ID, qualité visuelle, défauts observés.

Critères de sortie (binaires) :
- `.venv\python.exe -c "import sys, torch, ultralytics, cv2; print(sys.version); print(torch.__version__, ultralytics.__version__, cv2.__version__)"` affiche Python 3.13.18, torch 2.15.0+cpu, Ultralytics 8.4.202, OpenCV 4.12.0.
- `.venv\python.exe -m pytest -q` : 0 échec (**88 tests au 2026-11-07**).
- `.venv\python.exe -m ruff check src tests scripts` : 0 erreur.
- `conda list --explicit` + `pip freeze` archivés : installation reproductible sans uv.
- Benchmark logging : `p95 enqueue < 1 ms`, `dropped = 0`.
- `legacy/cctv_heatmap/main.py --source HD_CCTV.mp4 --zones zones.json --no-display` produit `output_tracked.mp4`, `heatmap_final.png` et `metrics_summary.csv` **sans intervention manuelle**. À MS0, le contournement §1.5 était nécessaire (défaut #11 : `fuse_score` absent) ; depuis D-25, le legacy embarque `fuse_score` et force UTF-8, donc la commande directe fonctionne.
- La baseline est consignée dans `runs/legacy_baseline/` avec la durée d'exécution et le FPS moyen.
- Aucun fichier legacy n'est modifié à ce stade (les défauts du §1.5 sont documentés, pas corrigés). Seule exception actée ensuite : la correction ciblée des métriques (D-25, §1.18).

### MS1 — Contrats de données, zones et manifeste
**Objectif :** figer les schémas et valider les zones avant toute analyse.

Livrables :
- `core/config.py`, `zones.json` exemple, `core/artifacts.py`.
- Overlay de contrôle des zones sur une frame de référence.
- Tests de validation et de géométrie.

Critères de sortie :
- 100 % des fixtures invalides rejetées avec un code d'erreur stable (`zones.invalid.*`).
- Overlay produit pour chaque vidéo ; validation visuelle signée.
- `zones.json` et vidéo hashés SHA-256 dans le manifeste.
- Aucun accès fichier hors de la racine projet (test path traversal).

### MS2 — Détection YOLO11
**Objectif :** détecter la classe `person` avec une qualité mesurée sur une vidéo hold-out.

Livrables :
- `perception/detector.py`, `scripts/train_detector.py`, `scripts/evaluate.py`.
- Poids `best.pt` (cloud) ou baseline zero-shot documenté.
- Rapport mAP/précision/rappel + latence CPU locale.

Critères de sortie (conditionnels à la disponibilité des annotations) :
- Split **par vidéo**, jamais par frame ; aucune fuite.
- `mAP50 ≥ 0.80` et `recall ≥ 0.75` sur la vidéo hold-out, sinon démonstration d'un gain ≥ +5 points de mAP50 vs COCO pré-entraîné.
- Latence locale CPU mesurée à `imgsz=640` ; throughput offline ≥ 1,5 FPS (i7-7500U).
- `best.pt` hashé et versionné.

### MS3 — Tracking ByteTrack
**Objectif :** produire des tracks stables et évalués.

**État au 2026-11-13 : livré côté outillage, porte métrique `PENDING`.** Détail et spécification d'annotation : §1.13, décision D-20.

| Livrable / critère | État | Preuve |
|---|---|---|
| `perception/tracker.py`, configuration ByteTrack épinglée | **fait** | `src/shopsight/perception/tracker.py` ; `config/bytetrack.yaml`, SHA-256 `f1b0c21c…857197` |
| Paramètres tracker consignés dans le manifeste | **fait** | bloc `tracking` : hash, paramètres résolus, `track_buffer_s` au FPS effectif |
| Reproductibilité : mêmes compteurs à ±1 % | **fait** | deux paires, écart max **0,0 %**, verdict `PASS` |
| Rapport MOTA/IDF1/IDSW/Frag | **outillé, `PENDING`** | `scripts/evaluate_tracking.py` ; aucun chiffre émis sans GT |
| Ground truth MOT | **`PENDING`** | spécification MOTChallenge complète en §1.13 |
| HOTA | **`PENDING` sur le clip magasin ; outillé sur MOT17 public** | `CLEAR`/`Identity`/`HOTA` via TrackEval 1.3.0 (`--backend trackeval`) ; moteur interne inchangé, aucune GT fournie, aucun score publié (§1.33, D-41) |
| Backend MOT17 public (D-41) | **outillé, `PENDING`** | `src/shopsight/mot_eval.py`, rapport `evaluation_scope = "mot17_public_benchmark"` ; GT MOT17 à fournir sous licence MOTChallenge (§1.33) |
| `IDF1 ≥ 0,65`, `MOTA ≥ 0,60`, `IDSW ≤ 15 %` des identités GT | **`PENDING`** | aucune identité GT disponible ; les boîtes de détection seules ne suffisent pas |

### MS4 — Indicateurs spatiaux
**Objectif :** extraire dwell, revisites, flux, footfall et heatmap avec une sémantique vérifiée.

**État au 2026-11-13 : livré côté artefacts et invariants, contrôle manuel `PENDING`.** Détail et protocole : §1.14, décision D-21.

| Livrable / critère | État | Preuve |
|---|---|---|
| `spatial/zones.py`, `spatial/indicators.py` | **fait** | paquet `src/shopsight/spatial/`, contrat public inchangé |
| `events.parquet`, `zone_metrics.parquet`, `flow_matrix.parquet`, `heatmap.npz` | **fait** | écrits par le pipeline et déclarés dans le manifeste |
| Tests synthétiques : hystérésis, zone imbriquée, point sur arête, track perdu en fin de clip | **fait** | `tests/test_spatial.py`, `tests/test_audit_spatial.py` |
| Somme des dwell ≤ durée du track + 1 frame | **fait** | invariant recalculé, 0 violation sur le run réel |
| Heatmap : somme des cellules = points de pied accumulés | **fait** | 1 497 = 1 497 sur le run réel ; test unitaire dédié |
| Flux : un `enter` par visite, un flux total égal aux segments | **fait** | 23 = 23 par couche, `share_from_origin` somme à 1 |
| Contrôle manuel 5 min, écart ≤ 5 % sur les entrées | **`PENDING`** | aucun comptage humain ; outil et protocole prêts (`scripts/audit_spatial.py`) |
| Aucune métrique en mètres | **fait** | pixels et secondes vidéo uniquement ; `H-10` |

### MS5 — Re-ID same-camera et Post-hoc Linkage
**Objectif :** reconstruire des visites à partir de tracklets fragmentés, avec preuve et limites.

Livrables :
- `perception/reid.py`, `perception/linkage.py`.
- Jeu de paires same-camera annotées (positif/négatif).
- `visits.parquet` + rapport Rank-1/mAP/précision/rappel.

Critères de sortie :
- Jeu de paires ≥ 100 paires, ou MS5 explicitement marqué `PENDING` (pas de validation possible).
- Précision de liaison ≥ 0.90 au rappel ≥ 0.60 (cible), sinon rapport honnête sans revendication.
- Zéro cycle, zéro chevauchement temporel, un successeur max.
- Toute liaison est auditable : score, similarité, gap, distance, zones.
- Cross-camera : hors périmètre v1, documenté `PENDING`.

**Statut au 2026-11-13 — livré côté mécanique, `PENDING` côté validation.**

| Critère | Statut | Preuve |
|---|---|---|
| `perception/reid.py`, `perception/linkage.py` | **livré** | descripteur HSV 1 152 dims, portes, matching glouton, visites (§1.15) |
| `visits.parquet` + audit de chaque lien | **livré** | 82 visites, 15 liens, score/similarité/gap/distance/zones par arête |
| Zéro cycle, zéro chevauchement, un successeur max | **livré** | invariants vérifiés sur le run complet, 0 violation |
| Rapport Rank-1/mAP/précision/rappel | **`PENDING`** | aucune paire annotée ; `metrics = null`, code 2 |
| Jeu de paires ≥ 100 | **`PENDING`** | annotation humaine requise (CSV `track_a,track_b,label`) |
| Précision ≥ 0,90 @ rappel ≥ 0,60 | **`PENDING`** | dépend du jeu ci-dessus ; aucun score inventé |
| Cross-camera | **`PENDING`** | hors périmètre v1, aucun dataset inter-caméras |

### MS6 — M3 : score pondéré vs Dempster-Shafer
**Objectif :** implémenter et comparer les deux approches, avec gestion explicite de l'incertitude.

**État au 2026-11-14 : livré côté invariants et accord, calibration `PENDING`.** Détail et résultats réels : §1.16, décision D-23.

| Livrable / critère | État | Preuve |
|---|---|---|
| `fusion/m3.py` + contrat public conservé | **fait** | paquet `src/shopsight/fusion/` ; `from shopsight.fusion import ...` inchangé |
| `observations.parquet` (24 colonnes) | **fait** | écrit par le pipeline, déclaré dans le manifeste ; 220 observations sur le clip complet |
| Rapport d'accord/désaccord et taux d'indécision | **fait** | `scripts/evaluate_m3.py` ; 196 `agree` / 22 `partial` / 2 `disagree` (0,8909) |
| Normalisation des masses, vacuité, `K → 1`, combinaison associative, seuils | **fait** | `tests/test_fusion.py` ; 232 tests au moment de MS6, **260 après MS7**, **275 après la correction legacy (D-25)**, Ruff 0 erreur |
| `Bel`, `Pl`, `U`, `K` finis et dans `[0,1]` sur 100 % des observations | **fait** | 17/17 invariants sur les deux runs réels ; `Pl = Bel + U` vérifié |
| Aucune décision `E` si `U > U_max` | **fait** | `u_max = 0,50` ; `U` max 0,0689, **0** décision changée ; test dédié |
| AUC et Brier si labels disponibles | **outillé, `PENDING`** | sans `observation_id,label`, `metrics = null` ; aucune calibration revendiquée |
| Justesse terrain de l'engagement | **`PENDING`** | aucune étiquette annotée ; l'accord mesure la cohérence interne, pas la vérité |

### MS7 — Dashboard analytique
**Objectif :** restituer les artefacts via une GUI locale stable.

Livrables :
- `dashboard.py` avec 6 vues : Synthèse, Démonstration, Zones, Heatmap, Trajectoires, Preuves M3.
- États vides, messages de qualité, avertissement « engagement observé ≠ intention d'achat ».

Critères de sortie :
- Les 5 vues analytiques (hors Démonstration) se chargent en < 2 s sur les artefacts d'une vidéo de 1 h (machine locale, cache chaud).
- Filtres fonctionnels : `video_id`, couche, catégorie, zone.
- Aucune erreur si un artefact est absent ; message explicite.
- Aucune image brute de personne affichée sans nécessité ; aucune donnée PII. La vue Démonstration est l'exception explicite : overlay local du run, avec avertissement `same_clip`.
- Checklist d'acceptation manuelle signée.

**État au 2026-11-14 : livré côté code, états vides, filtres et performance synthétique ; validation sur vraie vidéo de 1 h, rendu navigateur et signature `PENDING`.** Détail : §1.17, décision D-24, checklist `docs/MS7_ACCEPTANCE.md`.

| Livrable / critère | État | Preuve |
|---|---|---|
| 6 vues : Synthèse, Démonstration, Zones, Heatmap, Trajectoires, Preuves M3 | **fait** | `tabs` et élément `video` observés par `AppTest` ; `tests/test_dashboard.py` |
| Filtres `video_id`, couche, catégorie, zone | **fait** | regroupement `video_options`, `filter_metrics`, `filter_m3` ; tests dédiés |
| 5 vues analytiques < 2 s sur artefacts d'échelle 1 h, cache chaud ; Démonstration hors mesure | **PASS synthétique** | tuilage ×37 (3 625,678 s) ; médiane 0,4427 s, max **0,4566 s** |
| Vraie vidéo de 1 h | **`PENDING`** | aucune vidéo de 1 h fournie ; benchmark explicitement `synthetic_1h_scale` |
| Rendu navigateur mesuré | **`PENDING`** | `AppTest` mesure l'exécution headless, pas la peinture |
| Aucune erreur si un artefact est absent | **fait** | `load_run` isole l'artefact, messages explicites ; tests corruption/absence |
| Aucune image brute de personne, aucune PII | **fait hors vue Démonstration** | seules tables agrégées + `heatmap.npz` ; la vue Démonstration affiche l'overlay source explicitement, sans crop ni biométrie ; garde de colonnes ; test dédié |
| Avertissement « engagement observé ≠ intention d'achat » | **fait** | affiché dans l'en-tête et la vue M3 |
| Checklist d'acceptation manuelle signée | **`PENDING`** | fichier fourni, non signé : l'assistant ne peut pas attester |

### MS8 — Durcissement et livraison
**Objectif :** prouver le bout en bout, la sécurité de base et la reproductibilité.

Livrables :
- `README.md` (installation, commandes, limites).
- `manifest.json` complet par run.
- Checklist sécurité et rapport de performance.

Critères de sortie :
- `& '.\.venv\python.exe' -m shopsight run --video legacy\cctv_heatmap\HD_CCTV.mp4 --zones config\zones.json --out runs` produit tous les artefacts sans OOM sur 16 Go.
- `& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py` affiche les 6 vues.
- Aucune écriture hors `runs/`, `.tools/`, `models/`.
- Logs JSONL valides, rotation vérifiée, aucun secret/PII.
- Checklist : bind loopback, validation zones, hash des artefacts, licences tracées (AGPL), limites Re-ID documentées.
- Démo de 10 min rejouable.

---

## 5. [ORPHANS & PENDING]

**Périmètre du sprint : aucun élément ouvert.** Chaque ancien `PENDING`/`ORPHAN` est clos par une décision, une mesure ou un renvoi explicite vers les dépendances externes (§7.3). Le registre de clôture est conservé en **annexe A** pour la traçabilité ; les risques résiduels restent en §8.

**Hors sprint — MS3/MS4/MS5/MS6/MS7 : `PENDING` documentés, non contournables sans annotation.** Ils ne bloquent ni la démonstration ni les livrables déjà mesurés, mais ils interdisent toute revendication de qualité de tracking, de justesse des comptages, d'identité Re-ID, de calibration M3, de performance sur une vraie vidéo de 1 h ou d'acceptation manuelle du dashboard.

| Élément | Statut | Condition de clôture |
|---|---|---|
| IDF1, MOTA, IDSW, Frag du tracking | **`PENDING`** | Fournir une GT MOTChallenge complète sur le clip (5 min / ~3 000 frames, ≥ 2 personnes simultanées, identités stables) puis lancer `scripts/evaluate_tracking.py --gt <gt.txt> --pred <run>` ; seuils `IDF1 ≥ 0,65`, `MOTA ≥ 0,60`, `IDSW ≤ 15 %` (§1.13, D-20). |
| HOTA | **`PENDING` sur le clip magasin ; outillé sur MOT17 public** | Depuis D-41, TrackEval 1.3.0 calcule HOTA sur MOT17 via `--backend trackeval` ; fournir `gt.txt` et `seqinfo.ini` (§1.33, `annotations/README.md`). Le moteur interne reste sans HOTA et la porte MS3 ne l'exige pas. |
| Distance au trait d'étagère (D-42, D-43) | **`PENDING` sur la vidéo réelle** | Fournir `--shelf-line <JSON x1,y1,x2,y2,validated=true,visual_evidence_ref>` avec une preuve visuelle pour produire `shelf_distance.parquet` et le bloc manifeste ; sans validation, coordonnées nulles et aucun chiffre. `d_ref` explicite requis pour le score ; mètres et calibration en deuxième étape (§1.35). |
| Segments de rayonnage multiples par zone (D-46, D-47) | **Géométrie auditée le 2026-12-03 ; `Reyon_c` retiré de la config active le 2026-12-04 ; KPI exploratoire non publiable ; calibration sol outillée sans mesure** | Confirmation visuelle humaine des 6 segments effectuée le 2026-12-03 (frame 26, tolérance 14,58 px, `geometry_audit_decisions.csv`). Le 2026-12-04, `Reyon_c` a été retiré de `config/shelf_segments_reel.json` (archive datée dans `runs/.../geometry_audit/`), laissant 5 segments publiables. Le recalcul sur la configuration active, avec l'archive pour retrouver la zone, reproduit `n=9`, `k=9` et trace `machine_segment_source`. Le KPI du 2026-12-04 est exploratoire (`n=9`, `k=9`, 6 pieds non visibles exclus, `S013` non arbitré) ; aucun résultat terrain publiable. Le gabarit de calibration sol et son convertisseur sont livrés, sans mesure réelle. `distance_m=null`, `v_D` inchangé. Étapes détaillées dans `docs/SEGMENTS_RAYONNAGE_VALIDATION_TERRAIN.md` (§1.38, §4.3, §4.4, §7, §8). |
| Reproductibilité du tracking | **clos** | Deux paires de runs, écart max **0,0 %** sur les compteurs, verdict `PASS` (§1.13). |
| Contrôle manuel des entrées (5 min, ≤ 5 %) | **`PENDING`** | Fournir `annotations/entries.csv` (`layer,zone_id,entries`) sur un clip continu ≥ 300 s, puis lancer `scripts/audit_spatial.py --run <run> --manual <csv>` ; `PASS` seulement si tous les écarts sont ≤ 5 % (§1.14, D-21). |
| Invariants spatiaux internes | **clos** | `enter = visites`, flux = segments, dwell ≤ durée + 1 frame, heatmap = observations : 0 violation sur le run réel (§1.14). |
| Paires Re-ID same-camera annotées | **`PENDING`** | Fournir `annotations/reid_pairs.csv` (`track_a,track_b,label`, ≥ 100 paires avec positifs et négatifs), puis lancer `scripts/evaluate_reid.py --run <run> --pairs <csv>` ; `PASS` seulement si précision ≥ 0,90 et rappel ≥ 0,60 (§1.15, D-22). |
| Re-ID cross-camera | **`PENDING`** | Hors périmètre v1 : aucun dataset inter-caméras ; aucune revendication possible. |
| Invariants de linkage et visites | **clos** | Zéro cycle, zéro chevauchement temporel, un successeur/prédécesseur au plus, couverture complète, `Σ n_observations` conservé ; 15 liens / 82 visites sur le run complet (§1.15). |
| Invariants M3 (`Bel/Pl/U/K`, `u_max`, accord) | **clos** | 17/17 contrôles sur les deux runs réels ; masses normalisées, `Pl = Bel + U`, aucune décision `E` au-delà de `u_max`, 196 `agree` / 22 `partial` / 2 `disagree` (§1.16, D-23). |
| Calibration M3 (AUC, Brier) | **`PENDING`** | Fournir `annotations/m3_labels.csv` (`observation_id,label`, ≥ 50 étiquettes avec les deux classes), puis lancer `scripts/evaluate_m3.py --run <run> --labels <csv>` ; sans labels, `metrics = null` et aucune calibration n'est revendiquée (§1.16, D-23). |
| Dashboard : filtres, états vides, garde PII | **clos** | `tests/test_dashboard.py` couvre chargement, artefacts absents/corrompus, filtres, repli M3, heatmap, colonnes interdites et structure de lisibilité (D-33) ; `AppTest` exécute les 6 vues sans exception (§1.17, D-24, §1.40, D-49). |
| Performance dashboard sur artefacts d'échelle 1 h | **clos, portée synthétique** | run réel tuilé ×37 (3 625,678 s) ; médiane à chaud 0,4427 s, max **0,4566 s** < 2 s ; portée `synthetic_1h_scale` (§1.17). |
| Vraie vidéo de 1 h pour le dashboard | **`PENDING`** | Fournir les artefacts d'une vidéo de 1 h, puis relancer `scripts/bench_dashboard.py --run <run>` sans tuilage ; aucune performance réelle n'est revendiquée avant cette mesure (§1.17, D-24). |
| Rendu navigateur du dashboard | **`PENDING`** | Instrumenter la peinture et la latence locale dans un navigateur ; le benchmark actuel mesure l'exécution headless, pas le rendu (§1.17, D-24). |
| Checklist d'acceptation manuelle MS7 | **`PENDING`** | `docs/MS7_ACCEPTANCE.md` est fournie avec preuves automatisées et cases à cocher ; signature et date restent vides tant que l'auteur ne l'a pas exécutée (§1.17, D-24). |

---

## 6. [SCOPE] — anti feature creep

### Dans le périmètre v1

- Détection `person` YOLO11 sur vidéos CCTV enregistrées.
- Tracking ByteTrack mono-caméra.
- Zones polygonales duales fonctionnelle/commerciale via `zones.json`.
- Dwell, transitions, revisites, footfall reconstruit, heatmap.
- M3 : score pondéré et DST, comparaison et incertitude.
- Dashboard Streamlit local en français.
- Journalisation async, manifeste, tests, évaluation.

### Hors périmètre v1 (à ne pas ajouter sans avenant)

- Temps réel / flux RTSP / edge deployment.
- Multi-caméras et Re-ID cross-camera.
- Re-ID same-camera et linkage post-hoc (extension livrée §3.5/§1.15, jamais une identité v1 ni un compteur de visiteurs uniques).
- Reconnaissance faciale, démographie, identification nominale.
- Détection de produits, paniers, transactions, intentions d'achat.
- Éditeur graphique de polygones dans le dashboard.
- API REST, React, mobile, authentification, multi-utilisateurs.
- Base de données, orchestration distribuée, Docker/Kubernetes.
- Prédiction, recommandation, LLM, optimisation automatique de planogramme.
- Export PDF/CSV (non demandé).
- Calibration homographique en mètres.
- Explicabilité LRP / saliency (présente dans le legacy, retirée du produit).
- Webcam et flux RTSP (supportés par le legacy, retirés du produit offline).

---

## 7. Hypothèses de travail et décisions à arbitrer

### 7.1 Hypothèses explicites (toute contradiction invalide le plan)

| ID | Hypothèse | Conséquence si fausse |
|---|---|---|
| H-01 | Mono-magasin, **mono-caméra** pour la v1 ; le multi-caméras est hors périmètre. | Refonte du linkage et du modèle de visite ; plan à réviser. |
| H-02 | Traitement **offline batch** de fichiers MP4, aucun flux RTSP/temps réel. | Architecture, budget performance et stockage à revoir. |
| H-03 | Les **trois vidéos** sont disponibles depuis le 2026-11-07 (`videos/`) ; **une seule** (`V01`, identique à `HD_CCTV.mp4`) sert au tracking du produit. V02/V03 ne servent qu'au benchmark de détection. | Le produit reste mono-clip ; les métriques de détection V03 sont séparées du pipeline (§1.9). |
| H-04 | Les annotations de **détection** des trois vidéos sont disponibles (2026-11-07) ; les annotations **MOT** et les paires **Re-ID** restent à produire. | MS5 reste une baseline non supervisée documentée ; budget d'annotation MOT/Re-ID à ajouter. |
| H-05 | Aucun GPU local ; l'entraînement se fait sur **Google Colab** (acté le 2026-11-04). | Fine-tuning impossible ; fallback zéro-shot et budget Colab à réviser. |
| H-06 | Re-ID **hors périmètre v1** (same-camera comme cross-camera) ; extension documentée §3.5. | Aucune revendication d'identité ; le compteur reste `n_tracks`. |
| H-07 | M3 mesure l'**engagement observé dans une zone**, pas une intention d'achat. Cible et formules validées par D-07. | Toute reformulation en intention d'achat est exclue de la soutenance. |
| H-08 | Dashboard **Streamlit local** en français, sans authentification ni API. | Ajout d'une couche frontend/API = avenant explicite. |
| H-09 | Python 3.13.18 fourni par **conda (préfixe D:)** ; Git 2.56.0 installé sous `D:\Git` le 2026-11-06. | Si conda disparaît, reconstruire l'env par `conda-explicit.txt` + `requirements.lock.txt` ; si le dépôt disparaît, les empreintes SHA-256 du manifeste restent la référence. |
| H-10 | Toutes les distances restent en **pixels** ; pas de calibration homographique. | Métriques métriques impossibles sans nouvelle acquisition. |
| H-11 | Aucune PII : pas de visage, démographie, identification nominale, crops persistés. | Conformité et architecture de stockage à revoir. |
| H-12 | **Soutenance le dimanche 2026-11-08** ; capacité de travail non contrainte (« comme vous voulez »). | Sprint §0 sur ~37 h planifiées / 84 h disponibles. |
| H-13 | Le prototype `cctv_heatmap` est conservé comme baseline et matériau de reprise ; il n'est pas le produit livré. Une correction **ciblée des métriques** a été autorisée le 2026-11-15 (D-25) ; la baseline pré-correction reste archivée dans `runs/legacy_baseline/`. | Toute autre correction du legacy brouille la comparaison baseline/cible et exige un nouvel accord explicite. |
| H-14 | Aucun fichier legacy n'est supprimé ou écrasé sans accord explicite. | Risque de perte de la seule démo fonctionnelle. |

### 7.2 Décisions actées (2026-11-04 → 2026-11-14)

| ID | Décision | Effet sur le plan |
|---|---|---|
| D-01 | Corpus au 2026-11-04 : **1 vidéo fournie** (`HD_CCTV.mp4`), 2 manquantes ; **annotations à produire**. Depuis le 2026-11-07, les trois vidéos et les annotations de détection sont disponibles ; MOT et Re-ID restent non annotés. | MS2/MS3/MS5 intègrent un lot d'annotation ; les cibles restent conditionnelles au volume réel. |
| D-02 | GPU d'entraînement : **Google Colab**. L'entraînement est **externalisé** ; le dépôt livre l'inférence et les poids, pas un script d'entraînement. | Les poids rapatriés sont hashés dans le manifeste ; toute reproduction de l'entraînement passe par le notebook Colab. |
| D-03 | Re-ID **same-camera v1** ; cross-camera hors périmètre. | MS5 évalue uniquement des paires intra-caméra ; `PENDING-05` clos. |
| D-04 | Prototype `cctv_heatmap` **audité** le 2026-11-04 (§1.5), conservé comme baseline. | MS0 l'exécute avant toute refonte. Correction ciblée des métriques autorisée le 2026-11-15 (D-25, §1.18) ; baseline pré-correction archivée. |
| D-05 | **Option A — Strangler approuvée** par l'auteur le 2026-11-04. | Nouveau paquet `src/shopsight/`, legacy sous `legacy/cctv_heatmap/`, portage sélectif §3.7. |
| D-06 | Retrait produit de **LRP** et **RTSP/webcam** confirmé. | Conservation dans `legacy/` uniquement ; §6 opposable. |
| D-07 | Cible **M3 « engagement observé par zone »** et formules §3.4 validées. | MS6/S5 implémentent pondéré + DST + `Bel/Pl/U/K` + décision. |
| D-08 | **Soutenance le dimanche 2026-11-08.** | MS0–MS8 reclassé post-soutenance ; sprint §0 actif. |
| D-09 | Installation sur **D: uniquement**, `TEMP`/`TMP`/caches redirigés. | §0.6 ; C: (3,1 Go) n'accueille aucun artefact projet. |
| D-10 | Dataset **mono-vidéo** (`HD_CCTV.mp4`), poids entraînés sur Colab. | Split temporel obligatoire ou résultats déclarés « en échantillon » (§0.7). |
| D-11 | Dataset reçu = Roboflow `retail` **v1**, 620 images, 1 classe `Person`, **extrait du clip de démonstration** ; splits entrelacés. | Toute métrique est étiquetée `evaluation_scope = "same_clip"`. Aucune revendication de généralisation (§0.7). |
| D-12 | **Anaconda conservé** (C:, 11,8 Go) ; aucun uv, aucun Python système installé. Environnement projet créé par préfixe sur D:, `pkgs_dirs`/`envs_dirs` redirigés, conda-forge, pip pour les binaires. | Remplace uv/`uv.lock` ; verrouillage par `conda list --explicit` + `pip freeze`. C: n'accueille aucun artefact (§0.6). |
| D-13 | **Git 2.56.0 installé le 2026-11-06** sous `D:\Git` ; dépôt initialisé sur la branche `development`, commit initial `5ae8c0a` (61 fichiers, 11,5 Mo). Les gros actifs (archives brutes, vidéos, runs) restent hors dépôt via `.gitignore`. | Traçabilité par commits en plus des empreintes SHA-256 des artefacts ; aucune donnée binaire lourde versionnée. |
| D-14 | **Dataset 3 vidéos adopté comme benchmark externe de détection (E6)** : V02 train, V01 val, V03 test, séparation par vidéo ; `dataset/` reste hors dépôt. Le pipeline produit et M3 restent `same_clip` ; `best.pt` n'est pas remplacé avant la soutenance sans gain net sur V03. | E6 fournit une preuve cross-vidéo sur le détecteur uniquement. Un ré-entraînement Colab reste possible (`yolo_person.zip`, 45,11 Mo) mais le train ne compte que 61 images ; il ne changerait pas la portée `same_clip` du produit. **Décrit le dataset LabelMe d'origine ; remplacé par D-15.** |
| D-15 | **`dataset_v2` (2026-11-07) = split d'entraînement en distribution, pas un benchmark externe.** Re-split par blocs (`block = 10`, `gap = 2`, `seed = 238`), toutes les vidéos dans train/val/test ; V03 n'est plus un holdout. `best.pt` reste inchangé avant la soutenance ; un futur ré-entraînement cross-vidéo exige un split par vidéo (train V01+V02, test V03). | Les chiffres `dataset_v2` (val mAP50 0,836 ; test 0,861) sont en distribution mêlée et ne prouvent pas la généralisation. E6 (V03 isolé, mAP50 0,915) reste la référence cross-vidéo historique, conservée dans `data/processed/yolo_person/`. Le split par vidéo demandé est réalisé par D-16. |
| D-16 | **Split par vidéo adopté le 2026-11-07 comme protocole de référence pour un futur réentraînement** : `train` = début de V01 + V02 (128 images), `val` = fin temporelle de V01 (18 images, indices 1027–1274), `test` = V03 entier (197 images, dont 64 négatifs). Générateur `scripts/build_video_split.py`, archive `yolo_video_split.zip` (51,39 Mo). `best.pt` reste inchangé avant la soutenance. | Permet une évaluation cross-vidéo honnête sans fuite V03. Le test actuel de `best.pt` donne mAP50 0,912 / mAP50-95 0,558, cohérent avec E6. Un réentraînement Colab est possible mais non planifié avant la soutenance ; il a depuis été exécuté le 2026-11-13 et rejeté (§1.12, D-19). |
| D-17 | **Modèle externe `yolo11n_person_conf050.pt` audité avec son export complet (2026-11-12) et non adopté** : le fichier est **octet pour octet** le `best.pt` du run `yolo11n_T4_T44`, entraîné sur 293 images annotées couvrant V01, V02 et V03. **127 des 197 images de test V03 (157 des 163 boîtes, 96 %) sont des frames de cet export**, dont 95 dans son `train`. `models/best.pt` reste le modèle de production ; les dossiers fournis restent hors dépôt (`.gitignore`). | Le 0,994 / 0,758 sur V03 mesure de la mémorisation. Sur les 70 images non vues (6 boîtes, 64 négatifs) le nouveau modèle est meilleur (0,995 / 0,582 contre 0,648 / 0,312), mais l'échantillon positif est trop petit et son `val` interne (0,888 / 0,648) est adjacent à 100 % au train. Voie d'adoption : réentraîner les 293 images avec la règle §1.9 (train 135, val 19, test 139), split construit et mesuré en §1.11. |
| D-18 | **Protocole d'adoption du modèle externe (2026-11-12)** : le split §1.9 dérivé des 293 images de l'export (`data/processed/yolo_video_split_293`, 135/19/139, images ramenées à 640×360) est le seul jeu de comparaison. Le réentraînement reprend les hyperparamètres résolus de `yolo11n_T4_T44` (yolo11n COCO, 50 epochs, AdamW, `lr0 0,002`, `lrf 0,01`, `seed 0`, `close_mosaic 10`), et les deux modèles sont évalués sur **les mêmes 139 images et les mêmes labels**. | Seuil : mAP50 **> 0,911** et mAP50-95 **> 0,594** (baseline `best.pt` mesurée sur ce test, §1.11), sans régression sur `val` (19 images, 0,731 / 0,479). En dessous, `best.pt` reste en production. Le réentraînement a été exécuté le 2026-11-13 et rejeté (D-19, §1.12). |
| D-19 | **Réentraînement du split 293 exécuté le 2026-11-13 sur T4 et non adopté** : 48/50 epochs (arrêt anticipé, meilleur epoch 28, 123 s). Sur `val` le nouveau modèle progresse (0,803 / 0,540 contre 0,731 / 0,479), mais sur `test` V03 il régresse à **0,852 / 0,372** contre **0,911 / 0,594** pour `best.pt`. `models/best.pt` reste le modèle de production ; les poids du run ne sont pas adoptés. | Le seuil de D-18 n'est atteint sur aucune des deux métriques de test, l'écart principal étant la localisation (mAP50-95 −37 %) : décalage de domaine V03 que 135 images de V01/V02 ne couvrent pas. Le run explique aussi le 0,994 / 0,758 du modèle externe : c'était de la mémorisation. Détail et artefacts : §1.12. |
| D-20 | **Protocole d'évaluation du tracking MS3 (2026-11-13)** : la configuration ByteTrack est épinglée et son SHA-256 est consigné dans chaque manifeste ; les métriques CLEAR-MOT/IDF1 ne sont produites que contre une GT MOT explicite (MOTChallenge, identités stables), jamais déduites des boîtes de détection seules. Sans GT, `metrics = null`, statut `PENDING`, code de sortie 2. La reproductibilité ±1 % est vérifiée sur deux paires de runs (écart max **0,0 %**). HOTA reste non implémenté et déclaré `PENDING`. | Le produit ne revendique aucune qualité de tracking tant que la GT n'existe pas. La porte MS3 est franchie côté outillage, manifeste et reproductibilité ; IDF1/MOTA/IDSW restent ouverts. Spécification d'annotation et commandes : §1.13. |
| D-21 | **Sémantique spatiale MS4 (2026-11-13)** : un `enter` par visite ; `exit` seulement si le track est observé ensuite dans un autre état ; `gap` pour une réapparition dans la même zone ; `end_of_clip` pour un track encore présent à sa dernière observation, jamais transformé en sortie. `dwell = (exit_frame − enter_frame + 1) / fps_effectif`. Les invariants `enter = visites`, flux = segments, dwell ≤ durée + 1 frame, heatmap = observations et `Σ share = 1` sont recalculés par `scripts/audit_spatial.py`. Le contrôle manuel de 5 min (≤ 5 % sur les entrées) reste `PENDING` sans comptage humain indépendant ; aucune métrique en mètres. | Les artefacts spatiaux sont auditables et cohérents entre eux, sans prétendre à une justesse terrain non mesurée. `events.parquet` et `flow_matrix.parquet` deviennent les références ; `transitions.csv` reste une vue compatibilité pour le dashboard. Détail : §1.14. |
| D-22 | **Re-ID same-camera et linkage post-hoc MS5 (2026-11-14)** : descripteur **HSV déterministe** (3 bandes × 12×8×4 = 1 152 dims, L2-normalisé), sans poids téléchargé ni biométrie ; portes `gap ∈ [0,5 s ; 600 s]`, distance normalisée ≤ 0,5, cosinus ≥ 0,75 ; matching glouton avec un successeur/prédécesseur au plus, sans cycle ni chevauchement temporel ; score `0,7 sim + 0,2 exp(−gap/60) + 0,1 (1 − dist)`. Le pipeline écrit `reid.parquet`, `links.parquet`, `visits.parquet` et un bloc `reid` dans le manifeste. L'évaluation par paires exige ≥ 100 paires annotées (précision ≥ 0,90, rappel ≥ 0,60) ; sans paires, `metrics = null` et `PENDING`. | Le linkage est livré comme **extension documentée**, jamais comme identité v1 : `link_rate` mesure la fragmentation reconstituée (15 liens / 82 visites sur le clip complet), pas une précision. L'évaluation par paires et le cross-camera restent `PENDING` ; aucun score n'est inventé. Détail : §1.15. |
| D-23 | **M3 livré comme paquet `fusion/` avec `observations.parquet` canonique (2026-11-14)** : `fusion/m3.py` conserve les masses, Dempster, les décisions tri-état et ajoute `weighted_decision` (référence additive) et `agreement` ; `fusion/__init__.py` préserve `from shopsight.fusion import ...`. `observations.parquet` porte 24 colonnes (la colonne ajoutée en D-31 a été retirée en D-40), dont `visit_id`, les indices `T/D/V`, les masses, `Bel/Pl/U/K`, les deux décisions compactes `E/not_E/undecided` et l'accord. Garde **`u_max = 0,50`** : aucune décision ferme au-delà ; sur le clip complet `U` max = 0,0689, donc **0** décision changée. `scripts/evaluate_m3.py` vérifie 17 invariants et mesure l'accord ; AUC/Brier ne sont calculés qu'avec ≥ 50 étiquettes des deux classes. | Le score pondéré reste la référence ; DST expose l'incertitude. Résultats du clip complet : 220 observations, DST 68 `E` / 128 `not_E` / 24 indécises, score 50 / 136 / 34, 196 `agree` / 22 `partial` / 2 `disagree` (0,8909), 17/17 invariants. L'ablation E5 reste identique (0,891 / 0,918). Sans labels, calibration `PENDING`, aucun score inventé. Détail : §1.16. |
| D-24 | **Dashboard MS7 livré en deux couches (2026-11-14)** : `dashboard/data.py` porte le chargement tolérant, les filtres (`video_id`, couche, catégorie, zone, décision, accord), le repli M3 et la garde PII ; `dashboard/app.py` ne fait que le rendu Streamlit des 5 vues analytiques (D-49 ajoute une sixième vue Démonstration). Les artefacts absents produisent un message explicite, jamais un chiffre inventé. La performance est mesurée par `scripts/bench_dashboard.py` sur un run réel tuilé ×37 jusqu'à 3 625,678 s : médiane à chaud 0,4427 s, max **0,4566 s** < 2 s. | Le dashboard est utilisable et testé hors navigateur, sans image brute de personne dans les vues analytiques ni PII (la vue Démonstration de D-49 affiche l'overlay explicitement). La portée du benchmark est explicitement `synthetic_1h_scale` : la vraie vidéo de 1 h, le rendu navigateur et la signature de `docs/MS7_ACCEPTANCE.md` restent `PENDING`. Détail : §1.17. |
| D-25 | **Correction ciblée des métriques legacy (2026-11-15, autorisée par l'auteur)** : `metrics_DST.py` déduplique une détection par `track_id` et par frame, compte la présence une fois par frame, n'accumule la distance qu'entre frames consécutives sous un garde-fou de `2,0 × hauteur de boîte`, ne compte une revisite qu'après 0,5 s d'absence réelle et ne compte que les pistes visibles dans `zone_counts()`. `main.py` applique la déduplication avant métriques/heatmap et force UTF-8 ; `tracker_config.yaml` ajoute `fuse_score: True`. | La baseline devient arithmétiquement cohérente (dwell ≤ durée du clip, distances plausibles) et la commande directe fonctionne. La non-reproductibilité liée à `time.time()` a été levée séparément par D-26 ; l'identité reste non évaluée faute de GT MOT, donc aucune accuracy n'est revendiquée. La baseline pré-correction reste archivée dans `runs/legacy_baseline/`. Détail : §1.18. |
| D-26 | **Re-ID legacy déterministe (2026-11-15, autorisé par l'auteur)** : `core/reid.py` remplace `lost_time` (horloge murale) par `lost_frame` et expire une piste perdue à `max_age_frames = max(1, round(max_lost_age_seconds × fps))` ; `update_active(active_raw_ids, frame_idx=None)` accepte l'index de frame ou incrémente un compteur interne ; `main.py` transmet `frame_idx` ; l'import `time` inutilisé de `tracklet_linking.py` est retiré. | Supprime la dépendance à `time.time()` : deux runs identiques produisent des artefacts **byte-identiques** (`metrics_summary.csv`, `heatmap_final.png`, `output_tracked.mp4`). La fenêtre de 3,0 s vaut 39 frames à 13,093 fps, d'où 15 pistes au lieu de 18. Le déterminisme est prouvé ; la **justesse d'identité** reste non prouvée (pas de GT MOT, fusion possible de personnes). Détail : §1.19. |
| D-27 | **Diagnostic `best.pt` sur V01, contaminé et non référence (2026-11-15)** : deux runs legacy avec `models/best.pt` sur `HD_CCTV.mp4` produisent des artefacts byte-identiques (déterminisme indépendant des poids). | `HD_CCTV.mp4` est V01, dont le début a servi à entraîner `best.pt` : les métriques sont en distribution et optimistes (22 pistes, 7 `high`, score moyen 0,4336 contre 15 / 3 / 0,394 avec le COCO). Aucune généralisation n'est revendiquée ; la référence legacy reste `yolo11n.pt`. Détail : §1.20. |
| D-28 | **Registre des revendications (2026-11-15)** : §1.21 fixe ce qui est revendiqué, mesuré sans revendication, ou non revendiquable. La détection cross-vidéo V03 est revendiquée (0,911 / 0,594) ; la généralisation du pipeline complet et la justesse d'identité restent `PENDING` faute de vidéo non vue annotée et de GT MOT. | Aucune mention de « généralisation » ou de « justesse d'identité » ne peut être ajoutée sans la mesure correspondante. `models/best.pt` reste le modèle de production ; `yolo11n_person_conf050.pt` reste non adopté (identique à `T44`, 0,852 / 0,372 sur V03 sans recouvrement contre 0,911 / 0,594). |
| D-29 | **Zip externe rejeté, trois idées portées dans le produit (2026-11-16)** : `cctv_heatmap_corrige(5).zip` n'est pas adopté (cp1252, `fuse_score` absent, `UniqueIdGuard` qui réécrit des identifiants valides, compteur de zone périmé, `distance_m` non calibrée par défaut). Sont portés dans `src/shopsight/` : hystérésis temporelle de zone (`zone_enter_frames`/`zone_exit_frames`), revisite seuillée (`zone_min_revisit_absence_s`), couverture caméra (`--coverage`, masque et compteurs dans `heatmap.npz` et le manifeste), distance optionnelle (`--ppm`, `track_metrics.parquet`, `distance_m` seulement si calibrée). | Le legacy reste figé ; les apports sont testés (280 → **325 tests**, 0 échec, Ruff 0 erreur). Aucune revendication nouvelle : le masque de couverture est manuel, `--ppm` ne corrige pas la perspective, et la justesse d'identité ou la généralisation du pipeline restent `PENDING` (§1.21). Détail : §1.22. |
| D-30 | **Démonstration live séparée, hors produit (2026-11-16)** : `scripts/live_preview.py` affiche YOLO11 + ByteTrack sur webcam, RTSP ou fichier, avec overlay de zones instantanées, débit traité et latence d'inférence. Watermark obligatoire `DEMO LIVE - NON EVALUEE`, identifiants du tracker uniquement, identifiants RTSP masqués, **aucun artefact écrit** et aucune métrique produit calculée. 10 tests dédiés ; suite **329 → 339 tests**, 0 échec, Ruff 0 erreur. | Le produit reste offline : aucune promesse de streaming, aucun mode `shopsight live`. Le smoke test de 2 frames (`0,53 fps`, latence moyenne 1 881,9 ms) n'est pas un benchmark (modèle à froid, CPU 2 cœurs) et n'autorise aucune revendication de temps réel. La fenêtre webcam/RTSP et un éventuel GPU restent `PENDING` sur la machine cible. Détail : §1.23. |
| D-31 | **RÉVOQUÉE par D-40 (2026-11-26)** — **Personnel par zone désignée `employee_zone` (2026-11-18, à la demande de l'auteur)** : `caisse` est marquée `employee_zone` dans `config/zones.json` et `legacy/cctv_heatmap/zones.json`. Une piste observée dans une zone désignée est classée employé pour tout le run (`src/shopsight/employee.py`, `legacy/cctv_heatmap/core/employee.py`). Les employés sont exclus des compteurs clients (produit : `zone_metrics_customer.parquet`, `zone_engagement`, M3, heatmap, trajectoires ; legacy : séparation avant Re-ID/linker/métriques/heatmap) et disposent d'un compteur séparé avec score d'engagement (`employee_tracks.parquet`, `manifest.employee_zone`, `employee_metrics_summary.csv`, section dashboard). `n_tracks`, `Tracks par zone` et `Tracks detected in the areas` restent inchangés. 17 tests ajoutés ; suite **339 → 356 tests**, 0 échec, Ruff 0 erreur. | Il s'agit d'une **heuristique de zone**, pas d'une identification : un client traversant la caisse peut être classé employé. Sans vérité terrain annotée, aucune justesse d'identité n'était revendiquée et la validation de cette règle restait `PENDING`. Les anciens fichiers `zones.json` sans drapeau restaient valides à l'époque. **Révoqué par D-40 : plus aucune règle, colonne ni artefact associé.** Détail : §1.24. |
| D-32 | **KPI « Tracks observés dans au moins une zone » (2026-11-19, à la demande de l'auteur)** : nouveau libellé français et fonction dédiée `tracks_observed_in_zone()` dans `dashboard/data.py`, affichés à côté du KPI historique inchangé (7 colonnes à la livraison, réorganisé en sections par D-33). Zone valide = `layer` et `zone_id` non nuls (repli `zone_name`) ; déduplication par `track_uid`, `0` sur fichier vide, `None` si identifiant inexploitable, toutes les pistes incluses depuis D-40. 10 tests ajoutés ; suite **356 → 366 tests**, 0 échec, Ruff 0 erreur. | Le calcul historique `tracks_in_zones()` et le libellé `Tracks detected in the areas` ne sont pas modifiés. Aucun changement de détection, tracking ou Re-ID, aucun artefact nouveau. Ce chiffre compte des pistes, **pas des clients uniques** : aucune revendication d'identité ou de justesse Re-ID. Détail : §1.25. |
| D-33 | **Refonte de lisibilité du dashboard (2026-11-19, à la demande de l'auteur)** : cinq vues réorganisées — Synthèse en sections « Volume et traitement » / « Engagement et réconciliation » / « Preuves M3 » (la section « Personnel (heuristique de zone) » de l'époque a été retirée en D-39 puis la règle supprimée en D-40), filtres regroupés dans Zones, Trajectoires et Preuves M3, dictionnaires Python remplacés par des tableaux libellé/valeur, accents corrigés. Libellés courts à l'affichage (`Tracks en zone (hist.)`, `Tracks en zone`, `Engagement`, libellé `Engagement clients` remplacé en D-40) ; noms exacts D-32 conservés dans l'aide et les docs. Les deux bandeaux conceptuels de l'en-tête sont retirés, l'alerte « artefacts absents » conservée et `evaluation_scope` maintenu dans le bloc qualité. 5 tests de structure ajoutés ; suite **366 → 371 tests**, 0 échec, Ruff 0 erreur. | Présentation seule : aucune valeur, aucun calcul, aucun artefact et aucun mécanisme de détection/tracking/Re-ID modifié. Le retrait des bandeaux n'ajoute aucune revendication (§1.21) ; depuis D-40, aucune classe de personne n'est documentée ni affichée. Détail : §1.26. |
| D-34 | **Sélection d'une vidéo locale depuis le dashboard (2026-11-19, à la demande de l'auteur)** : option « Parcourir une vidéo… » dans `Vidéo (video_id)`, saisie d'un chemin côté serveur validé (fichier existant, extension vidéo), SHA-256 calculé en flux pour retrouver le run correspondant ; sinon message « le dashboard ne relance pas le pipeline ». 3 tests ajoutés ; suite **373 → 376 tests**, 0 échec, Ruff 0 erreur. | Lecture seule maintenue après arbitrage P0/P1 : aucun appel à `pipeline.run()`, aucun artefact écrit, aucune frame affichée, aucune métrique nouvelle. D-24 et H-08 inchangés ; pas de champ `zones.json` (sans objet sans relance), `README.md` mis à jour en D-40 avec l'accord explicite de l'auteur. Détail : §1.27. |
| D-40 | **Suppression complète de la règle de personnel par zone (2026-11-26, à la demande de l'auteur)** : arbitrage P0/P1 validé avant code (option « réécrire les runs » retenue contre « ignorer à la lecture »), sauvegarde préalable de 882 fichiers (0,467 GiB), touch-list stricte et 7 tests rouges écrits avant toute modification. Retrait du champ `employee_zone`, des modules de classification (produit et legacy), des colonnes `is_employee`, des artefacts `employee_tracks.parquet` / `zone_metrics_customer.parquet`, des compteurs et du bloc de manifeste associés ; réécriture des 4 runs, recalcul de `m3` et de `zone_engagement.csv` sur **toutes** les pistes, y compris celles passant par la caisse ; dashboard en lecture seule sans filtre ni couleur de classe, KPI « Engagement » sur toutes les observations, `evaluation_scope = "same_clip"` conservé. `README.md`, `annotations/README.md` et `PROJECT_MAP.md` synchronisés avec l'accord explicite de l'auteur. Suite ciblée **75 tests** verts ; suite complète **394 passed, 1 skipped** ; Ruff 0 erreur ; `git diff --check` propre. | Aucune classification, identification ou biométrie de personne n'est utilisée : le produit ne revendique aucune justesse d'identité et `n_tracks` n'est pas un nombre de visiteurs uniques. D-23 et D-31 sont révoqués pour la partie classification, D-32 et D-39 alignés sur le comptage intégral ; la porte de vérité terrain associée est retirée du registre (§5). Aucun fichier non suivi préexistant n'est indexé. Détail : §1.24. |
| D-41 | **Dataset public MOT17 et pipeline TrackEval livrés (2026-11-29, à la demande de l'auteur)** : arbitrage P0/P1 validé avant code ; MOT17 split `train`, séquence `MOT17-04-FRCNN`, TrackEval **1.3.0**, métriques `CLEAR`, `Identity`, `HOTA`. `src/shopsight/mot_eval.py` convertit `tracks.parquet` en MOTChallenge 1-based (`class = 1`, `visibility = -1`) et produit un rapport avec version, empreintes des entrées et portée explicite ; `scripts/evaluate_tracking.py` ajoute `--backend trackeval`, `--seq-name`, `--seq-length` sans remplacer le moteur interne (`internal` reste le défaut) ni le mode `--repro`. Format exact des annotations et commande documentés dans `annotations/README.md`. Douze tests rouges puis verts ; suite ciblée **12 passed** ; suite complète **398 passed, 1 skipped** ; Ruff 0 erreur ; `git diff --check` propre. | Aucun téléchargement automatique : la licence MOTChallenge doit être acceptée par l'auteur et la GT placée localement. Aucun score réel publié sans GT. `evaluation_scope = "mot17_public_benchmark"` : un résultat sur MOT17 ne prouve ni la généralisation au magasin, ni la justesse du Re-ID, ni la qualité des comptages clients. `README.md` non modifié. Aucun fichier non suivi préexistant n'est indexé. Détail : §1.33. |
| D-42 | **Distance du client au trait d'étagère livrée en V1 pixels (2026-11-29, à la demande de l'auteur)** : choix actés par l'auteur pour la géométrie (segment à deux extrémités) et la position du client (centre inférieur de la boîte) ; pour le type de distance et la calibration, l'auteur a demandé de poursuivre, donc options par défaut retenues : pixels normalisés d'abord, mètres en deuxième étape. Arbitrage P0/P1 avant code, 14 tests rouges puis verts (11 géométrie/configuration, 3 intégration). `src/shopsight/shelf_distance.py` valide un JSON strict (quatre coordonnées finies, distinctes, dans l'image), calcule la distance point–segment avec projection bornée, normalise par la diagonale et produit des statistiques sans valeur inventée ; `run(..., shelf_line_path=None)` écrit `shelf_distance.parquet` et un bloc manifeste `shelf_line_distance` (`MEASURED` ou `PENDING`), sans modifier les schémas `tracks`/`observations` ; `--shelf-line` ajouté au CLI. Suite ciblée **14 passed** ; suite complète **412 passed, 1 skipped** ; Ruff 0 erreur ; `git diff --check` propre. | Aucune coordonnée d'étagère fournie ni validée : aucun résultat réel publié et bloc `PENDING` sans `--shelf-line`. `distance_m = null`, `calibration_status = "PENDING"` ; une distance au trait ne mesure ni engagement, ni généralisation. `README.md` non modifié. Aucun fichier non suivi préexistant n'est indexé. Détail : §1.34. |
| D-43 | **Garde-fou de validation et score de proximité préparé pour le trait d'étagère (2026-11-29)** : audit initial consigné avant code (zones sans segment, bbox/foot existants, `v_D` historique au centroïde, streaming sans artefact). Arbitrage P0/P1 avant code. Nouveau package `src/shopsight/geometry/` (`shelf_line.py`, `distance.py`, `validation.py`) avec calcul pur partageable batch/streaming : coordonnées nulles et `validated=False` par défaut, preuve visuelle obligatoire, projection orthogonale bornée, normalisation par la diagonale et `shelf_proximity_vd = exp(-d/d_ref)` sans valeur par défaut pour `d_ref`. `shelf_distance.py` devient un pont compatible D-42 et ajoute `shelf_distance_norm`, `shelf_proximity_score`, `shelf_geometry_valid`, `shelf_line_id` ; `run(..., shelf_d_ref=None)` et `--shelf-d-ref` permettent de fournir `d_ref` explicitement. Sans preuve visuelle : bloc `PENDING`, coordonnées nulles, aucun artefact ni score. Le `v_D` DST/M3 historique et les colonnes de `observations.parquet` sont inchangés. Douze tests T01 à T12 rouges puis verts, sept tests d'intégration ; suite ciblée **19 passed** ; suite complète **417 passed, 1 skipped** ; Ruff 0 erreur ; `git diff --check` propre. | Aucune coordonnée réelle ni preuve visuelle de l'étagère n'est fournie : géométrie non validée sur la vidéo source, aucun résultat terrain publié. Calibration mètres et injection du score dans la fusion DST/M3 restent des arbitrages futurs distincts. `README.md` non modifié ; fichiers non suivis préexistants non indexés. Détail : §1.35. |
| D-46 | **Segments de rayonnage multiples par zone livrés (2026-11-30, à la demande de l'auteur)** : audit VERY THOROUGH consigné avant code (géométrie mono-segment en pixels, `validated` fusionnant géométrie et preuve, `zones.json` `extra="forbid"`, `v_D` centroïde inchangé, streaming sans consommation de géométrie). Rôle de l'image jointe `Trait_distance.jpg` = preuve visuelle à joindre, sans lecture de son contenu ni coordonnée déduite ; exemple fictif non publiable retenu. Nouveaux `geometry/shelf_segments.py`, `validate_shelf_segment_set()`/`load_shelf_segment_set()`, `_projection()` bornée et `compute_zone_shelf_distance_from_point()` (filtre `(layer, zone_id)`, segments publiables seulement, départage lexicographique, arrondi 6). Cinq colonnes ajoutées **en fin** de `shelf_distance.parquet` ; `--shelf-segments` et bloc manifeste dédié ; annotateur OpenCV étendu (outil 2 segments, outil 3 sélection, `N` ajoute, `C` confirme avec note, `Suppr` supprime, déplacement révoquant la confirmation). T13/T14 et tests de déterminisme, projections, normalisation, multi-zones, non-régression DST/M3, batch et streaming ajoutés : **13 + 6 passed** ciblés, **44 passed** de non-régression, **467 passed, 1 skipped** sur la suite complète (chemin de preuve absolu, chargement `zones.json` v2, préchargement `--preload-zones`, touche `H`, HUD cliquable avec `DEL` et `NaN` du manifeste corrigés) ; Ruff et `py_compile` verts. | Géométrie réelle et confirmation visuelle humaine non fournies : **aucun résultat terrain publié**. `d_ref` sans valeur numérique par défaut, `distance_m=null`, calibration mètres et injection dans `v_D` reportées. Le mode legacy `--shelf-line` reste disponible mais non publiable (`shelf_visual_confirmed=False`). `zones.json`, `observations.parquet`, `v_D`, dashboard, `README.md` et fichiers non suivis préexistants inchangés. Détail : §1.38 ; rapports `docs/SEGMENTS_RAYONNAGE_*.md`. |
| D-47 | **Solution B — clic humain du pied réel livrée (2026-12-02, à la demande de l'auteur)** : la comparaison exploratoire du 2026-12-01 (15 observations) donne **10 accords / 5 désaccords / 0 ambigu** ; les 5 désaccords `S011`–`S015` sont `point_issue` (`bottom_center_at_feet=no`, `geometry_plausible=not_evaluated`, `decision=point_issue`) car le point machine tombe sur l'épaule, le buste, le haut du dos ou la tête. Nouveaux `src/shopsight/foot_point.py` (`FootPointDraft`, `build_foot_point_rows()`, `recompute_foot_results()`, `summarize_foot_results()`, colonnes CSV), `scripts/annotate_shelf_foot_points.py` (clic gauche, panneau latéral cliquable, `SAVE / SUIVANT`, `EFFACER`, `PIED NON VISIBLE`, `PRECEDENT`, `QUITTER`, raccourcis `ENTER/S`, `R`, `X`, `P`, `ESC`), `scripts/recompute_shelf_foot_distances.py` (`foot_point_results.csv`, `foot_point_report.md`) et `tests/test_foot_point.py` (**13 passed**). L'interface affiche le cadre orange de la piste cible et un guide vertical ; un clic hors de cet axe est refusé (garde-fou `foot_click_is_consistent`). Le panneau latéral est repliable avec `H` ou `MASQUER PANNEAU (H)`, et un onglet `AIDE` le rouvre sans masquer les clients. Recalcul uniquement en `distance_px` / `distance_norm_diag` ; jamais de mètres. Suite complète **506 passed, 1 skipped** ; Ruff et `py_compile` verts. | **Validation au pied du 2026-12-03** : 4 clics (`S011`, `S012`, `S014`, `S015`) sont acceptés par le garde-fou et `S013` est marqué `PIED NON VISIBLE` ; recalcul après reprise de `S013` donne `human_only` 4 / `foot_not_visible` 1. Au pied, `Reyon_D` (humain) est le plus proche pour `S011`, `S012`, `S014` et `S015` (44,47 / 44,42 / 205,82 / 64,71 px), contre `Reyon_c` (machine) à 201,33 / 190,67 / 246,07 / 128,27 px : ces 4 cas confirment `point_issue`. `S013` est marqué `PIED NON VISIBLE` après reprise, sans coordonnées ni chiffre : le désaccord reste non arbitré, sans conclure à un défaut de géométrie. La géométrie de `Reyon_c` est **confirmée le 2026-12-03** par l'audit direct des 6 segments (`scripts/audit_shelf_segment_geometry.py` + `scripts/review_shelf_segment_geometry.py`, 11 tests, tolérance 14,58 px, frame 26, `geometry_audit_decisions.csv` : 6 `confirmed`) ; `config/shelf_segments_reel.json` n'est pas modifié. Le premier essai non exploitable reste archivé sous `*_attempt1_wrong_person.*`. Aucune publication de performance terrain ; `distance_m=null`, `v_D` non injecté. `Reyon_c` et `config/shelf_segments_reel.json` n'ont pas été modifiés le 2026-12-03 ; `Reyon_c` a ensuite été retiré de la configuration active le 2026-12-04 (archive datée, preuves historiques non réécrites) ; `zones.json`, annotations historiques, `review_sheet.csv`, `machine_reference.csv`, `observations.parquet`, `README.md` inchangés. Le protocole KPI (`docs/SEGMENTS_RAYONNAGE_KPI_TERRAIN.md`, `scripts/compute_shelf_kpi.py`, 7 tests) et le socle de calibration sol (`src/shopsight/geometry/ground_plane.py`, 8 tests, sans mesure réelle) sont livrés le même jour ; `distance_m` reste `null`. KPI calculé le 2026-12-04 : `n=9`, `k=9`, exploratoire et non publiable. Détail : §1.38 ; `docs/SEGMENTS_RAYONNAGE_VALIDATION_TERRAIN.md`. |
| D-48 | **Runner MOT17 reproductible et split verrouillé livrés (2026-12-05)** : `src/shopsight/mot17_runner.py` lit `img1`, applique `PersonDetector` (YOLO + `config/bytetrack.yaml`) et écrit `tracks.parquet` + manifeste avec empreintes ; `scripts/run_mot17.py` ajoute `--sequence`/`--split`, `--dry-run` et `--confirm-test`. `config/mot17_split.json` fixe `dev` = `MOT17-02/04/05/09-FRCNN`, `test` = `MOT17-10/11/13-FRCNN`, `test_locked=true` ; `MOT17-04-FRCNN` reste en `dev` car déjà mesuré. 19 tests dans `tests/test_mot17_runner.py` ; suite complète **547 passed, 1 skipped** ; Ruff 0 erreur sur `src`/`scripts`/`tests` ; `git diff --check` propre. Documentation : `docs/MOT17_RUNNER.md` et section MOT17 de `annotations/README.md`. | Le run exploratoire `MOT17-04-FRCNN` (`yolo11n`, `1280`, `conf=0,25`) donne HOTA ≈ 0,483, MOTA ≈ 0,479, IDF1 ≈ 0,574, `IDSW_rate` ≈ 0,892 : les trois seuils MS3 ne sont pas atteints. Ce chiffre est **exploratoire et non publiable** ; MOT17 reste un benchmark public qui ne prouve ni la généralisation magasin, ni le Re-ID, ni un comptage client. Aucun téléchargement, `datasets/`/`runs/` non indexés, `README.md` non modifié. Détail : §1.39. |
| D-49 | **Vue Démonstration overlay ajoutée au dashboard (2026-12-05, à la demande de l'auteur)** : sixième onglet `Démonstration` dans `src/shopsight/dashboard/app.py`, après `Synthèse`. `overlay_path()` lit `artifacts.overlay` du manifeste, avec repli `overlay.mp4` du run, et n'accepte qu'un fichier existant non vide ; absence ou fichier vide produit un message explicite, jamais une vidéo de remplacement. Le codec est détecté : un overlay hérité MPEG-4 Part 2 (`FMP4`/`mp4v`), que les navigateurs proposaient en téléchargement au lieu de le lire, est converti localement en H.264 dans un cache temporaire (5,43 s pour le run de démonstration, réutilisation en 0,02 s) sans modifier les artefacts ; les nouveaux runs écrivent l'overlay en H.264 via `_open_overlay_writer()`, avec repli `mp4v`. `st.video()` n'est appelé que dans cette vue, avec avertissement `same_clip`, rappel « ni performance produit, ni preuve de généralisation » et mention que les numéros sont des identifiants de suivi. Tests : `_overlay_path` (manifeste, repli, absence, vide), six vues déclarées, `st.video` absent de la barre latérale ; `scripts/bench_dashboard.py` aligné sur six onglets. `AppTest` sur `20261205T135318Z_0eddb2` : 0 exception, 6 onglets, élément `video` présent. Suite complète : 1 test de timing non lié (`test_stage_timings_are_disjoint_and_reported`) échoue au premier passage puis passe seul ; Ruff 0 erreur, `git diff --check` propre. | Révision ciblée de D-38 : l'overlay est autorisé uniquement dans l'onglet `Démonstration`, jamais dans `Trajectoires`. Aucune frame, aucun crop ni biométrie dans les cinq vues analytiques ; aucun calcul, artefact ou KPI modifié. L'overlay ne prouve ni justesse du tracking, ni Re-ID, ni comptage client. `README.md` et `PROJECT_MAP.md` mis à jour avec l'accord explicite de l'auteur. Détail : §1.40. |

### 7.3 Dépendances externes restantes (hors contrôle du sprint)

> Aucune ne bloque la démo : le produit tourne et se démontre avec les actifs livrés.

| # | Dépendance | Impact | Qui |
|---|---|---|---|
| 1 | **Heure exacte de la soutenance** le 2026-11-08 | Conditionne le tampon S9, pas le produit | Auteur / école |
| 2 | **Comptage manuel E1** (40 frames) | E1 reste indicative et non exécutée ; E2–E5 sont automatisées | Auteur |
| 3 | **Dataset v2** utilisé par le notebook | Les métriques du notebook ne sont pas rattachables au zip v1 livré ; elles restent `same_clip` | Auteur |
| 4 | **V02/V03 non exploitées par le pipeline produit** | Le produit reste mono-clip ; le benchmark détection V03 est séparé (§1.9) | Auteur |
| 5 | **Pas de frames positives vierges pour le modèle fourni** | 127 des 197 images de test V03 sont dans son export d'entraînement ; les 70 restantes ne portent que 6 boîtes (§1.10, D-17) | Auteur |
| 6 | **Écart de domaine V03 confirmé par le réentraînement** | Le modèle réentraîné sur 135 images fait 0,852 / 0,372 sur V03 contre 0,911 / 0,594 pour `best.pt` (§1.12, D-19) ; toute amélioration exigerait des annotations V03, hors périmètre | Auteur |
| 7 | **Vérité terrain MOT pour MS3** | IDF1/MOTA/IDSW/Frag restent `PENDING` ; l'outillage, le manifeste et la reproductibilité ±1 % sont livrés (§1.13, D-20) | Auteur |
| 8 | **Comptage manuel des entrées pour MS4** | Le contrôle 5 min / ≤ 5 % reste `PENDING` ; les artefacts, invariants et l'outil de comparaison sont livrés (§1.14, D-21) | Auteur |
| 9 | **Paires Re-ID same-camera annotées pour MS5** | Rank-1/mAP/précision/rappel restent `PENDING` ; descripteurs, linkage, visites et outil d'évaluation sont livrés (§1.15, D-22) | Auteur |
| 10 | **Étiquettes d'engagement M3 pour MS6** | AUC et Brier restent `PENDING` ; `observations.parquet`, les 17 invariants, l'accord et l'outil de calibration sont livrés (§1.16, D-23) | Auteur |
| 11 | **Vidéo de 1 h, rendu navigateur et signature MS7** | La performance est prouvée sur artefacts tuilés (`synthetic_1h_scale`) et les 6 vues sont testées headless ; la vraie vidéo de 1 h, la peinture navigateur et la signature de `docs/MS7_ACCEPTANCE.md` restent `PENDING` (§1.17, D-24, §1.40, D-49) | Auteur |

Décisions closes : M3 et formules (D-07), stratégie Strangler (D-05), périmètre legacy (D-06), planning (D-08), environnement (D-09), dataset mono-vidéo (D-10), périmètre `same_clip` (D-11), Anaconda (D-12), Git (D-13), benchmark externe de détection (D-14), re-split `dataset_v2` en distribution (D-15), split par vidéo (D-16), modèle externe non adopté (D-17), protocole d'adoption (D-18), réentraînement rejeté (D-19), protocole d'évaluation tracking (D-20), sémantique spatiale MS4 (D-21), Re-ID same-camera comme extension (D-22), M3 `observations.parquet` et garde `u_max` (D-23), dashboard en deux couches et portée synthétique MS7 (D-24), poids `best.pt` et zones duales (constatés le 2026-11-05).

---

## 8. Risques principaux

| Risque | Probabilité | Impact | Mitigation |
|---|---|---|---|
| Absence d'annotations | **Certaine** (confirmé le 2026-11-04) | Élevé | Annoter un sous-ensemble stratifié ; budget et outil à définir ; ajuster les cibles ; baseline zero-shot documentée. |
| Pas de GPU local | Certaine | Moyen | Entraînement Colab ; CPU pour l'inférence offline ; fallback pré-entraîné. |
| Produit mono-vidéo (V01) alors que trois vidéos sont disponibles | **Certaine** | Moyen | Limite affichée ; le détecteur est évalué sur V03 via le split par vidéo (§1.9) ; aucune revendication pipeline cross-vidéo. |
| Dette du prototype legacy (bugs, absence de tests, Re-ID historiquement non reproductible) | Élevée | Élevé | Baseline MS0 ; portage sélectif §3.7 ; tests unitaires ; ne pas corriger en place hors D-25/D-26. Déterminisme corrigé (D-26) ; justesse d'identité non prouvée faute de GT MOT. |
| Dérive de périmètre (LRP, RTSP/webcam) | Moyenne | Moyen | Retrait du produit, conservation dans `legacy/` ; scope §6 opposable. |
| Re-ID cross-camera impossible | Certaine | Moyen | Périmètre same-camera explicite ; `PENDING` tracé. |
| M3 mal spécifié | **Faible** | Moyen | Spec et formules figées (D-07), implémentées et testées (D-23) : 17 invariants, `u_max`, accord mesuré. Risque résiduel : calibration AUC/Brier `PENDING` sans étiquettes. |
| Dashboard perçu comme temps réel ou comme mesure d'intention | Moyenne | Moyen | Lecture seule, avertissements `same_clip` et « engagement observé ≠ intention d'achat » ; aucun recalcul, aucune inférence. Performance prouvée sur artefacts synthétiques d'échelle 1 h ; vraie vidéo 1 h et rendu navigateur restent `PENDING` et affichés comme tels (D-24). |
| PII exposée par le dashboard | Faible | Élevé | Aucune vidéo, aucun crop, aucun visage ni descripteur biométrique ; garde de colonnes interdites et tests dédiés (§1.17). |
| Dérive de versions | Moyenne | Moyen | `conda list --explicit` + `pip freeze`, manifeste, poids hashés. |
| Licence AGPL | Moyenne | Élevé | Décision juridique avant industrialisation ; prototype recherche assumé. |
| Confidentialité CCTV | Moyenne | Élevé | Pas de visage/démographie ; pseudonymisation ; pas de crops persistés ; DPIA. |
| Codec illisible | Faible | Moyen | Probe OpenCV ; transcodage FFmpeg optionnel. |
| Disque insuffisant | Moyenne | Moyen | Installation et caches sur D: uniquement ; `TEMP`/`TMP` redirigés ; `pip cache purge` + `conda clean --all` après install ; libérer ≥ 25 Go. |
| **Fuite train/test** (modèle entraîné sur la vidéo de démonstration) | **Élevée** | **Élevé** | Split temporel 70/30 ou mention explicite « en échantillon » (§0.7) ; comparaison avec `yolo11n` COCO. |
| **Re-split `dataset_v2` par blocs** (toutes vidéos dans train/val/test, blocs adjacents à ~3 s) | **Élevée** | **Élevé** | Étiqueter les métriques `dataset_v2` comme « en distribution mêlée » ; ne pas les présenter comme une généralisation ; conserver E6/V03 comme référence cross-vidéo ; utiliser le split par vidéo §1.9 pour tout ré-entraînement. |
| **Sprint trop court** (3 jours ouvrés) | **Certaine** | Élevé | Périmètre §0.2 gelé ; lignes de coupe §0.4 décidées à l'avance ; gel du code vendredi 20:00. |
| Re-ID absente → compteur ambigu | Certaine | Moyen | Nommer `n_tracks`, jamais « visiteurs uniques » ; afficher la limite dans le dashboard (§2.3). |

---

## 9. Règles de collaboration

- Aucune fonctionnalité hors section 6 sans approbation écrite.
- Toute ambiguïté bloquante est remontée immédiatement ; aucune hypothèse silencieuse.
- Chaque milestone se termine par une démonstration reproductible et des critères binaires.
- Les métriques non mesurables sont déclarées `PENDING`, jamais inventées.
- Le dashboard affiche toujours la qualité des données et les limites sémantiques.

---

## Annexe A — Registre de clôture (anciens PENDING / ORPHAN)

| ID | Statut | Clôture |
|---|---|---|
| PENDING-01 | externe | Une seule vidéo livrée ; mono-clip assumé, §7.3 #4. |
| PENDING-02 | externe | Aucune annotation ; E1 indicative non exécutée, §7.3 #2 ; aucune métrique inventée. |
| PENDING-03 | **clos** | Couche duale migrée dans `config/zones.json` ; `validate-zones` OK (6 zones, 634×360). |
| PENDING-04 | **clos** | Cible M3 et formules validées (D-07), implémentées et testées. |
| PENDING-05 | **clos** | Re-ID hors périmètre v1 (same et cross), §3.5, §6. |
| PENDING-06 | **clos** | Date connue : 2026-11-08 ; seule l'heure reste externe (§7.3 #1). |
| PENDING-07 | **clos** | Entraînement Colab effectué ; `models/best.pt` présent et hashé. |
| PENDING-08 | **clos** | Python 3.13.18 via conda sur D: (D-12) ; Git 2.56.0 installé le 06/11 (D-13), SHA-256 conservé pour les artefacts. |
| PENDING-09 | **clos** | Option A — Strangler (D-05) ; legacy conservé comme baseline, paquet `src/shopsight/`. Correction ciblée des métriques en 2026-11-15 (D-25). |
| PENDING-10 | **clos** | LRP et RTSP/webcam retirés du produit (D-06), conservés dans `legacy/`. |
| PENDING-11 | externe | Dataset mono-vidéo acté (D-10), §7.3 #4. |
| PENDING-12 | **clos** | `models/best.pt` présent (5,48 Mo, SHA-256 `A097EC74…`), modèle par défaut. |
| PENDING-13 | externe | Zip v1 / notebook v2 ; métriques étiquetées `same_clip`, §7.3 #3. |
| PENDING-14 | **clos** | Fuite de clip assumée et affichée : `evaluation_scope = "same_clip"` (D-11). |
| ORPHAN-01 | **clos** | Legacy extrait sous `legacy/cctv_heatmap/`, non modifié à l'extraction ; correction ciblée des métriques le 2026-11-15 (D-25) ; dépôt Git initialisé le 2026-11-06 (branche `development`) + SHA-256 des artefacts. |
| ORPHAN-02 | **clos** | Verrou Word ignoré, hors artefact projet. |
| ORPHAN-03 | **clos** | OpenCV suffit ; FFmpeg non nécessaire. |
| ORPHAN-04 | **clos** | Pas de CUDA ; inférence CPU, entraînement Colab. |
| ORPHAN-05 | risque | AGPL-3.0 : décision juridique avant industrialisation (§8), hors sprint. |
| ORPHAN-06 | risque | Windows 10 EOL : dev isolé uniquement (§8), hors sprint. |
| ORPHAN-07 | **clos** | Legacy conservé comme baseline non maintenue ; produit réécrit et testé. |
| ORPHAN-08 | **clos** | Archive `.rar` extraite ; aucun renommage du fichier source. |
