# ShopSight AI

Analyse **offline** de l'engagement client par zone a partir d'une video CCTV :
detection + tracking des personnes, affectation a deux couches de zones, fusion
d'evidences (M3), artefacts auditables et dashboard de restitution.

Prototype de soutenance (Master 2). Il remplace le prototype legacy
`cctv_heatmap` conserve dans `legacy/`. Trois corrections **ciblees** du legacy
ont ete autorisees apres MS7 : la coherence arithmetique des metriques (D-25,
`PROJECT_MAP.md` §1.18), la suppression de l'horloge murale du Re-ID (D-26,
§1.19) et la separation du personnel par zone designee (D-31, §1.24). Le produit
livre reste `src/shopsight/`.

> **Note « temps reel » :** le produit est un **traitement batch** d'une video
> enregistree, pas un flux. Sur la machine de demonstration (CPU 2 cœurs), le
> clip de 98 s est traite en 280 s, soit 0,35x le temps reel. Le dashboard
> restitue ensuite les artefacts. Aucune promesse de streaming. Une
> **demonstration live separee** existe (`scripts/live_preview.py`, §3.11) :
> elle est hors produit, non evaluee, sans artefacts et sans revendication de
> temps reel.

---

## 1. Ce que le produit fait

| Etape | Entree | Sortie |
|---|---|---|
| Validation | video + `zones.json` | coherence resolution, FPS, empreintes SHA-256 |
| Perception | frames | tracks de personnes (YOLO11 + ByteTrack) |
| Spatial | tracks | zones fonctionnelle et commerciale, segments de visite |
| M3 | segments | score pondere + fusion Dempster-Shafer (croyance, plausibilite, conflit) |
| Restitution | artefacts | heatmap, overlay annote, dashboard Streamlit 5 onglets |

**Ce qu'il ne fait pas (assume et affiche dans le manifeste) :**

- pas de Re-ID : `n_tracks` n'est **pas** un nombre de visiteurs uniques ;
- une seule video source : aucune generalisation a un autre magasin ;
- evaluation `same_clip` : le modele a ete entraine sur des frames du meme clip ;
- pas de generalisation du pipeline complet : E6 (§1.2) et le split par video (§1.4)
  ne mesurent que le detecteur ; `dataset_v2` (§1.3) est en distribution melangee ;
- calibration metrique **optionnelle** (`--ppm`) : sans elle, aucune distance en
  metres n'est produite ; une valeur unique ne corrige pas la perspective ;
- aucune annotation MOT : pas de MOTA/IDF1/HOTA ;
- aucune analyse demographique ni reconnaissance faciale ;
- aucune identification de personne : le personnel est detecte par une
  **heuristique de zone** (`employee_zone`, ex. `caisse`), pas par recon-
  naissance ; un client traversant la caisse peut etre classe employe (§1.15).

### 1.1 Resultats mesures (run de reference `20261105T090422Z_171ff1`)

| Mesure | Valeur |
|---|---|
| Video | 1283 frames, 98,0 s, 634x360 @ 13,09 fps |
| Debit | 4,58 fps, **280,15 s** (0,35x le temps reel) |
| Detection | **97 tracks**, 14 586 observations |
| Segments de visite | 254 par couche (fonctionnelle, commerciale) |
| M3 | 220 visites : **68 engagees**, 128 non engagees, 24 indecises |
| Taux d'engagement | **34,69 %** global |
| Par zone (commerciale) | `point_de_vente` **42,6 %**, `zone_produits` **28,6 %**, `sas_entree` **11,1 %** |
| Coherence interne (E2) | **17/17** controles verts, ecart dwell agrege 0,00 s |
| Reproductibilite (E3) | **9/9** artefacts identiques entre deux runs, 0 ecart |
| Ablation M3 (E5) | accord pondere/DST 0,891 ; accord consensus/DST 0,918 ; indecis 15,5 % / 19,1 % |
| Garde M3 `u_max` | 0,50 ; ignorance max observee 0,0689 ; **0** decision changee |
| Baseline legacy | 85 min 05 s pour le meme clip (run pre-correction), soit **~18x plus lent** ; correction ciblee D-25 |

Le detail des experiences E1-E5 et le manifeste sont dans `runs/<run_id>/`
(`evaluation/evaluation.md` pour E1/E2/E4/E5, `evaluation/reproducibility.md`
pour E3). E1 (comptage manuel) reste indicative et non executee : aucune
annotation humaine n'est fournie.

### 1.2 Benchmark externe de detection (dataset 3 videos, E6)

Un dataset LabelMe de 3 videos a ete audite et converti le 2026-11-06. Il a ete
remplace le 2026-11-07 par `dataset_v2` (§1.3) ; les mesures ci-dessous restent
l'historique E6. Il sert de benchmark **de detection uniquement** ; il ne change pas
la portee `same_clip` du pipeline produit.

| Split | Video | Images | Boites | Personnes/frame |
|---|---|---:|---:|---:|
| train | V02 | 61 | 244 | 4,0 |
| val | V01 (`HD_CCTV`) | 99 | 1 330 | 13,4 |
| test | V03 (autre video) | 144 (+69 negatives) | 176 | 1,2 |
| **Total** | | **304** | **1 750** | |

Conversion : `scripts/prepare_dataset.py` (LabelMe -> YOLO, `--missing skip|negative|error`).
Sortie verifiee : 304 images, 1 750 boites, **0 ligne invalide** ; archive Colab
`data/processed/yolo_person.zip` (45,11 Mo).

Resultats de `models/best.pt` sur ce benchmark (`yolo val`, CPU) :

| Split | Video | P | R | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| val | V01 (meme clip) | 0,858 | 0,819 | 0,846 | 0,464 |
| test | V03 (autre video) | 0,986 | 0,805 | **0,915** | **0,558** |

Lecture : V03 est vue pour la premiere fois et obtient mAP50 0,915 ; V01 est plus
dense (13,4 personnes/frame, boites medianes 1,28 % contre 9,7 % sur V03), donc les
deux mAP ne sont pas directement comparables. Les 69 images V03 sans JSON sont des
negatifs (42 sans detection, 27 avec une detection faible sur une boite statique
identique). **Portee :** E6 mesure le detecteur, pas le tracking ni M3 ; aucune
generalisation du pipeline complet n'est revendiquee (`evaluation_scope = "same_clip"`).
Le modele n'est pas remplace avant la soutenance : le train ne contient que 61 images.

### 1.3 Re-split dataset_v2 (2026-11-07)

`dataset/` (LabelMe, 373 frames) a ete remplace par `dataset_v2/` (YOLO, 343 images)
avec un split par blocs : `block = 10`, `gap = 2`, `seed = 238`, 30 frames retirees.
Les trois videos sont melangees dans train/val/test.

| Split | Images | Labels | Boites | V01 / V02 / V03 |
|---|---:|---:|---:|---|
| train | 239 | 194 | 1 002 | 55 / 39 / 145 |
| val | 52 | 41 | 336 | 18 / 8 / 26 |
| test | 52 | 44 | 265 | 18 / 8 / 26 |
| **Total** | **343** | **279** | **1 603** | **91 / 55 / 197** |

- 279 labels identiques aux anciens ; 64 images V03 sans label = negatifs deja audites ; 0 doublon, 0 ligne invalide.
- **Limite majeure :** les blocs adjacents d'une meme video sont separes d'environ 3 s et tombent dans des splits differents. Les memes personnes et le meme fond peuvent chevaucher train/val/test : ce n'est **pas** un split independant. V03 n'est plus un holdout (145 images en train).
- `data.yaml` corrige en chemins relatifs (le fichier fourni pointait vers un chemin absolu externe).
- Archive Colab prete : `data/processed/yolo_person_v2.zip` (51,37 Mo, 343 images, 279 labels).

Mesure du modele actuel (`best.pt` inchange) sur ce split :

| Split | Images | Boites | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| val | 52 | 336 | 0,902 | 0,793 | 0,836 | 0,463 |
| test | 52 | 265 | 0,813 | 0,800 | 0,861 | 0,504 |

Ces chiffres sont **en distribution melangee** et ne remplacent pas E6 (V03 isole,
0,915) : ils ne prouvent pas la generalisation du pipeline. Recommandation inchangee :
ne pas remplacer `best.pt` avant la soutenance. Un futur re-entrainement cross-video
doit garder V03 hors de `train` (split par video).

### 1.4 Split par video (2026-11-07)

Un split **par video** a ete construit a partir des memes 343 images, pour un futur
reentrainement avec evaluation cross-video honnete :

- `test` = **V03 entier** : 197 images, dont 133 annotees (163 boites) + 64 negatifs ;
- `val` = **fin temporelle de V01** : 18 images (indices 1027-1274), 200 boites ;
- `train` = debut de V01 + **V02 entier** : 128 images (73 + 55), 1 240 boites.

| Split | Images | Labels non vides | Negatifs | Boites |
|---|---:|---:|---:|---:|
| train | 128 | 128 | 0 | 1 240 |
| val | 18 | 18 | 0 | 200 |
| test | 197 | 133 | 64 | 163 |
| **Total** | **343** | **279** | **64** | **1 603** |

Chaque image a un fichier `.txt` ; les 64 negatifs V03 sont des fichiers vides
explicites. Le generateur `scripts/build_video_split.py` (teste) reproduit a
l'identique les 343 images, les 343 labels et `data.yaml` du split existant.
Archive Colab : `data/processed/yolo_video_split.zip` (51,39 Mo, 343 images,
343 labels).

`best.pt` inchange sur ce split :

| Split | Video | Images | Boites | P | R | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|
| val | fin de V01 (meme camera) | 18 | 200 | 0,863 | 0,820 | 0,876 | 0,507 |
| test | **V03 (autre video)** | 197 | 163 | 0,992 | 0,812 | **0,912** | **0,558** |

V03 est plus complet que l'ancien E6 (144 images / 176 instances), car les 64
negatifs sont inclus ; les valeurs sont coherentes avec E6 (0,915 / 0,558). `val`
sert au reglage, pas a la generalisation : seul le test V03 est cross-video.
**Ce n'est pas un modele reentraine** : `best.pt` reste le modele de production.
Pour un futur reentrainement, garder ce split (V03 hors de `train`, jamais dans
le reglage) ; ne pas utiliser `dataset_v2` pour une revendication cross-video.

### 1.5 Modele externe evalue, non adopte (2026-11-12)

Un second detecteur a ete fourni avec son **export complet** (dataset annote,
`args.yaml`, `results.csv`, notebook). Il **n'est pas integre** :

- le fichier est octet pour octet le `best.pt` du run `yolo11n_T4_T44` (50 epochs,
  meilleur epoch 47, AdamW), entraine sur **293 images annotees** couvrant V01, V02
  et V03 ;
- **127 des 197 images de test V03 (157 des 163 boites, 96 %) sont des frames de cet
  export**, dont 95 dans son `train` : le 0,994 / 0,758 mesure de la memorisation ;
- sur les 70 images non vues il ne reste que **6 boites positives** (64 negatifs) : le
  nouveau modele y est meilleur (0,995 / 0,582 contre 0,648 / 0,312) mais l'echantillon
  est trop petit pour conclure ;
- son `val` interne (0,888 / 0,648) est adjacent a 100 % au train (meme sequence a
  1 img/s, split aleatoire).

`models/best.pt` reste le modele de production et les dossiers fournis restent hors
depot (`.gitignore`). Le reentrainement des 293 images avec la regle du split par
video a ete execute le 2026-11-13 : il ne bat pas `best.pt` sur V03 et n'est pas
adopte (§1.7). Detail, audit et decision : `PROJECT_MAP.md` §1.10, D-17.

### 1.6 Split 293 pret pour le reentrainement d'adoption (2026-11-12)

Le split §1.9 applique aux 293 images de l'export est **construit et mesure** ; le
reentrainement a ete execute le 2026-11-13 et **n'est pas adopte** (§1.7).

```powershell
& '.\.venv\python.exe' scripts\build_export_split.py --source dataset --staging data\processed\export_293 --out data\processed\yolo_video_split_293 --resize 640x360
```

- train **135** / val **19** / test **139** ; 1 707 / 317 / 172 boites ; 2 negatifs.
- La preparation renomme les images, convertit 2 046 polygones en boites, ecarte
  8 objets de classes 1/2, supprime 24 doublons et **ramene les JPEG etires en
  512x512 a 640x360** (sans cela `best.pt` tombe de 0,911 a 0,439).
- Baseline a battre, `best.pt` sur les **memes 139 images** : **0,911 / 0,594**
  (mAP50 / mAP50-95) ; `val` 0,731 / 0,479.
- Archive Colab prete : `data/processed/yolo_video_split_293.zip` (35,73 Mo).
  Procedure d'entrainement et de comparaison : `PROJECT_MAP.md` §1.11, D-18.
- Attention au fichier envoye : le `best.pt` de reference est **`models/best.pt`**
  (5 484 506 octets, SHA-256 `a097ec74…47d98b`). `yolo11n_person_conf050.pt`
  (5 505 626 octets, `runs/yolo11n_T4_T44`) est le modele externe non adopte : le
  notebook rejette toute baseline dont le SHA-256 differe.
- Notebook pret a executer : `notebooks/train_export_video_split.ipynb` (T4). Il
  verifie le split (135/19/139), copie le dataset en local, entraine avec les
  hyperparametres de D-18, compare les deux modeles sur les memes 139 images,
  ecrit `verdict.json` et sauvegarde les artefacts dans Drive.
- Cout mesure : **151 s/epoch** sur CPU local (2 coeurs), soit ~2 h 05 pour
  50 epochs ; **123 s** pour 48 epochs sur T4. Colab est la voie nominale.

### 1.7 Reentrainement 293 execute, non adopte (2026-11-13)

Run `yolo11n_export_video_split` sur T4, protocole D-18 : **48/50 epochs** (arret
anticipe, meilleur epoch 28), 123 s. Evaluation sur **les memes 139 images** :

| Modele | Split | P | R | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| `best.pt` | val | 0,961 | 0,630 | 0,731 | 0,479 |
| nouveau | val | 0,896 | 0,669 | 0,803 | 0,540 |
| `best.pt` | test V03 | 0,946 | 0,855 | **0,911** | **0,594** |
| nouveau | test V03 | 0,902 | 0,799 | 0,852 | 0,372 |

Le nouveau modele **progresse en `val`** (meme distribution que 74 des 135 images
d'entrainement) mais **regresse sur V03** : mAP50 −0,059, surtout **mAP50-95 −37 %**.
Il trouve encore les personnes mais localise mal : c'est un ecart de domaine, pas un
sous-entrainement (arret anticipe a l'epoch 48, plateau depuis l'epoch 28).

Conclusion : **`models/best.pt` reste en production**, les poids du run ne sont pas
adoptes. Le 0,994 / 0,758 du modele externe est bien de la memorisation : la
generalisation honnete du meme export est **0,852 / 0,372** (§1.6). Detail, artefacts
et SHA-256 : `PROJECT_MAP.md` §1.12, D-19.

### 1.8 Tracking ByteTrack et evaluation MOT (2026-11-13)

MS2 est valide. MS3 rend le tracking auditable et fournit l'outillage de mesure,
sans inventer les scores qui exigent une verite terrain absente.

- `src/shopsight/perception/tracker.py` valide les sept cles ByteTrack, hashe le
  fichier et convertit `track_buffer` avec le FPS effectif. Configuration epinglee
  `config/bytetrack.yaml` : `track_buffer 26` = **1,986 s** a 13,09 fps, SHA-256
  `f1b0c21c…857197`.
- chaque `manifest.json` contient un bloc `tracking` : chemin, SHA-256, parametres
  resolus, buffer en secondes, point de pied et `metrics_status`.
- `src/shopsight/tracking_metrics.py` implemente CLEAR-MOT et IDF1 purs (MOTA,
  MOTP, IDSW, IDSW %, IDF1/IDP/IDR, Frag). Les cas sans annotation valent `None`,
  jamais zero.
- `scripts/evaluate_tracking.py` mesure contre un `gt.txt` MOTChallenge ; sans GT
  il ecrit un rapport **`PENDING`** (`metrics: null`) et sort en code 2. Le mode
  `--repro A B` compare deux runs a ±1 %.

Reproductibilite, verdict `PASS` sur deux paires independantes :

| Paire | Frames | `n_tracks` | `n_observations` | Ecart max |
|---|---:|---:|---:|---:|
| prefixe V01, deux runs neufs | 120 | 19 / 19 | 1 497 / 1 497 | **0,0 %** |
| E3, clip complet | 1 283 | 97 / 97 | 14 586 / 14 586 | **0,0 %** |

La porte metrique **IDF1 ≥ 0,65 / MOTA ≥ 0,60 / IDSW ≤ 15 %** reste **`PENDING`** :
les annotations disponibles sont des boites de detection sans identites. HOTA est
egalement `PENDING` (non implemente, hors porte). Specification d'annotation,
commandes et detail : `PROJECT_MAP.md` §1.13, D-20.

### 1.9 Indicateurs spatiaux et controle manuel (2026-11-13)

MS3 est livre. MS4 rend les indicateurs spatiaux auditables et ajoute les deux
artefacts manquants.

- `src/shopsight/spatial/` remplace `spatial.py` : `zones.py` (affectation,
  hysteresis) et `indicators.py` (segments, dwell, flux, evenements, evidences).
- `events.parquet` : un `enter` par visite ; `exit` seulement si le track est
  observe ensuite dans un autre etat ; `gap` si reapparition dans la meme zone ;
  `end_of_clip` si le track s'arrete dans la zone, sans inventer de sortie.
- `flow_matrix.parquet` : flux zone -> zone en format long, `OUTSIDE` pour
  l'exterieur, `share_from_origin` = part des sorties de l'origine.
- `scripts/audit_spatial.py` recalcule les invariants et compare un comptage
  manuel (`layer,zone_id,entries`) a 5 % pres sur un clip >= 5 min. Sans CSV :
  `PENDING`, code 2 ; clip trop court ou CSV invalide : `ERROR`.

Invariants verifies sur un run V01 de 120 frames (non versionne) :

| Invariant | Valeur |
|---|---|
| `enter` = `n_visits` par couche | 23 = 23 |
| flux total = segments | 23 = 23 |
| dwell <= duree du track + 1 frame | 0 violation |
| heatmap brute = `n_points` = `n_observations` | 1 497 = 1 497 = 1 497 |
| `sum(share_from_origin)` = 1 | 0 violation |

Le controle manuel **5 min / ecart <= 5 % sur les entrees** reste **`PENDING`** :
aucun comptage humain n'existe. Protocole et commande : `PROJECT_MAP.md` §1.14,
D-21. Aucune distance n'est exprimee en metres.

### 1.10 Re-ID same-camera et linkage post-hoc (2026-11-14)

MS4 est livre. MS5 chaine des tracklets fragmentes en visites, sans jamais
revendiquer une identite de personne.

- `perception/reid.py` : descripteur **histogramme HSV** sur 3 bandes
  horizontales, 1 152 dimensions, L2-normalise. Seuls les crops de largeur
  >= 32 px et de confiance >= 0,5 sont retenus ; aucun crop n'est stocke.
- `perception/linkage.py` : une arete exige un ordre temporel strict, un gap
  dans `[0,5 s ; 600 s]`, une distance normalisee <= 0,5 et un cosinus >= 0,75.
  Le matching est glouton : un successeur et un predecesseur au plus, aucun
  cycle, aucun chevauchement temporel.
- Le pipeline ecrit `reid.parquet`, `links.parquet`, `visits.parquet` et un bloc
  `reid` dans le manifeste (`n_links`, `n_visits`, `link_rate`,
  `metrics_status = "PENDING"`, `cross_camera_status = "PENDING"`).
- `scripts/evaluate_reid.py` produit Rank-1, mAP, precision et rappel sur un CSV
  `track_a,track_b,label` (>= 100 paires, positifs et negatifs). Sans paires :
  `PENDING`, `metrics = null`, code 2.

Runs reels V01 (non versionnes) :

| Run | Tracklets | Descripteurs | Liens | Visites | `link_rate` |
|---|---:|---:|---:|---:|---:|
| 120 frames | 19 | 17 | 0 | 19 | 0,0 |
| clip complet | 97 | 77 | 15 | 82 | 0,154639 |

Invariants du clip complet : couverture de toutes les tracklets, aucun
chevauchement, un successeur/predecesseur au plus, aucun cycle, et
`sum(n_observations) = 14 586`. Les compteurs M3 sont **identiques a MS3/MS4**
(68 engages / 196 decides, taux 0,3469).

L'evaluation par paires reste **`PENDING`** : aucune paire annotee n'existe, donc
aucune precision d'identite n'est revendiquee. Le `link_rate` mesure la
fragmentation reconstituee. Le cross-camera reste hors perimetre v1 et
**`PENDING`**. Protocole : `PROJECT_MAP.md` §1.15, D-22.

### 1.11 M3 : score pondere vs Dempster-Shafer (2026-11-14)

MS5 est livre. MS6 compare deux lectures sur les **memes** evidences et expose
l'incertitude au lieu de la masquer.

- `fusion/` remplace le module plat : `m3.py` porte masses, Dempster et
  decisions ; `__init__.py` conserve `from shopsight.fusion import ...`.
- `observations.parquet` (24 colonnes) devient le contrat M3 canonique :
  `observation_id` stable, `visit_id`, indices `T/D/V`, score pondere et sa
  decision, masses, `Bel/Pl/U/K`, decisions `E/not_E/undecided`, accord.
  `engagement.parquet` reste ecrit pour le dashboard et l'ablation E5.
- Garde `u_max = 0,50` : aucune decision ferme si `U > u_max`. Sur le clip
  complet, `U` plafonne a 0,0689, donc **aucune** decision n'est modifiee.
- `scripts/evaluate_m3.py` verifie **17 invariants** et mesure l'accord. Sans
  CSV `observation_id,label`, AUC et Brier restent `null` et la calibration
  est **`PENDING`** ; avec >= 50 etiquettes des deux classes, les deux mesures
  sont rapportees, sans porte de qualite inventee.

Runs reels V01 (non versionnes) :

| Run | Observations | DST `E / not_E / indecises` | Score pondere `E / not_E / indecises` | Accord | `U` max |
|---|---:|---|---|---:|---:|
| 120 frames | 38 | 2 / 30 / 6 | 0 / 34 / 4 | 0,8421 | 0,0557 |
| clip complet | 220 | 68 / 128 / 24 | 50 / 136 / 34 | **0,8909** | 0,0689 |

Sur le clip complet : 196 `agree`, 22 `partial`, 2 `disagree`, conflit moyen
0,4209 (max 0,6579), 17/17 invariants. Ces chiffres mesurent la **coherence
interne** de deux heuristiques, pas leur justesse terrain. Protocole :
`PROJECT_MAP.md` §1.16, D-23.

### 1.12 Dashboard analytique (2026-11-14)

MS6 est livre. MS7 restitue les artefacts dans une GUI Streamlit locale, sans
relancer le pipeline.

- `dashboard/data.py` : chargement tolerant aux artefacts absents ou corrompus,
  filtres `video_id`/couche/categorie/zone/decision/accord, repli M3
  (`observations.parquet` -> `engagement.parquet` avec les memes fonctions que
  le pipeline), compteurs d'accord, lecture de la heatmap brute et detection de
  colonnes PII.
- `dashboard/app.py` : cinq vues **Synthèse, Zones, Heatmap, Trajectoires,
  Preuves M3**. La barre laterale filtre d'abord par `video_id`, puis par run.
  La Synthèse répartit les indicateurs en sections « Volume et traitement »,
  « Engagement et réconciliation », « Personnel (heuristique de zone) » et
  « Preuves M3 » ; les filtres des autres vues sont alignés et les paires
  libellé/valeur remplacent les dictionnaires Python bruts (D-33).
- Chaque vue affiche un etat vide explicite. L'alerte sur les artefacts absents
  reste visible ; les deux bandeaux concepts (`same_clip` et « engagement
  observé ≠ intention d'achat ») ont été retirés de l'en-tête (D-33), la portée
  restant consultable dans « Qualité, limites et traçabilité ». Aucune image
  brute de personne, aucun crop, aucune PII.
- `scripts/bench_dashboard.py` tuile un run reel court jusqu'a 1 h et execute
  le script complet via `streamlit.testing.v1.AppTest`.

Performance mesuree (run V01 complet tuile x37) :

| Mesure | Valeur |
|---|---:|
| Duree synthetique | **3 625,678 s** (1 h 00 min 25 s) |
| Tracks / observations | 539 682 / 8 140 |
| Premier passage (froid) | 2,4346 s |
| Cache chaud, mediane | **0,4427 s** |
| Cache chaud, maximum | **0,4566 s** (< 2 s) |
| Vues executees sans exception | 5 / 5 |

La portee est **`synthetic_1h_scale`** : aucune inference, aucune video de 1 h
reelle, aucun rendu navigateur. Ces deux derniers points et la signature de
`docs/MS7_ACCEPTANCE.md` restent **`PENDING`**. Protocole :
`PROJECT_MAP.md` §1.17, D-24.

### 1.13 Revendications : ce qui est mesure, ce qui ne l'est pas (2026-11-15)

Le registre complet et opposable est `PROJECT_MAP.md` §1.21 (D-28). Resume :

| Revendication | Statut | Preuve |
|---|---|---|
| Detection cross-video V03 | **revendiquee** | 0,911 mAP50 / 0,594 mAP50-95 sur 139 images disjointes |
| Generalisation du pipeline complet | **non revendiquee** | pipeline execute sur V01 seulement ; metriques `same_clip` |
| Modele externe `yolo11n_person_conf050.pt` | **non revendique, contamine** | 96 % des boites V03 vues ; meme export sans recouvrement : 0,852 / 0,372 |
| Justesse d'identite (MOT) | **non mesuree, `PENDING`** | aucune GT MOT ; `metrics = null` ; aucun MOTA/IDF1 |
| Re-ID same-camera | **non mesuree, `PENDING`** | aucune paire annotee ; `link_rate` != exactitude |
| Identite de personne / biometrie | **hors perimetre** | aucun visage, aucun descripteur biometrique |
| Calibration M3 (AUC/Brier) | **non revendiquee, `PENDING`** | pas de labels d'engagement ; `metrics = null` |
| Dashboard 1 h | **revendiquee sur artefacts synthetiques** | mediane 0,4427 s, max 0,4566 s |
| Demonstration live (`scripts/live_preview.py`) | **hors produit, non evaluee** | aucun artefact, watermark `DEMO LIVE - NON EVALUEE`, aucun debit revendique |
| Reproductibilite legacy | **revendiquee** | deux runs byte-identiques, trois SHA-256 |
| Classification du personnel (`employee_zone`) | **heuristique, non revendiquee comme identite** | une piste observee en zone designee (caisse) est classe employe ; aucune verite terrain, aucun visage ni descripteur biometrique |

Le determinisme et la coherence arithmetique ne prouvent pas la justesse. Une
mention de « generalisation » ou de « justesse d'identite » ne peut etre ajoutee
qu'apres la mesure correspondante (video non vue annotee, GT MOT, paires Re-ID).
`models/best.pt` reste le modele de production ; le modele externe n'est pas
adopte.

### 1.14 Port cible depuis le zip externe (2026-11-16)

L'archive `cctv_heatmap_corrige(5).zip` a ete **reevaluee puis rejetee** comme
base de code : elle echoue en cp1252 (`main.py` imprime `=` Unicode), sa
configuration ByteTrack omet `fuse_score`, son `UniqueIdGuard` reecrit des
identifiants valides, son compteur de zone reste perime apres une absence, et
elle divise par un `pixels_per_meter = 100` par defaut pour produire des
`distance_m` non calibres. Le legacy reste donc fige comme baseline (D-29).

Trois idees seulement ont ete portees dans `src/shopsight/`, avec tests :

| Apport | Comportement produit | Refus explicite |
|---|---|---|
| Hysteresis temporelle de zone | `zone_enter_frames = 3`, `zone_exit_frames = 3`, comptes sur les **observations traitees** | une entree non confirmee reste hors zone ; aucune visite fantome de bord |
| Revisite seuillee | `zone_min_revisit_absence_s = 3.0` (temps video) | une oscillation courte n'est ni visite ni revisite ; `revisits` somme les segments marques |
| Couverture camera `--coverage` | polygone JSON ; points hors couverture rejetes, angles morts grises dans le rendu, compteurs dans `manifest.json` et `heatmap.npz` | sans polygone, la couverture vaut tout le cadre ; aucune extrapolation |
| Distance `--ppm` | `track_metrics.parquet` avec `distance_px` toujours present | sans `--ppm`, la colonne `distance_m` **n'existe pas** ; avec `--ppm`, elle reste une approximation de perspective |

Les distances ignorent les pas inferieurs a `distance_min_step_px = 2` (bruit)
et les sauts superieurs a `2.0` hauteurs de boite (recollage d'identifiant) ;
un trou de tracking n'est jamais comble par une ligne droite. Aucune de ces
mesures ne devient une revendication de qualite : la justesse d'identite et la
generalisation du pipeline restent non revendiquees (§1.13).

### 1.15 Personnel par zone designee (2026-11-18)

La zone `caisse` est desormais **designee pour le personnel** via le flag
`employee_zone` dans `config/zones.json` (et dans `legacy/cctv_heatmap/zones.json`).
La regle est identique dans le produit et dans le legacy :

- des qu'une piste a **au moins une observation confirmee** dans une zone
  `employee_zone`, **toute la piste** est classee employe (un seul changement de
  population par identifiant, jamais frame par frame) ;
- les pistes employes sont **exclues** des compteurs clients, de la heatmap, du
  taux d'engagement, des preuves M3 et des trajectoires du dashboard ;
- un compteur employe **separe** et un score d'engagement moyen sont affiches ;
- `n_tracks`, la colonne `Tracks par zone` et le KPI de reconciliation
  `Tracks detected in the areas` (calcule depuis `observations.parquet`)
  **restent inchanges** : le personnel n'est pas soustrait de ces volumes bruts.

Nouveaux artefacts du run produit :

| Artefact | Contenu |
|---|---|
| `employee_tracks.parquet` | une ligne par `(zone employe, piste)` : observations, dwell, score pondere, croyance, incertitude, decision |
| `zone_metrics_customer.parquet` | indicateurs par zone, personnel exclu (repli sur `zone_metrics.parquet` pour les runs anterieurs) |
| `manifest.employee_zone` | regle, zones designees, `n_tracks`, `n_customer_tracks`, score moyen, `status = "heuristic"`, `ground_truth = false`, liste des vues exclues |
| `manifest.summary` | `n_employees` et `n_customer_tracks` en plus de `n_tracks` |

Les colonnes `is_employee` sont ajoutees a `tracks.parquet`,
`observations.parquet` et `engagement.parquet`. Les runs sans ces colonnes ou
sans les deux nouveaux parquet restent lisibles par le dashboard : aucune valeur
n'est inventee, un avertissement indique que les compteurs de zones incluent le
personnel.

Dans le legacy, les detections employes sont separees **avant** Re-ID, linkage,
metriques et heatmap ; elles conservent leur identifiant brut et sont marquees
`EMP` dans la video annoteee. Un moteur de metriques distinct produit
`employee_metrics_summary.csv` et alimente la section employe du dashboard OpenCV.
Les fichiers de sans flag restent valides (`employee_zone` absent = `false`).

**Limite opposable :** cette classification est une **heuristique de zone**,
pas une reconnaissance de personne. Un client qui traverse la caisse peut etre
classe employe. Aucune verite terrain n'etant annotee, aucune justesse
d'identite n'est revendiquee ; cette ligne du registre (§1.13) reste
`heuristique, non revendiquee`. Detail et decision :
`PROJECT_MAP.md` §1.24, D-31.

### 1.16 KPI de reconciliation « Tracks observés dans au moins une zone » (2026-11-19)

Un second KPI est affiche dans la vue Synthèse, **a cote** de
`Tracks detected in the areas` qui reste inchange (D-31) :

- entree : `observations.parquet` ; sortie : nombre de `track_uid` distincts
  ayant au moins une observation rattachee a une zone valide ;
- zone valide = `layer` **et** `zone_id` renseignes, avec repli sur `zone_name`
  pour les runs anciens sans `zone_id` ; `zone_id = 0` est valide ;
- le comptage est deduplique par piste, le personnel est exclu, et un fichier
  vide donne `0` ; une donnee sans identifiant de piste exploitable affiche
  `n/d` plutot qu'un chiffre invente ;
- **ce KPI n'est pas un nombre de clients uniques** : une piste n'est pas
  necessairement une personne, et la justesse du Re-ID n'est pas mesuree
  (§1.13). Aucun mecanisme de detection, tracking ou Re-ID n'est modifie.

Detail et decision : `PROJECT_MAP.md` §1.25, D-32.

---

## 2. Installation (Windows, sans ecrire sur C:)

Prerequis : Anaconda deja installe, ~4 Go libres sur `D:`.

```powershell
# 1. Environnement conda isole sur D: (Python + pip uniquement)
$env:CONDARC = 'D:\Master2\PFE_STRARTUP_RETAIL2027\.condarc'
& 'C:\ProgramData\anaconda3\Scripts\conda.exe' create -p 'D:\Master2\PFE_STRARTUP_RETAIL2027\.venv' -c conda-forge python=3.13 pip -y

# 2. Dependances applicatives (pip, cache sur D:)
$env:PIP_CACHE_DIR = 'D:\Master2\PFE_STRARTUP_RETAIL2027\.tools\pip-cache'
& '.\.venv\python.exe' -m pip install -r requirements.txt
& '.\.venv\python.exe' -m pip install -e . --no-deps
```

Le fichier `.condarc` du projet redirige `pkgs_dirs` et `envs_dirs` vers `D:`.
Verification : `& '.\.venv\python.exe' -c "import torch, ultralytics, cv2, streamlit; print('ok')"`.

**Verrouillage des versions :** `conda-explicit.txt` (environnement exact) et
`requirements.lock.txt` (`pip freeze`) sont versionnes. Reconstruction :

```powershell
& 'C:\ProgramData\anaconda3\Scripts\conda.exe' create -p '.\.venv' --file conda-explicit.txt
& '.\.venv\python.exe' -m pip install -r requirements.lock.txt
```

---

## 3. Utilisation

### 3.1 Verifier les zones contre la video

```powershell
& '.\.venv\python.exe' -m shopsight validate-zones --video legacy\cctv_heatmap\HD_CCTV.mp4 --zones config\zones.json
```

### 3.2 Lancer un run complet

```powershell
& '.\.venv\python.exe' -m shopsight run `
    --video legacy\cctv_heatmap\HD_CCTV.mp4 `
    --zones config\zones.json `
    --out runs
```

Options utiles : `--stride 2` (sous-echantillonnage), `--max-frames 100` (smoke test),
`--model <chemin>` (defaut : `models\best.pt`, repli automatique sur `models\yolo11n.pt`
puis COCO si absent), `--no-overlay`, `--conf 0.35`, `--device cpu`.

Hysteresis et calibration sont optionnelles :

```powershell
& '.\.venv\python.exe' -m shopsight run `
    --video legacy\cctv_heatmap\HD_CCTV.mp4 `
    --zones config\zones.json `
    --coverage config\coverage.json `
    --ppm 84.0 `
    --zone-enter-frames 3 --zone-exit-frames 3 --zone-min-absence-s 3.0
```

`--coverage` attend un polygone JSON (`[[x, y], ...]` ou `{"polygon": [...]}`)
des pixels reellement visibles. `--ppm` active `distance_m` dans
`track_metrics.parquet` ; sans lui, seules les distances en pixels existent.
Les valeurs par defaut de l'hysteresis sont 3 observations pour l'entree, 3 pour
la sortie et 3,0 s d'absence minimale pour une revisite.

### 3.3 Ouvrir le dashboard

```powershell
& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py
```

Le dashboard lit `runs/<run_id>/manifest.json` et les artefacts ; il ne recalcule rien.
Cinq vues : **Synthese, Zones, Heatmap, Trajectoires, Preuves M3**. La barre laterale
filtre d'abord par `video_id` (runs partageant la meme video), puis par run ; chaque vue
offre les filtres couche, categorie et zone (la vue Preuves M3 ajoute decision et accord).
Par defaut il ouvre le run le plus recent ; pour en imposer un :

```powershell
& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py -- --run runs\20261105T090422Z_171ff1
```

La vue Synthese affiche un compteur employe separe avec son score d'engagement ;
les vues Zones, Preuves M3 et Trajectoires excluent le personnel (§1.15). Un
artefact absent ou illisible affiche un message explicite, jamais un chiffre invente.
Le dashboard ne montre aucune image brute de personne : la heatmap est un agregat de
points de pied. Les avertissements `same_clip` et « engagement observe != intention
d'achat » sont affiches. Pour rejouer le benchmark de performance (artefacts tuiles a
l'echelle 1 h, execution headless) :

```powershell
& '.\.venv\python.exe' scripts\bench_dashboard.py --run runs\<run_id> --out runs\dashboard_bench\ms7
```

Checklist d'acceptation manuelle : `docs/MS7_ACCEPTANCE.md` (signature `PENDING`).

### 3.4 Tests

```powershell
& '.\.venv\python.exe' -m pytest -q
& '.\.venv\python.exe' -m ruff check src tests scripts
```

Etat au 2026-11-19 : **371 tests, 0 echec**, Ruff 0 erreur.

### 3.5 Datasets et evaluation de detection

`dataset_v2/` (YOLO, 343 images, re-split par blocs) est deja converti ; son
`data.yaml` utilise des chemins relatifs et se valide directement :

```powershell
& '.\.venv\python.exe' -c "from ultralytics import YOLO; YOLO('models/best.pt').val(data='dataset_v2/data.yaml', split='test', imgsz=640, device='cpu')"
```

Pour le split **par video** (protocole cross-video, §1.4), reconstruire puis evaluer :

```powershell
& '.\.venv\python.exe' scripts\build_video_split.py --source dataset_v2 --out data\processed\yolo_video_split
& '.\.venv\python.exe' -c "from ultralytics import YOLO; YOLO('models/best.pt').val(data='data/processed/yolo_video_split/data.yaml', split='test', imgsz=640, device='cpu')"
```

Le convertisseur LabelMe reste disponible pour un futur export :
`scripts/prepare_dataset.py --source <dossier_labelme> --out data\processed\yolo_person`.

Un export d'entrainement externe se mesure contre le split par video :

```powershell
& '.\.venv\python.exe' scripts\audit_training_export.py --export '<export>\dataset' --upload-pool 'D:\Master2\dataset' --split data\processed\yolo_video_split --out runs\audit_training_export.json
```

L'audit enchaine export -> pool d'upload (meme radical, suffixe `_jpg.rf.<hash>`
retire) puis pool -> split (SHA-256), et publie le recouvrement, les boites vues et
l'adjacence `train`/`val` de l'export (§1.5).

Le split d'adoption derive de cet export (135/19/139) se reconstruit en une commande,
puis s'evalue avec la baseline `best.pt` :

```powershell
& '.\.venv\python.exe' scripts\build_export_split.py --source dataset --staging data\processed\export_293 --out data\processed\yolo_video_split_293 --resize 640x360
& '.\.venv\python.exe' -c "from ultralytics import YOLO; YOLO('models/best.pt').val(data='data/processed/yolo_video_split_293/data.yaml', split='test', imgsz=640, device='cpu')"
```

Le reentrainement d'adoption se lance hors machine locale, dans
`notebooks/train_export_video_split.ipynb` (Colab T4) : le notebook verifie le split,
entraine, compare les deux modeles et ecrit `verdict.json` (§1.6).

`dataset/`, `dataset_v2/`, `videos/` et `data/processed/` restent hors Git. Les
resultats sont dans `runs/eval_dataset_v2/` et `runs/eval_video_split/` (non
versionnes) ; les valeurs sont au §1.3 et §1.4. Le holdout V03 d'origine reste dans
`data/processed/yolo_person/` pour reproduire E6 (§1.2).

### 3.6 Evaluation du tracking (MS3)

Sans verite terrain, la commande ecrit un rapport `PENDING` (`metrics: null`) et
sort en code 2 : aucun score n'est produit.

```powershell
& '.\.venv\python.exe' scripts\evaluate_tracking.py --gt annotations --pred runs\<id>
```

Avec un `gt.txt` MOTChallenge complet (voir la specification `PROJECT_MAP.md` §1.13) :

```powershell
& '.\.venv\python.exe' scripts\evaluate_tracking.py --gt annotations\gt.txt --pred runs\<id> --out runs\<id>\evaluation\tracking_metrics.json
```

Reproductibilite ±1 % de deux runs de la meme video :

```powershell
& '.\.venv\python.exe' scripts\evaluate_tracking.py --repro runs\<a> runs\<b>
```

### 3.7 Audit des indicateurs spatiaux (MS4)

Sans comptage manuel, le script verifie les invariants internes et ecrit un
rapport `PENDING` (code 2) : aucun ecart n'est invente.

```powershell
& '.\.venv\python.exe' scripts\audit_spatial.py --run runs\<id>
```

Avec un CSV `layer,zone_id,entries` sur un clip continu >= 5 min :

```powershell
& '.\.venv\python.exe' scripts\audit_spatial.py --run runs\<id> --manual annotations\entries.csv
```

`PASS` seulement si tous les ecarts sont <= 5 %. Un clip trop court, un CSV
incomplet ou une zone inconnue produisent `ERROR`, jamais un `PASS` de complaisance.

### 3.8 Evaluation Re-ID same-camera (MS5)

Sans paires annotees, le script ecrit un rapport `PENDING` (code 2) avec
`metrics: null` : aucun score n'est invente.

```powershell
& '.\.venv\python.exe' scripts\evaluate_reid.py --run runs\<id>
```

Avec un CSV `track_a,track_b,label` (1 = meme personne, 0 = personnes
differentes, >= 100 paires avec les deux classes) :

```powershell
& '.\.venv\python.exe' scripts\evaluate_reid.py --run runs\<id> --pairs annotations\reid_pairs.csv
```

Le rapport contient Rank-1, mAP, precision et rappel au seuil de similarite, et
applique la porte **precision >= 0,90 et rappel >= 0,60**. Les labels ne doivent
jamais etre deduits du tracking ni de la similarite.

### 3.9 Evaluation M3 (MS6)

Le script lit `observations.parquet`, verifie **17 invariants** (masses
normalisees, `Bel = m(E)`, `U = m(Theta)`, `Pl = Bel + U`, `K` et score dans
`[0,1]`, domaines de decision, aucune decision `E` au-dela de `u_max`,
identifiants uniques, visite rattachee) et mesure l'accord score pondere / DST.

```powershell
& '.\.venv\python.exe' scripts\evaluate_m3.py --run runs\<id>
```

Sans fichier de labels, le rapport ecrit `calibration.status = "PENDING"` et
`calibration.metrics = null` : aucun AUC ni Brier n'est invente. Le code de
sortie vaut 0 tant que les invariants passent, 3 sur echec d'invariant, 4 sur
entree invalide.

Avec un CSV `observation_id,label` (1 = engagement observe, 0 = non engagement,
>= 50 etiquettes avec les deux classes) :

```powershell
& '.\.venv\python.exe' scripts\evaluate_m3.py --run runs\<id> --labels annotations\m3_labels.csv
```

Le rapport ajoute alors AUC et Brier pour le score pondere et pour `Bel(E)`.
MS6 ne definit **aucune porte de qualite** sur ces mesures : elles sont
rapportees, pas transformees en certification terrain. Le label ne doit jamais
etre deduit du score ni de la decision du modele.

### 3.10 Baseline legacy (comparaison)

Le prototype d'origine est conserve dans `legacy/cctv_heatmap/` comme baseline de
comparaison ; ce n'est pas le produit livre. Depuis la correction ciblee du
2026-11-15 (D-25), il se lance directement, sans copie de contournement :

```powershell
Push-Location legacy\cctv_heatmap
& '..\..\.venv\python.exe' main.py --source HD_CCTV.mp4 --zones zones.json `
    --model yolo11n.pt --no-display --device cpu `
    --output '..\..\runs\legacy_cctv_heatmap\<run_id>'
Pop-Location
```

Deux corrections d'execution ont ete integrees : `fuse_score: True` dans
`core/tracker_config.yaml` (cle exigee par Ultralytics >= 8.4) et forcage UTF-8
de `stdout`/`stderr` dans `main.py` (la console Windows cp1252 levait
`UnicodeEncodeError`). Definir `YOLO_CONFIG_DIR` hors de C: reste recommande.

La correction porte aussi sur la **coherence arithmetique** des metriques : une
seule detection par `track_id` et par frame, presence comptee une fois par frame,
distance accumulee uniquement entre frames consecutives avec un garde-fou de
`2,0 x hauteur de boite`, revisite comptee apres 0,5 s d'absence reelle. Les
valeurs avant/apres sont dans `PROJECT_MAP.md` §1.18. La baseline pre-correction
reste archivee dans `runs/legacy_baseline/` (85 min 05 s, 19 pistes) : elle n'est
ni reecrite ni masquee.

Un second correctif (D-26, `PROJECT_MAP.md` §1.19) a supprime `time.time()` du
Re-ID : la fenetre de recuperation est desormais exprimee en frames
(`max_age_frames = round(3,0 s x fps)` = 39 frames a 13,093 fps). Deux runs
identiques produisent donc des artefacts **byte-identiques** (`metrics_summary.csv`,
`heatmap_final.png`, `output_tracked.mp4`, memes SHA-256). Le nombre de pistes
passe de 18 a 15, car la fenetre vaut exactement 39 frames au lieu d'une duree
d'horloge dependante de la charge.

Ce que la baseline ne prouve pas : le determinisme n'est pas la justesse. Une
piste peut encore fusionner plusieurs personnes et, sans verite terrain MOT,
aucun MOTA/IDF1 n'est calcule. Les metriques legacy sont des compteurs par piste,
pas un nombre de visiteurs uniques, et ne servent qu'a situer le produit.

Un diagnostic complementaire a ete execute avec le modele produit
`models/best.pt` (D-27, `PROJECT_MAP.md` §1.20). Il est **deterministe** lui
aussi (deux runs, artefacts byte-identiques), mais il est **contamine** :
`HD_CCTV.mp4` est V01, dont le debut a servi a entrainer `best.pt`. Les chiffres
(22 pistes, 7 `high`, score moyen 0,4336) refletent une distribution
d'entrainement, pas une generalisation, et ne remplacent pas la reference
`yolo11n.pt` (15 pistes, 3 `high`, 0,394).

### 3.11 Demonstration live separee (hors produit)

`scripts/live_preview.py` est une **demonstration visuelle** : webcam, flux RTSP
ou fichier -> YOLO11 + ByteTrack -> overlay des zones et bandeau debit/latence.
Elle est **hors produit** : aucun artefact canonique n'est ecrit, aucun segment,
aucune revisite, aucune metrique d'engagement, aucune identite. Le produit reste
le pipeline batch decrit en §3.2 ; cette demo ne le remplace pas et n'est pas
evaluee.

```powershell
# Webcam (index 0) ; les zones doivent correspondre a la resolution de la source
& '.\.venv\python.exe' scripts\live_preview.py --source 0 --zones config\zones.json

# Flux RTSP (identifiants masques dans le bandeau)
& '.\.venv\python.exe' scripts\live_preview.py --source rtsp://camera.local:554/live --zones config\zones.json

# Fichier, sans fenetre, limite a 60 frames (smoke test)
& '.\.venv\python.exe' scripts\live_preview.py --source videos\V01.mp4 --zones config\zones.json --max-frames 60 --no-display
```

Options : `--no-zones` (aucun overlay ni controle de resolution), `--layer commercial`,
`--device cuda` si un GPU est disponible, `--conf`, `--iou`, `--imgsz`.
`Q` ou `ECHAP` ferme la fenetre.

Garde-fous affiches et limites :

- le bandeau commence toujours par **`DEMO LIVE - NON EVALUEE`** ;
- la zone affichee est **instantanee** (pas d'hysteresis, pas de segments) ;
- les identifiants affiches sont ceux du **tracker**, jamais des visiteurs uniques ;
- aucun fichier n'est ecrit : ni manifeste, ni parquet, ni video annotee ;
- les identifiants d'une URL RTSP sont retires du bandeau ;
- `config/zones.json` vaut 634x360 (V01) : une webcam ou un flux d'une autre
  resolution exige un `zones.json` adapte ou `--no-zones` ;
- le debit et la latence affiches sont des mesures locales d'inference, pas une
  certification de temps reel. Sur CPU 2 cœurs, un smoke test de 2 frames donne
  `0,53 fps`, `1881,9 ms` de latence moyenne (chargement du modele a froid) :
  ce chiffre n'est pas un benchmark. La fenetre webcam/RTSP et un eventuel GPU
  restent a valider sur la machine cible (`PENDING`).

Tests dedies : `tests/test_live_preview.py` (10 tests, sans modele reel).

---

## 4. Artefacts d'un run

```
runs/<run_id>/
  manifest.json          # source de verite : entrees, config, versions, limites
  tracks.parquet         # une ligne par (frame, track), zones + is_employee
  segments.parquet       # segments de visite par couche et par zone
  track_metrics.parquet  # chemin par track : distance_px (+ distance_m si --ppm)
  zone_metrics.parquet   # indicateurs par zone (csv fourni aussi)
  flow_matrix.parquet    # flux zone -> zone, format long + part de l'origine
  events.parquet         # enter / exit / gap / end_of_clip par (track, zone)
  reid.parquet           # descripteur HSV 1 152 dims par track (crops non stockes)
  links.parquet          # aretes de linkage auditables (score, similarite, gap, zones)
  visits.parquet         # chaines de tracklets : track_uids, zones, revisites
  transitions.csv        # transitions entre zones consecutives (vue dashboard)
  engagement.parquet     # evidences T/D/V + fusion DST, is_employee
  observations.parquet   # contrat M3 : 25 colonnes, score + DST + accord + is_employee
  zone_engagement.csv    # agregation M3 par zone + decision (clients)
  zone_metrics_customer.parquet  # indicateurs par zone, personnel exclu
  employee_tracks.parquet # pistes employes + score d'engagement par zone designee
  heatmap.npz            # matrice brute des points de pied (donnee)
  heatmap.png            # rendu gaussien colore (vue)
  overlay.mp4            # video annotee (zones + tracks)
  run.log                # journal JSONL asynchrone
```

`manifest.json` contient `evaluation_scope = "same_clip"`, les empreintes
SHA-256 de la video et des zones, la configuration complete, les versions et un
bloc `tracking` (configuration ByteTrack, SHA-256, parametres, buffer en secondes,
`metrics_status = "PENDING"` tant qu'aucune GT MOT n'existe). Les artefacts
`events.parquet` et `flow_matrix.parquet` portent la semantique MS4 : un `enter`
par visite, une sortie seulement si elle est observee, et une fin de clip jamais
transformee en sortie. Le bloc `reid` documente le backend HSV, les seuils, les
poids, `n_tracklets`, `n_links`, `n_visits` et `link_rate`, avec
`metrics_status = "PENDING"` et `cross_camera_status = "PENDING"` : le produit ne
revendique aucune identite, seulement des visites reconstituees. Le bloc `m3`
consigne `u_max`, les seuils, les poids normalises, les fiabilites, les
compteurs d'accord (`dst_*`, `weighted_*`, `agree`/`partial`/`disagree`),
`n_high_uncertainty`, `indeterminacy_rate` et `calibration_status = "PENDING"`
avec son motif, tant qu'aucune etiquette `observation_id,label` n'existe.

Deux blocs supplémentaires rendent les apports du §1.14 auditables. `coverage`
consigne l'activation, le chemin, le SHA-256, la fraction couverte et les
compteurs `n_points_attempted` / `n_points_retained` / `n_points_rejected` ; le
masque binaire est stocke dans `heatmap.npz`. `calibration` consigne
`pixels_per_meter`, `calibrated`, `distance_unit` et les deux garde-fous de
distance ; `metric_distance_available = false` garantit qu'aucune colonne
`distance_m` n'est interpretee comme une mesure reelle sans calibration.

Le bloc `employee_zone` (§1.15) consigne la regle, les zones designees,
`n_tracks`, `n_customer_tracks`, le score moyen et `status = "heuristic"` avec
`ground_truth = false` ; `manifest.summary` ajoute `n_employees` et
`n_customer_tracks` sans modifier `n_tracks`.

Le dashboard MS7 est strictement en lecture seule : il charge ces artefacts sans
relancer le pipeline, signale tout fichier absent ou illisible, et n'expose ni
video, ni crop, ni descripteur biometrique. La vue Preuves M3 utilise
`observations.parquet` en priorite et retombe sur `engagement.parquet` avec les
memes regles de decision si le contrat canonique manque.

---

## 5. Methode M3 (engagement par zone)

Trois evidences seulement, car ce sont les seules observables sans annotation
d'interaction produit :

| Source | Valeur | Sens |
|---|---|---|
| `T` | `t / (t + tau)` | saturation du temps de sejour (tau = 10 s, demi-saturation) |
| `D` | `exp(-k * d_norm)` | proximite du centre de la zone (k = 1,5) |
| `V` | `1 - exp(-revisites)` | effet des visites repetees |

`V` est **unilaterale** : une revisite soutient l'engagement, mais l'absence de
revisite n'est pas une preuve de non-engagement (un client peut s'arreter
longuement une seule fois). Quand `revisites = 0`, la source `V` recoit donc une
masse vide (`m(Theta) = 1`) au lieu d'une masse contre `E`.

Deux lectures sont calculees sur les memes evidences :

1. **Score pondere** : `0,50*T + 0,30*D + 0,20*V` ;
2. **Dempster-Shafer** sur `Theta = {E, N}` avec ignorance `U` : masses
   `m(E) = r*v`, `m(N) = r*(1-v)`, `m(U) = 1-r`, combinees par la regle de
   Dempster ; on expose `Bel(E)`, `Pl(E) = Bel(E) + U` et le conflit `K`.

La decision est **tri-etat** : `engaged` seulement si `Bel(E) >= 0,5` et si
`Bel(E) - Bel(N) >= 0,10` ; sinon `undecided`. L'incertitude est affichee, pas
masquee. Au niveau d'une zone, le produit expose le **taux d'engagement** :
`n_engaged / (n_engaged + n_not_engaged)` (les visites indecises sont exclues du
denominateur), et non une etiquette binaire qui masquerait une minorite engagee.

Les deux lectures sont decidees par la **meme regle** : le score pondere est
traite comme une croyance `S` sur `E` et `1-S` sur `N` (`weighted_decision`),
ce qui rend l'ablation E5 reproductible avec une implementation unique.

**Garde d'indetermination `u_max = 0,50`** : si `U > u_max`, aucune decision
ferme n'est produite, meme si `Bel(E)` depasse le seuil. Sur le clip complet,
`U` plafonne a 0,0689 : la garde ne change **aucune** decision, elle interdit
seulement une conclusion temeraire sur un clip plus incertain.

`observations.parquet` porte, par couple `(couche, zone, track)`, les deux
decisions compactes (`E`, `not_E`, `undecided`) et l'accord (`agree`,
`partial` si une seule lecture est indecise, `disagree` sinon). Sans
etiquettes `observation_id,label`, AUC et Brier ne sont pas calcules : la
calibration reste **`PENDING`** et MS6 ne revendique aucune justesse terrain.

---

## 6. Zones

`config/zones.json` definit deux couches independantes :

- **fonctionnelle** : `caisse`, `centre`, `entree` ;
- **commerciale** : `point_de_vente`, `zone_produits`, `sas_entree`.

La geometrie provient du `zones.json` legacy (634x360) ; la couche commerciale
est la **meme geometrie relue selon une taxonomie commerciale**. Aucune zone n'a
ete inventee hors du cadre visible. Chaque couche est resolue separement, avec
hysteresis de 6 px pour eviter le clignotement aux frontieres.

La zone fonctionnelle `caisse` porte `"employee_zone": true` : les pistes qui
l'observent sont classees employes et retirees des compteurs clients (§1.15).
Ce champ est optionnel : un `zones.json` anterieur sans ce flag reste valide et
ne classe personne. C'est une heuristique de zone, pas une identification.

---

## 7. Arborescence

```
config/            zones.json, bytetrack.yaml
models/            yolo11n.pt (fallback COCO), best.pt (modele fine-tune)
src/shopsight/     package applicatif (config, zones, employee, video, coverage,
                   heatmap, m3_metrics, pipeline, cli)
src/shopsight/dashboard/    app.py (Streamlit, 5 vues, lecture seule), data.py
                            (MS7 : chargement, filtres, repli M3, garde PII)
src/shopsight/fusion/       __init__.py (contrat public), m3.py (score pondere,
                            Dempster-Shafer, decisions, garde u_max)
src/shopsight/perception/   detector.py (YOLO11 + ByteTrack), tracker.py
                            (config epinglee, validation, SHA-256),
                            reid.py (descripteur HSV), linkage.py (tracklets,
                            portes, matching glouton, visites)
src/shopsight/spatial/      zones.py (affectation, hysteresis geometrique et
                            temporelle), indicators.py (segments, revisites,
                            dwell, flux, evenements, evidences), distance.py
                            (chemin en pixels, metres seulement si calibre)
tests/             tests unitaires + integration (detecteur simule)
scripts/           evaluate.py (E1-E5), evaluate_tracking.py (MS3 : CLEAR-MOT,
                   IDF1, PENDING sans GT, repro ±1 %), audit_spatial.py (MS4 :
                   invariants + controle manuel 5 min), evaluate_reid.py (MS5 :
                   paires annotees, PENDING sans paires), evaluate_m3.py (MS6 :
                   17 invariants, accord, AUC/Brier conditionnels),
                   bench_dashboard.py (MS7 : tuilage 1 h, AppTest, verdict < 2 s),
                   prepare_dataset.py (LabelMe -> YOLO), build_video_split.py
                   (split par video), live_preview.py (demo live hors produit,
                   sans artefacts, watermark obligatoire)
docs/MS7_ACCEPTANCE.md   checklist manuelle du dashboard (PENDING)
dataset_v2/        dataset YOLO re-split (non versionne)
videos/            V01/V02/V03 brutes (non versionnees)
legacy/            prototype d'origine, corrige ciblement (D-25) et separes
                   personnel/clients par zone (D-31)
runs/              sorties (non versionnees)
conda-explicit.txt / requirements.lock.txt   verrouillage des versions
PROJECT_MAP.md     plan maitre, decisions et etat d'avancement
```

Le fallback `models/yolo11n.pt` n'est pas versionne : Ultralytics le telecharge
si `models/best.pt` est absent.

---

## 8. Versionnement

Le depot Git est initialise sur la branche `development` (Git 2.56.0, `D:\Git`).
Le commit initial `5ae8c0a` contient 61 fichiers (code, tests, configuration, plan,
notebook et `models/best.pt`). Les actifs volumineux ou non redistribuables restent
hors depot : archives brutes (`.rar`, `.zip`), videos, poids COCO, runs, dataset
annote brut (`dataset/`, `dataset_v2/`) et dataset converti (`data/processed/`). Le modele
fine-tune `models/best.pt` est versionne ; son empreinte SHA-256 figure aussi dans
chaque `manifest.json`, ce qui rend les artefacts verifiables independamment de Git.

```powershell
& 'D:\Git\cmd\git.exe' status
& 'D:\Git\cmd\git.exe' add -A
& 'D:\Git\cmd\git.exe' commit -m "ShopSight AI - prototype de soutenance"
```

