# Validations terrain restantes — segments de rayonnage

Date : 2026-12-03, mise à jour du 2026-12-06. Statut : **logiciel livré,
solution B exécutée, `Reyon_c` retiré de la configuration active, calibration sol
outillée sans mesure réelle, résultat terrain non publiable**.

L'image jointe `C:\Users\win\Pictures\Trait_distance.jpg` (634×360) a été reçue et
rôle confirmé par l'auteur : « preuve visuelle à joindre ». Le modèle ne peut pas en
lire le contenu visuel ; **aucune coordonnée n'en a été déduite et aucune
confirmation visuelle réelle n'a été déclarée**. Le fichier n'a pas été copié dans
le dépôt : seul le mécanisme de référence de preuve est implémenté.

La comparaison exploratoire du 2026-12-01 a produit **10/15 accords, 5 désaccords,
0 ambigu** sur 15 observations. Les 5 désaccords (`S011`–`S015`) sont classés
`point_issue` : le point `bottom-center` machine tombe sur l'épaule, le buste, le
haut du dos ou la tête, jamais aux pieds. La géométrie de `Reyon_c` n'a donc été
ni confirmée ni invalidée par cet échantillon. Ces 10/15 ne sont **pas une
performance** : 13/15 observations portent une réserve de point. La solution B
(clic humain du pied réel) a été exécutée le 2026-12-03 : 4 clics acceptés par
le garde-fou donnent `human_only` pour `S011`, `S012`, `S014` et `S015` ; `S013`
est marqué `PIED NON VISIBLE`, sans coordonnées. Quatre désaccords sont donc
expliqués par le point `bottom-center` ; `S013` reste non arbitré. Ces résultats
ne testent pas la géométrie du tracé et ne constituent pas une performance
terrain. L'audit géométrique direct du 2026-12-03 (overlays sur 5 frames,
lecteur guidé) confirme en revanche les 6 segments, dont `Reyon_c`, avec une
tolérance de 14,58 px (2 % de la diagonale) : il valide le tracé, pas la
performance.

## 1. Étapes encore à réaliser sur le terrain

| # | Action | Responsable | Critère d'acceptation | Bloque la publication ? |
|---|---|---|---|---|
| 1 | Ouvrir l'annotateur sur une image ou une frame de la vidéo source à la résolution exacte (634×360 pour `config/zones.json`) et sélectionner la zone commerciale visée | Auteur / annotateur humain | La zone affichée correspond au polygone de `zones.json` (couche `commercial`) | oui |
| 2 | Dessiner chaque façade de rayonnage avec l'outil 2 : deux extrémités, identifiant unique | Auteur | Chaque segment visible touche réellement la façade ; extrémités distinctes ; coordonnées `0..1` générées par les clics | oui |
| 3 | Vérifier la validation géométrique automatique (A) | Outil | `geometry_valid=true`, coordonnées dans `[0,1]`, résolution cohérente, aucun segment dégénéré | oui |
| 4 | Fournir la preuve visuelle effective (`*_evidence.png`) et confirmer chaque segment avec **C** + note explicite de correspondance (B) | Auteur humain | `visual_confirmed=true`, `visual_evidence_ref` pointe un fichier existant, `visual_confirmation_note` non vide | oui |
| 5 | Vérifier qu'aucune extrémité n'a été déplacée après confirmation | Auteur | Un déplacement remet automatiquement `visual_confirmed=false` ; le cas échéant, refaire l'étape 4 | oui |
| 6 | Fournir explicitement `d_ref` (`--shelf-d-ref`) si un score de proximité est souhaité | Auteur | Valeur positive et finie, justifiée par le protocole ; sans elle, `shelf_proximity_score` reste `null` | non (distance utilisable, score non) |
| 7 | Lancer le pipeline avec `--shelf-segments <JSON>` et contrôler le bloc manifeste | Auteur | `status=MEASURED`, `shelf_visual_confirmed=true`, `shelf_segments_count` = nombre de segments publiables, `distance_m=null` | oui |
| 8 | Comparer visuellement `shelf_nearest_id` sur quelques frames avec le rayonnage réellement le plus proche du pied de la boîte, puis cliquer le pied réel des désaccords (solution B) | Auteur | Accord documenté, ou désaccords arbitrés au pied cliqué ; tout défaut de tracé relance les étapes 2–4 | oui |
| 9 | Décider séparément de la calibration mètres et d'une éventuelle injection du score dans la fusion DST/M3 | Auteur / scientifique | Décision arbitrée et tracée ; hors de cette mission | non (reporté) |

## 2. Ce qui reste interdit tant que les étapes 1–8 ne sont pas faites

- Publier un résultat terrain, un KPI ou une figure issue de `shelf_distance.parquet`.
- Présenter `shelf_distance_norm` comme une distance en mètres (`distance_m` reste `null`,
  `calibration_status="PENDING"`).
- Confondre proximité au rayonnage et intention d'achat : le score est une
  proximité géométrique, pas un engagement.
- Considérer un tracklet comme un client unique : les visites restent des chaînes
  de tracklets.
- Réutiliser l'exemple `config/shelf_segments_example.json` comme configuration
  réelle : ses coordonnées sont fictives et `visual_confirmed=false` (0 segment
  publiable, chargement vérifié).
- Modifier `zones.json`, les annotations historiques, `observations.parquet`, le
  `v_D` au centroïde, le dashboard lecture seule ou les fichiers streaming non suivis.

## 3. État des validations au 2026-11-30

| Validation | État |
|---|---|
| A — validation géométrique automatique | **Appliquée** : 6 segments de `config/shelf_segments_reel.json` en `geometry_valid=true`, résolution 634×360 (avant retrait de `Reyon_c` le 2026-12-04, §7) |
| B — confirmation visuelle humaine | **Effectuée par l'auteur** sur les 6 segments de `config/shelf_segments_reel.json` (note + preuve `config/shelf_segments_reel_evidence.png`) ; `Reyon_c` ni confirmé ni invalidé par les 5 désaccords, qui relèvent du point de mesure |
| C — pied réel cliqué (solution B) | **Effectuée le 2026-12-03** : 4 clics acceptés par le garde-fou (`S011`, `S012`, `S014`, `S015`) et 1 `PIED NON VISIBLE` (`S013`) ; recalcul produit dans `foot_point_results.csv` / `foot_point_report.md` (`human_only` 4, `foot_not_visible` 1) |
| D — audit géométrique direct | **Effectué le 2026-12-03** : les 6 segments sont confirmés sur la frame 26 avec le lecteur guidé (`geometry_audit_decisions.csv`), tolérance 14,58 px (2 % de la diagonale) ; `config/shelf_segments_reel.json` inchangé jusqu'au retrait de `Reyon_c` le 2026-12-04 (§7) |
| `d_ref` explicite | Mécanisme prêt, aucune valeur numérique par défaut ; valeur terrain à fournir si le score est souhaité |
| Calibration mètres | **Socle et gabarit livrés, aucune mesure réelle** (`distance_m=null`) ; convertisseur CSV → JSON prêt |
| Injection du score dans DST/M3 | **Reportée** ; `v_D` historique inchangé |
| Publication terrain | **Bloquée** : 4 cas expliqués par le point, `S013` pied non visible non arbitré ; aucun KPI terrain publié |

## 4. Commandes de mise en œuvre

### 4.1 Annotation des façades (étapes 1–5)

Extraire d'abord une frame à la **résolution exacte** de la vidéo source
(634×360 pour `config/zones.json`), puis ouvrir l'annotateur standalone :

```bash
python legacy/cctv_heatmap/core/zone_manager.py \
  --image <frame_source_634x360.png> \
  --preload-zones config/zones.json \
  --shelf-segments <configuration_annotee.json>
```

`--preload-zones` affiche les polygones existants **dans l'écran d'annotation**
et ne réécrit pas `config/zones.json`. `--load` ne donne qu'un aperçu et ferme
l'écran : il ne doit pas être utilisé pour dessiner les façades.

Dans la fenêtre : outil `3` pour sélectionner la zone commerciale, outil `2`
puis deux clics par façade, `N` pour ajouter avec un identifiant unique, puis
outil `3` + `C` pour confirmer chaque segment avec une note explicite.

Si le clavier n'est pas pris en compte (fenêtre OpenCV sans focus), utilise
**uniquement la souris** : les boutons `1 POLY`, `2 SEG`, `3 SEL`, `N ADD`,
`C OK`, `DEL`, `H AIDE` et `Q FIN` du haut de la fenêtre exécutent exactement les
mêmes actions et ne dessinent rien dans l'image. Le bouton `H AIDE` masque
la barre ; un petit `?` en haut à droite permet de la réafficher. Le fichier
`<configuration_annotee>_evidence.png` est écrit à côté du JSON : l'ouvrir pour
le contrôle visuel. `Q` termine sans toucher aux zones préchargées.

### 4.2 Calcul (une fois les étapes 1–8 réalisées)

```bash
python -m shopsight.cli run \
  --video <video_source.mp4> \
  --zones config/zones.json \
  --shelf-segments <configuration_annotee.json> \
  --shelf-d-ref <valeur_explicite_justifiee>
```

Sans `--shelf-d-ref`, la distance est calculée mais `shelf_proximity_score` reste
`null`. Sans segments confirmés visuellement, le bloc `shelf_line_distance` reste
`PENDING` et aucun `shelf_distance.parquet` n'est écrit.

### 4.3 Solution B — clic humain du pied réel (à exécuter)

La comparaison au `bottom-center` ne permet pas de trancher les 5 désaccords
`S011`–`S015` : le point machine est ailleurs que sur le pied. La solution B
sépare le point de la géométrie en demandant à l'humain de cliquer le pied réel.

```bash
python scripts/annotate_shelf_foot_points.py --reviewer "SABIT Nacera" --review-date "02/12/2026"
```

- La **personne cible** est encadrée en orange, avec un guide vertical sous sa
  boîte ; le point rouge rappelle le `bottom-center` machine.
- Aucun texte d'instruction n'est écrit dans l'image : les consignes restent dans
  le panneau latéral pour ne pas masquer les clients ni leurs pieds.
- Le panneau latéral est **repliable** : `H` ou `MASQUER PANNEAU (H)` le masque
  et l'image reprend toute la largeur ; un onglet étroit `AIDE` reste à droite
  pour le rouvrir d'un clic (ou avec `H`).
- Un **clic gauche dans l'image** place le pied réel. Un clic hors de l'axe de la
  personne cible (ou au-dessus du bas de sa boîte) est refusé : le message
  « Hors axe de la personne cible » s'affiche et `SAVE` ne passe pas au suivant.
  Cela empêche de valider le pied d'une autre personne.
- `SAVE / SUIVANT` (ou `ENTER`/`S`) enregistre et passe au suivant ; `EFFACER`
  (ou `R`) retire le clic ; `PIED NON VISIBLE` (ou `X`) marque l'absence sans
  inventer de coordonnées ; `PRECEDENT` (ou `P`) revient en arrière ; `QUITTER`
  (ou `ESC`) sauvegarde et ferme. Les boutons sont cliquables à la souris pour
  éviter les problèmes de focus clavier OpenCV.
- Sortie : `runs/20261201T101244Z_becc10/human_validation/foot_point_review.csv`.

Recalcul headless, une fois les clics faits :

```bash
python scripts/recompute_shelf_foot_distances.py
```

Sorties : `foot_point_results.csv` et `foot_point_report.md`, avec
`distance_px` et `distance_norm_diag` uniquement — **aucune conversion en
mètres**. Lecture :

| `comparison_at_foot` | Interprétation |
|---|---|
| `human_only` | Au pied cliqué, le plus proche est le segment humain : le point `bottom-center` déplaçait le résultat. |
| `machine_only` | Au pied cliqué, le plus proche reste le segment machine : l'identification humaine est à réexaminer. |
| `both_match` | Humain, machine et pied concordent. |
| `neither` | Un troisième segment est le plus proche au pied. |
| `foot_not_visible` / `not_annotated` | Aucun chiffre calculé. |

Si `foot_point_review.csv` est absent, le recalcul s'arrête sans produire de
résultat : aucune distance n'est inventée.

### 4.4 Audit géométrique direct (2026-12-03)

```powershell
python scripts/audit_shelf_segment_geometry.py --frames 26,213,656,1020,1266
python scripts/review_shelf_segment_geometry.py
```

Le premier script écrit les overlays et la fiche d'audit ; le second ouvre une
fenêtre et enregistre une décision par segment (`C` confirmé, `A` à ajuster,
`X` non visible, `N` / `P` changement de frame). Sorties dans
`runs/20261201T101244Z_becc10/human_validation/geometry_audit/` :
`geometry_audit_review.csv`, `geometry_audit_decisions.csv` et
`geometry_audit_confirmation.md`. Aucun résultat terrain n'est déduit de cet
audit seul.

## 5. Point d'étape du 2026-12-03

| Élément | État |
|---|---|
| Comparaison exploratoire 15 observations | 10 accords / 5 désaccords / 0 ambigu ; **non publiable comme performance** |
| Désaccords `S011`–`S015` | `bottom_center_at_feet=no`, `geometry_plausible=not_evaluated`, `decision=point_issue` |
| Premier essai de clics | **Non exploitable** : les 5 clics tombent à 81–433 px de l'axe de la personne cible, dont 4 dans la boîte d'une autre piste ; résultats `neither`, conservés sous `*_attempt1_wrong_person.*`. Aucun résultat publié. |
| Clics de pied valides | **Effectués le 2026-12-03** : 4 clics acceptés par le garde-fou (`S011`, `S012`, `S014`, `S015`) ; `S013` marqué `PIED NON VISIBLE`, sans coordonnées |
| Fiche 15 observations | **Créée le 2026-12-04** : 5 accords cliqués (`S001`, `S003`, `S006`, `S007`, `S010`), 5 accords marqués `PIED NON VISIBLE` (`S002`, `S004`, `S005`, `S008`, `S009`) ; les 4 clics canoniques `S011`, `S012`, `S014`, `S015` ont été restaurés dans la fiche 15 après avoir été marqués non visible sans coordonnées ; `S013` reste non visible. `review_sheet.csv` inchangé. |
| Recalcul au pied | **Effectué** : `human_only` 4, `foot_not_visible` 1. Distances au segment humain `Reyon_D` : 44,47 / 44,42 / 205,82 / 64,71 px ; au segment machine `Reyon_c` : 201,33 / 190,67 / 246,07 / 128,27 px (ordre `S011`, `S012`, `S014`, `S015`). Aucun chiffre pour `S013`. En pixels et diagonale, jamais en mètres. |
| Arbitrage `S011`, `S012`, `S014`, `S015` | **`point_issue` confirmé** : au pied cliqué, le segment le plus proche est `Reyon_D` (humain), pas `Reyon_c` (machine) |
| Arbitrage `S013` | **Non tranché** : pied non visible sur cette frame, aucune coordonnée cliquée ; le désaccord reste non arbitré au pied |
| Géométrie `Reyon_c` | **Confirmée le 2026-12-03** par audit direct des 6 segments (frame 26, tolérance 14,58 px) ; preuves dans `geometry_audit_decisions.csv` et `geometry_audit_confirmation.md`. Le 2026-12-04, à la demande de l'auteur, `Reyon_c` a été retiré de la configuration active ; la version à 6 segments est archivée dans `runs/20261201T101244Z_becc10/human_validation/geometry_audit/shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json`. La confirmation et les résultats historiques restent tracés, sans réécriture. Le recalcul au pied ne testait pas le tracé. |
| Outillage solution B | Livré : `src/shopsight/foot_point.py`, `scripts/annotate_shelf_foot_points.py`, `scripts/recompute_shelf_foot_distances.py`, `tests/test_foot_point.py` (18 tests), avec cadre cible, garde-fou anti-mauvais clic et panneau repliable |
| Publication terrain | **Toujours bloquée comme performance** : KPI exploratoire calculé sur `n=9` (6 pieds non visibles exclus), `S013` non arbitré ; `distance_m=null`, `v_D` non injecté |

Conclusion : pour 4 des 5 désaccords (`S011`, `S012`, `S014`, `S015`), le point
`bottom-center` déplaçait bien le résultat ; au pied cliqué, le segment humain
`Reyon_D` est le plus proche. `S013` reste non arbitré : le pied de la personne
cible n'est pas visible sur cette frame, aucun clic valide n'est donc utilisé.
L'audit géométrique direct du 2026-12-03 confirme le tracé des 6 segments, dont
`Reyon_c` ; il valide la géométrie, pas la performance. Les 15 observations au
pied restent incomplètes : 6 pieds sont marqués non visible. Le KPI calculé le
2026-12-04 est donc **exploratoire** (`n=9`, `k=9`, `p=100 %`, IC95 Wilson
`[70,1 % ; 100 %]`, accord machine `5/9`) et ne constitue pas une performance
terrain.

## 6. Calcul du KPI exploratoire (2026-12-04)

Commandes et format : `docs/SEGMENTS_RAYONNAGE_KPI_TERRAIN.md`. Sorties dans
`runs/20261201T101244Z_becc10/human_validation/` : `foot_point_results_all15.csv`,
`foot_point_report_all15.md`, `shelf_kpi.csv`, `shelf_kpi_report.md`.

```
n = 9, k = 9, p = 100,0 %, IC95 % Wilson = [70,1 % ; 100,0 %]
accord machine = 5 / 9 (55,6 %) ; human_only = 4 ; both_match = 5
```

Exclusions : `S002`, `S004`, `S005`, `S008`, `S009`, `S013` (pied non visible).
Les distances restent en pixels et en diagonale ; `distance_m=null`, `v_D`
inchangé. Aucun résultat n'est généralisé au magasin.

Le recalcul sur la **configuration active** (`--segments
config/shelf_segments_reel.json --archived-segments <archive>`), exécuté le
2026-12-04, reproduit les mêmes comptes et les mêmes distances : l'archive ne
sert qu'à retrouver la zone des observations `Reyon_c`, les candidats au pied
restant les 5 segments publiables actifs. La colonne `machine_segment_source`
vaut `archived` pour `S011`, `S012`, `S014`, `S015`, `active` pour les autres
observations calculées et `not_evaluated` pour les 6 pieds non visibles.
Artefacts : `foot_point_results_active_config.csv`,
`foot_point_report_active_config.md`, `shelf_kpi_active_config.csv`,
`shelf_kpi_active_config_report.md`.

## 7. Retrait de `Reyon_c` (2026-12-04)

- Segment retiré de `config/shelf_segments_reel.json` (fichier non suivi, non
  indexé) ; la configuration active contient désormais 5 segments publiables.
- Version antérieure à 6 segments archivée dans
  `runs/20261201T101244Z_becc10/human_validation/geometry_audit/shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json`.
- Les preuves d'audit, `foot_point_results*.csv`, `shelf_kpi*` et les rapports
  historiques ne sont pas réécrits : ils mentionnent encore `Reyon_c`.
- Un recalcul historique doit passer explicitement
  `--segments <archive>`.
- Avec la configuration active, les observations dont
  `machine_segment_id=Reyon_c` restent calculables grâce à
  `--archived-segments <archive>` : l'archive fournit leur zone et la géométrie
  de référence du segment machine retiré pour la colonne diagnostique
  `d(machine)`, mais **jamais** un candidat au segment le plus proche. La source
  est tracée par `machine_segment_source` (`active`, `archived`, `unresolved`,
  `not_evaluated`). Un segment machine introuvable donne
  `machine_segment_unresolved` et aucun chiffre.
- Aucune suppression de mesure, aucune substitution de segment, aucune
  réattribution de `S011`–`S015` : le retrait ne vaut pas réexamen du point de
  mesure.

## 8. Gabarit de calibration sol (2026-12-04)

`config/ground_plane_measurements_template.csv` contient 6 lignes de calage
(`P1`–`P6`) et 1 ligne de contrôle (`C1`), toutes vides. Il doit être copié vers
`config/ground_plane_measurements.csv` puis rempli avec des mesures réelles au
mètre ruban, sur une seule frame. `scripts/convert_ground_plane_measurements.py`
(12 tests) refuse toute valeur manquante, incohérente ou hors image, puis écrit
un JSON compatible avec `load_ground_plane()` et affiche l'erreur de contrôle
maximale. Protocole et commandes : `docs/CALIBRATION_SOL_HOMOGRAPHIE.md` §7.
Tant qu'aucune mesure réelle n'est fournie, `distance_m=null` et `v_D` reste
inchangé.

## 9. Revalidation automatique de la géométrie et de la distance (2026-12-06)

**Objet.** Vérifier, sans réécrire d'artefact, que la configuration active et le
calcul de distance restent cohérents après le retrait de `Reyon_c` et l'ajout du
tracé des segments dans la vue Démonstration.

**Géométrie.**

| Contrôle | Résultat |
|---|---|
| `config/shelf_segments_reel.json` chargé par `load_shelf_segment_set()` en 634×360 | **PASS** : 5 segments, résolution cohérente |
| Validation géométrique (A) | **PASS** : `geometry_valid=true` pour `Reyon_D`, `Reyon_B`, `Reyon_E`, `Reyon_A1`, `Reyon_A2` ; coordonnées dans `[0,1]`, extrémités distinctes |
| Confirmation visuelle (B) | **PASS** : `visual_confirmed=true` et preuve `config/shelf_segments_reel_evidence.png` présente pour les 5 segments |
| Archive du run `20261201T101244Z_becc10` (6 segments avec `Reyon_c`) | **PASS** : SHA-256 identique au manifeste (`9fd2b6dd…`), 6 segments publiables |

**Distance.**

| Contrôle | Résultat |
|---|---|
| `shelf_distance.parquet` du run `becc10` | 14 586 lignes ; 13 036 observations zonées, 1 550 hors zone |
| Observations zonées | **PASS** : `shelf_geometry_valid` et `shelf_visual_confirmed` vrais sur les 13 036 lignes |
| Observations hors zone | **PASS** : aucune distance inventée (`distance_px`, `shelf_distance_norm` et `shelf_nearest_id` nuls) |
| Recalcul indépendant | **PASS** : 201 lignes rééchantillonnées, 0 écart sur le segment le plus proche et `distance_px` |
| Normalisation | **PASS** : `distance_norm_diag == shelf_distance_norm` sur toutes les lignes zonées ; écart max `5e-7` px/diagonale |
| Segments les plus proches | `Reyon_A1`, `Reyon_A2`, `Reyon_B`, `Reyon_D`, `Reyon_E`, `Reyon_c` |
| Score de proximité | `null` partout : aucun `d_ref` explicite fourni, conformément au garde-fou |
| Unités | Pixels et diagonale uniquement ; `distance_m=null`, `calibration_status=PENDING` |

**Tests.** Modules `test_shelf_segments`, `test_shelf_distance`,
`test_bbox_shelf_distance`, `test_pipeline_shelf_distance`,
`test_pipeline_shelf_segments`, `test_shelf_kpi`, `test_foot_point` :
**70 passed**. Ruff sans erreur sur `geometry/`, `shelf_distance.py` et les
scripts d'audit.

**Portée.** Cette revalidation confirme la géométrie et le calcul de distance
existants ; elle ne constitue pas une performance terrain et ne débloque ni la
publication d'un KPI, ni la conversion en mètres, ni l'injection du score dans
`v_D`. Le run `20261205T135318Z_0eddb2` reste `PENDING` : aucune géométrie
d'étagère ne lui a été fournie, donc aucune distance n'y est calculée.

### 9.1 Nouveau run de démonstration `MEASURED` (2026-12-06)

Le run `20261206T121243Z_c262d4` a été produit sur `HD_CCTV.mp4` avec
`--shelf-segments config/shelf_segments_reel.json` (5 segments actifs), sans
`--shelf-d-ref`. Il constitue le run de démonstration de référence pour la vue
Démonstration.

| Contrôle | Résultat |
|---|---|
| Bloc `shelf_line_distance` | **PASS** : `status=MEASURED`, `mode=multi_segments`, `shelf_segments_count=5`, `shelf_visual_confirmed=true`, `shelf_geometry_valid=true` |
| Géométrie | SHA-256 du manifeste identique à `config/shelf_segments_reel.json` ; `Reyon_D`, `Reyon_B`, `Reyon_E`, `Reyon_A1`, `Reyon_A2` |
| `shelf_distance.parquet` | 14 586 lignes ; 13 036 observations zonées, 1 550 hors zone |
| Observations zonées | **PASS** : géométrie valide et confirmation visuelle sur les 13 036 lignes ; segments les plus proches limités aux 5 segments actifs (aucun `Reyon_c`) |
| Recalcul indépendant | **PASS** : 201 lignes rééchantillonnées, 0 écart ; écart max de normalisation `5e-7` |
| Score de proximité | `null` partout : `d_ref` absent ; `distance_m=null`, unité pixels |
| Overlay source | H.264, 1 283 frames, 634×360 |
| Vue Démonstration (Chromium) | **PASS** : 5 segments tracés (100 % des points échantillonnés à `t=1,5 s`), boîtes de suivi conservées, aucune erreur console |
| Durée du run | 166,651 s sur CPU, 97 pistes, mêmes compteurs de tracks que `becc10` |

Ce run ne remplace pas l'archive historique `20261201T101244Z_becc10` (6 segments
dont `Reyon_c`) : il matérialise la configuration active à 5 segments. Aucun KPI
terrain n'est déduit de ce run supplémentaire, et `v_D` reste inchangé.
