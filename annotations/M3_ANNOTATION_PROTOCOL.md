# Protocole d'annotation M3 — engagement

> **Statut :** feuille générée, **aucun label saisi**.
> **Run :** `20261206T121243Z_c262d4` (210 observations, dont 105 commerciales).
> **Vidéo :** `legacy/cctv_heatmap/HD_CCTV.mp4`, 97,99 s, 634 × 360.
> **Overlay :** `runs/20261206T121243Z_c262d4/overlay.mp4`.
> **Feuille :** `annotations/m3_annotation_sheet.csv` (105 lignes commerciales).
> **Génération :**
> `python scripts/make_m3_annotation_sheet.py --run runs/20261206T121243Z_c262d4 --layer commercial --out annotations/m3_annotation_sheet.csv`

## 1. Ce que contient la feuille

Une ligne = une observation M3 (`layer:zone_id:track_uid`), qui agrège **toutes**
les visites de cette piste dans cette zone.

| Colonne | Rôle |
|---|---|
| `observation_id` | identifiant exact attendu par `scripts/evaluate_m3.py` |
| `layer`, `zone_id`, `zone_name` | zone commerciale concernée |
| `track_uid` | piste à suivre dans l'overlay |
| `n_windows` | nombre de passages distincts dans la zone |
| `dwell_s` | durée cumulée des passages, en secondes |
| `first_start_s`, `last_end_s` | début et fin du premier/dernier passage |
| `visit_windows_s` | toutes les fenêtres, en secondes |
| `visit_windows_tc` | les mêmes fenêtres en `mm:ss.mmm`, pour se positionner |
| `label` | **à remplir** : `1` engagement observé, `0` non engagement |
| `notes` | cas ambigu, occlusion, doute, hors-champ |

La feuille ne contient **aucune** colonne `v_T`, `v_D`, `v_V`, score, masse ou
décision. Le label doit être observé sur la vidéo, jamais recopié du modèle.

`dwell_s` est la durée publiée par le pipeline (`n_frames / fps`). Elle peut
différer de quelques millisecondes de `end_ts - start_ts`, qui mesure
l'intervalle entre deux timestamps de frames. Les deux valeurs restent
cohérentes ; aucune n'est utilisée pour décider du label.

## 2. Construit à figer avant annotation

À compléter et valider par l'auteur **avant** de commencer. Ne pas modifier
après avoir vu les résultats.

| Champ | Valeur à figer |
|---|---|
| Engagement | la personne s'arrête dans la zone et oriente son corps/regard vers le rayon, avec interaction ou examen des produits |
| Non-engagement | traversée de la zone sans arrêt, ou arrêt sans orientation vers le rayon |
| Seuil d'arrêt `τ` | `_____` s (suggestion à valider : 3 s) |
| Portée | dans la zone commerciale uniquement ; les 105 observations fonctionnelles ne sont pas annotées ici |
| Cas ambigus | laisser `label` vide, documenter dans `notes`, exclure du calcul |

Une observation peut contenir plusieurs fenêtres : l'annotateur les visionne
**toutes** avant de choisir un seul label pour l'observation.

## 3. Procédure

1. Copier la feuille pour chaque annotateur :
   `annotations/m3_annotateur_a.csv`, `annotations/m3_annotateur_b.csv`.
2. Chaque annotateur travaille seul, sans voir les labels de l'autre ni les
   sorties du modèle.
3. Pour chaque ligne, ouvrir `overlay.mp4`, se positionner aux timecodes
   `visit_windows_tc`, regarder tous les passages, puis saisir `1` ou `0`.
4. Ne jamais déduire le label de `dwell_s`, de `n_windows`, de `v_*` ou de la
   décision M3. Le dwell sert seulement à organiser la revue.
5. Consigner les occlusions, sorties de champ et cas limites dans `notes`.

## 4. Accord entre annotateurs

- Calculer le **kappa de Cohen** sur les lignes où les deux annotateurs ont
  rempli un label.
- Rapporter aussi l'accord brut, le nombre de désaccords et les lignes exclues.
- Seuils indicatifs : `κ ≥ 0,70` bon ; `0,60 ≤ κ < 0,70` acceptable avec
  adjudication ; `κ < 0,60` impose de préciser le construit et de réannoter.
- Les désaccords sont arbitrés par un troisième passage. Conserver les labels
  bruts et le label arbitré.
- L'IC95 du kappa est obtenu par bootstrap **par piste** (`track_uid`) : les
  observations d'une même personne ne sont pas indépendantes.

```powershell
python scripts/evaluate_m3.py `
  --run runs/20261206T121243Z_c262d4 `
  --labels annotations/m3_annotateur_a.csv `
  --labels-b annotations/m3_annotateur_b.csv `
  --bootstrap 1000
```

Le terminal affiche le kappa, son IC95, l'accord brut et le nombre de
désaccords ; le rapport JSON les conserve sous `annotation_agreement`.

## 5. Fichier final et évaluation

Créer `annotations/m3_labels.csv` avec **uniquement** `observation_id,label`,
en utilisant le label arbitré :

```csv
observation_id,label
commercial:0:3,1
commercial:0:5,0
commercial:1:12,0
```

Puis :

```powershell
python scripts/evaluate_m3.py `
  --run runs/20261206T121243Z_c262d4 `
  --labels annotations/m3_labels.csv
```

Le script vérifie les identifiants, refuse les labels hors `{0,1}`, calcule AUC
et Brier sur les lignes étiquetées, avec un IC95 bootstrap **par piste**
(`track_uid`), et laisse `PENDING` si le jeu est insuffisant. `MIN_LABELS = 50`
est un plancher ; ici, viser les 105 observations commerciales est préférable et
évite un échantillonnage biaisé.

Pour comparer M0/M1/M2 sur ces labels, écrire les scores par ligne et calculer
l'AUC/Brier groupé par piste :

```powershell
python scripts/evaluate_m3_variants.py `
  --run runs/20261206T121243Z_c262d4 `
  --labels annotations/m3_labels.csv `
  --out runs/_m3_variants_labels.csv
```

Le script produit `_m3_variants_labels.csv` (résumé par variante),
`_m3_variants_labels_rows.csv` (scores `belief_e`/`weighted_score` par ligne et
par variante) et `_m3_variants_labels_homogeneity.csv`. Sans `--labels`, il ne
produit que la stabilité : aucune exactitude n'est inventée.

## 6. Limites à écrire dans le mémoire

- **Un seul clip** : le résultat reste `same_clip`, pas une validation de
  généralisation.
- **Pas de split aléatoire par observation** : une même piste peut apparaître
  dans plusieurs zones. Pour comparer M0/M1/M2, grouper les folds par
  `track_uid` (validation croisée groupée), jamais par ligne.
- **AUC sur 105 labels** : intervalle de confiance large. Rapporter un
  bootstrap ou les folds, pas une valeur unique présentée comme précise.
- **Le label mesure un comportement observable**, pas l'intention d'achat.
- Les labels complétés restent hors dépôt tant qu'ils ne sont pas validés.
