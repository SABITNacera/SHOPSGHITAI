# Gabarits d'annotation — portes MS4 / MS5 / MS6

Les trois CSV fournis ici sont **vides** : ils définissent le format, pas des
données. Aucune valeur ne doit être déduite des sorties du pipeline, du score
de similarité ou de la décision M3 : une annotation doit être **indépendante**
du système évalué, sinon la mesure perd son sens.

Les fichiers complétés restent hors dépôt tant qu'ils ne sont pas validés ;
ne versionnez jamais des labels fabriqués pour faire passer une porte.

## 1. `entries.csv` — contrôle manuel MS4

Colonnes : `layer,zone_id,entries`.

- Une ligne par couple `(layer, zone_id)`, **y compris les zones à zéro entrée**.
- Couches et identifiants attendus pour `config/zones.json` :

| `layer` | `zone_id` | zone |
|---|---|---|
| `functional` | 0 | caisse |
| `functional` | 1 | centre |
| `functional` | 2 | entree |
| `commercial` | 0 | point_de_vente |
| `commercial` | 1 | zone_produits |
| `commercial` | 2 | sas_entree |

- Comptage humain sur un clip continu d'au moins **300 s** (le clip de
  démonstration ne dure que 98 s : il ne peut pas clore cette porte).
- `entries` est un entier ≥ 0. Le passage exige un écart ≤ **5 %** pour
  chaque zone.

```powershell
& '.\.venv\python.exe' scripts\audit_spatial.py --run runs\<id> --manual annotations\entries.csv
```

## 2. `reid_pairs.csv` — linkage Re-ID same-camera MS5

Colonnes : `track_a,track_b,label`.

- `label = 1` : même personne / même visite ; `label = 0` : personnes
  différentes.
- Au moins **100 paires**, avec des positifs **et** des négatifs ; une seule
  classe ou un jeu trop petit restent `PENDING`.
- Les identifiants sont ceux de `tracks.parquet` / `reid.parquet` du run
  évalué. Ne pas utiliser la similarité HSV pour décider du label.
- Porte : précision ≥ **0,90** et rappel ≥ **0,60**. Le `link_rate` du
  manifeste mesure la fragmentation reconstituée, pas l'exactitude.

```powershell
& '.\.venv\python.exe' scripts\evaluate_reid.py --run runs\<id> --pairs annotations\reid_pairs.csv
```

## 3. `m3_labels.csv` — calibration M3 MS6

Colonnes : `observation_id,label`.

- `observation_id` doit être un identifiant **exact** de
  `observations.parquet` (format `layer:zone_id:track_uid`).
- `label = 1` : engagement observé ; `label = 0` : non engagement.
- Au moins **50 étiquettes**, avec les deux classes.
- Ne pas recopier la décision `E/not_E` ni le score : l'AUC et le Brier mesurent
  la justesse d'une décision **contre une vérité indépendante**.
- Deux annotateurs travaillent séparément ; l'accord est mesuré par le kappa de
  Cohen (IC95 bootstrap par piste). Les désaccords sont arbitrés avant de
  produire `m3_labels.csv`.
- Gabarit temporel et protocole complet : `annotations/M3_ANNOTATION_PROTOCOL.md`,
  généré par `scripts/make_m3_annotation_sheet.py`.

```powershell
# Feuille aveugle : observation_id, zone, fenêtres temporelles, label vide
& '.\.venv\python.exe' scripts\make_m3_annotation_sheet.py `
  --run runs\<id> --layer commercial --out annotations\m3_annotation_sheet.csv

# Calibration + accord inter-annotateurs (kappa et IC95)
& '.\.venv\python.exe' scripts\evaluate_m3.py --run runs\<id> `
  --labels annotations\m3_annotateur_a.csv `
  --labels-b annotations\m3_annotateur_b.csv
```

Le rapport écrit `calibration.confidence_intervals` (AUC/Brier, bootstrap par
`track_uid`) et `annotation_agreement` (kappa, accord brut, désaccords, IC95).
Sans second annotateur, omettre `--labels-b` ; les IC95 de calibration restent
calculés dès que les étiquettes suffisent.

## 4. MOT17 public — évaluation TrackEval (MS3)

Le jeu public retenu est **MOT17**, split `train`, variante `FRCNN`. Le
protocole dev/test est déclaré dans `config/mot17_split.json` : les séquences
`dev` servent au réglage, les séquences `test` restent verrouillées. MOT17
fournit des identités stables et le format MOTChallenge attendu par TrackEval
1.3.0. Le split `test` du jeu public ne publie pas sa vérité terrain : ne pas
utiliser ses images pour une mesure locale. Le téléchargement n'est pas fait
par le dépôt : MOTChallenge impose l'acceptation de sa licence.

### Runner dédié `scripts/run_mot17.py`

Le runner lit `img1/*.jpg`, applique YOLO + `config/bytetrack.yaml` et écrit
`tracks.parquet` + `manifest.json` dans un dossier de run. Il ne télécharge
rien et refuse une frame manquante.

```powershell
& '.\.venv\python.exe' scripts\run_mot17.py --split dev --out runs\mot17_dev
& '.\.venv\python.exe' scripts\run_mot17.py `
  --sequence MOT17-10-FRCNN --out runs\mot17_10_test --confirm-test
```

Le split courant est : `dev` = `MOT17-02/04/05/09-FRCNN`, `test` =
`MOT17-10/11/13-FRCNN`. `MOT17-04-FRCNN` a déjà servi à un run exploratoire et
reste en `dev`. Une séquence `test` exige `--confirm-test` ; aucune métrique de
test ne doit guider le réglage. Détail des options, sorties et limites :
`docs/MOT17_RUNNER.md`.

### Arborescence exacte à fournir

```text
datasets/MOT17/train/MOT17-04-FRCNN/
  seqinfo.ini          # [Sequence] seqLength = 1050, imDir = img1
  img1/000001.jpg ...  # requis par le runner
  gt/gt.txt            # vérité terrain, une ligne par détection
```

L'adaptateur TrackEval ne lit pas `seqinfo.ini` si `--seq-length` est fourni :
sans cette option, la longueur est déduite de la dernière frame de `gt.txt`.
Le runner, lui, lit `seqinfo.ini` et exige toutes les frames de `1..seqLength`.
Placez les fichiers hors Git (`datasets/` est ignoré) et ne recopiez jamais
les sorties du pipeline dans `gt.txt`.

### Format exact de `gt.txt`

```
frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility
```

- séparateur : virgule ou espace ;
- `frame` : **1-based**, de `1` à `seqLength` ;
- `id` : identité stable et positive, réutilisée à chaque frame où la personne est visible, jamais réattribuée après sa sortie ;
- `bb_left`, `bb_top`, `bb_width`, `bb_height` : boîte en pixels de l'image d'origine (pas de letterbox), `width > 0`, `height > 0` ;
- `conf` : `1` pour une annotation sûre ; `0` marque une région à ignorer ;
- `class` : `1` = `pedestrian` (seule classe évaluée) ;
- `visibility` : nombre dans `[0, 1]` ; `-1` est accepté par TrackEval pour une visibilité inconnue ;
- une ligne par personne et par frame ; une frame sans personne ne produit aucune ligne mais reste dans la plage `1..seqLength` ;
- les régions à ignorer portent `id = -1` ou `conf = 0`.

Exemple :

```text
1,12,318,86,42,97,1,1,0.83
2,12,320,88,43,98,1,1,0.84
3,-1,100,200,60,80,0,1,-1
```

### Commande

```powershell
& '.\.venv\python.exe' scripts\evaluate_tracking.py `
  --backend trackeval `
  --gt datasets\MOT17\train\MOT17-04-FRCNN\gt\gt.txt `
  --pred runs\<id> `
  --seq-name MOT17-04-FRCNN `
  --out runs\<id>\evaluation\tracking_trackeval.json
```

Les prédictions `tracks.parquet` sont converties automatiquement en
MOTChallenge 1-based avec `class = 1` et `visibility = -1` : aucun `det.txt`
à écrire à la main. Le rapport porte
`evaluation_scope = "mot17_public_benchmark"`, la version de TrackEval, le
jeu/split/séquence, les empreintes des entrées et les métriques
`HOTA/MOTA/IDF1/IDSW`.
Ce benchmark externe mesure le tracking **sur MOT17** : il ne prouve ni la
généralisation au magasin, ni la justesse du Re-ID.

## Portes non couvertes par ces gabarits

| Porte | Donnée requise | Statut |
|---|---|---|
| IDF1 / MOTA / IDSW (MS3) | `gt.txt` MOTChallenge avec identités stables | `PENDING` sur le clip magasin ; **outillé** sur MOT17 public (runner + TrackEval, run exploratoire 04 non publiable) |
| Performance sur vraie vidéo de 1 h | vidéo de 1 h (les vidéos fournies font ≤ 98 s) | `PENDING` |
| Re-ID cross-camera | jeu inter-caméras | hors périmètre v1 |
| Checklist MS7 | exécution et signature par l'auteur | `PENDING` |
