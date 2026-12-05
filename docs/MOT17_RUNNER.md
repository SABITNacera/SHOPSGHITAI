# Runner MOT17 reproductible — YOLO + ByteTrack

Ce document décrit le runner dédié qui transforme une séquence MOT17 locale en
`tracks.parquet` évaluable par TrackEval. Il complète
`annotations/README.md` (format de la vérité terrain) et ne remplace ni le
pipeline magasin, ni le moteur de métriques interne.

## 1. Portée

- Jeu public : **MOT17**, split `train`, variante `FRCNN`.
- Le runner lit uniquement `img1/*.jpg`, `seqinfo.ini` et, pour l'évaluation,
  `gt/gt.txt`.
- Aucun téléchargement automatique : la licence MOTChallenge doit être acceptée
  et les fichiers placés localement sous `datasets/` (ignoré par Git).
- Un résultat MOT17 est un **benchmark public**. Il ne prouve ni la
  généralisation au magasin, ni la justesse du Re-ID, ni un nombre de clients.

## 2. Arborescence attendue

```text
datasets/MOT17/train/MOT17-04-FRCNN/
  seqinfo.ini
  img1/000001.jpg ... 001050.jpg
  gt/gt.txt                 # requis seulement pour l'évaluation
```

Le runner vérifie `seqLength`, `imDir`, `imExt`, `frameRate`, `imWidth` et
`imHeight` dans `seqinfo.ini`. Il refuse une frame manquante, dupliquée ou en
trop : une séquence partielle ne produit pas de piste silencieusement tronquée.

## 3. Split développement / test

Le split est déclaré dans `config/mot17_split.json` :

| Rôle | Séquences |
|---|---|
| `dev` (réglage) | `MOT17-02-FRCNN`, `MOT17-04-FRCNN`, `MOT17-05-FRCNN`, `MOT17-09-FRCNN` |
| `test` (verrouillé) | `MOT17-10-FRCNN`, `MOT17-11-FRCNN`, `MOT17-13-FRCNN` |

Règles :

1. Les seuils, le choix du modèle et les paramètres ByteTrack sont réglés
   **uniquement** sur `dev`.
2. Les métriques `test` ne doivent pas guider le réglage. Une exécution `test`
   ou `all` exige `--confirm-test`.
3. `MOT17-04-FRCNN` a déjà servi à un run exploratoire : il reste en `dev` et ne
   peut pas devenir la séquence de référence finale.
4. `dev` et `test` sont disjoints ; le chargeur refuse un recouvrement, une
   séquence MOT17 inconnue ou une variante différente de `FRCNN`.

## 4. Exécution

```powershell
# Une séquence de développement
& '.\.venv\python.exe' scripts\run_mot17.py `
  --sequence MOT17-04-FRCNN `
  --out runs\mot17_04_dev

# Toutes les séquences de développement
& '.\.venv\python.exe' scripts\run_mot17.py `
  --split dev `
  --out runs\mot17_dev

# Séquence de test : confirmation explicite obligatoire
& '.\.venv\python.exe' scripts\run_mot17.py `
  --sequence MOT17-10-FRCNN `
  --out runs\mot17_10_test `
  --confirm-test
```

Options principales :

| Option | Défaut | Rôle |
|---|---|---|
| `--dataset-root` | `datasets/MOT17` | racine contenant `train/<séquence>` |
| `--split-config` | `config/mot17_split.json` | séparation dev/test |
| `--model` | `models/yolo11n.pt` | poids YOLO |
| `--tracker` | `config/bytetrack.yaml` | configuration ByteTrack épinglée |
| `--conf` / `--iou` | `0.25` / `0.45` | seuils du détecteur |
| `--imgsz` | `1280` | taille d'inférence |
| `--device` | `cpu` | device Ultralytics |
| `--max-det` | `300` | détections max par frame |
| `--max-frames` | aucune | limite de diagnostic, jamais pour une mesure finale |
| `--force` | désactivé | écriture dans un dossier existant |
| `--dry-run` | désactivé | vérifie split/confirmation sans charger le modèle |

Le CLI vérifie le split et la confirmation **avant** de créer le dossier de
sortie. `--dry-run` ne crée rien et ne charge pas le modèle.

## 5. Sorties

Pour chaque séquence :

```text
runs/<id>/tracks.parquet
runs/<id>/manifest.json
```

`tracks.parquet` contient exactement
`frame_idx, track_id, x1, y1, x2, y2, conf`, avec `frame_idx` 0-based pour
correspondre à `scripts/evaluate_tracking.py`.

Le manifeste porte notamment :

- `status = "TRACKS_WRITTEN"` et
  `evaluation_scope = "mot17_public_benchmark"` ;
- `dataset.split` (`dev` ou `test`), `dataset.test_locked`, la variante et le
  protocole ;
- `sequence.n_frames`, la résolution, les fps et `frames_sha256` ;
- les paramètres du détecteur et les empreintes SHA-256 des poids, du tracker,
  du split et de `tracks.parquet` ;
- `processing.n_frames_processed`, `n_boxes`, `n_tracks`, durée et temps par
  frame ;
- une note explicite sur la portée non magasin et non Re-ID.

## 6. Évaluation

```powershell
& '.\.venv\python.exe' scripts\evaluate_tracking.py `
  --backend trackeval `
  --gt datasets\MOT17\train\MOT17-04-FRCNN\gt\gt.txt `
  --pred runs\mot17_04_dev `
  --seq-name MOT17-04-FRCNN `
  --out runs\mot17_04_dev\evaluation\tracking_trackeval.json
```

Le rapport TrackEval contient `HOTA`, `MOTA`, `IDF1`, `IDSW`, `Frag` et les
décomptes `CLR_TP/FP/FN`. La porte MS3 interne (`IDF1 ≥ 0,65`,
`MOTA ≥ 0,60`, `IDSW_rate ≤ 0,15`) reste un garde-fou séparé : elle n'est pas
une revendication de performance magasin.

## 7. Run exploratoire déjà mesuré

Un run exploratoire existe sous `runs/mot17_yolo11n_1280_conf025/` (ignoré par
Git) : `MOT17-04-FRCNN`, `yolo11n.pt`, `imgsz=1280`, `conf=0.25`, ByteTrack
épinglé. Il a produit `HOTA ≈ 0,483`, `MOTA ≈ 0,479`, `IDF1 ≈ 0,574` et
échoue les trois seuils MS3 (`IDF1 0,574 < 0,65`, `MOTA 0,479 < 0,60`,
`IDSW_rate 0,892 > 0,15`).

Ce chiffre est **exploratoire et non publiable comme KPI produit** :

- il porte sur une seule séquence `dev`, déjà utilisée pour le diagnostic ;
- il ne mesure pas le magasin, le Re-ID, ni un comptage client ;
- il ne doit pas être présenté comme une performance de production.

Toute mesure `test` doit être produite après gel des choix `dev`, avec
`--confirm-test`, et présentée avec la même portée explicite.

## 8. Reproductibilité

- Les images sont lues dans l'ordre numérique strict `1..seqLength`.
- `frames_sha256` identifie la séquence d'entrée ; les empreintes du modèle, du
  tracker et du split sont dans le manifeste.
- Les paramètres ByteTrack sont ceux de `config/bytetrack.yaml` ; ne pas les
  modifier entre deux runs comparés.
- Le temps d'inférence est informatif : il dépend de la machine et ne constitue
  pas un benchmark temps réel.
