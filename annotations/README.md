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

```powershell
& '.\.venv\python.exe' scripts\evaluate_m3.py --run runs\<id> --labels annotations\m3_labels.csv
```

## Portes non couvertes par ces gabarits

| Porte | Donnée requise | Statut |
|---|---|---|
| IDF1 / MOTA / IDSW (MS3) | `gt.txt` MOTChallenge avec identités stables | `PENDING` |
| Justesse `employee_zone` | labels employés/clients indépendants | `PENDING` |
| Performance sur vraie vidéo de 1 h | vidéo de 1 h (les vidéos fournies font ≤ 98 s) | `PENDING` |
| Re-ID cross-camera | jeu inter-caméras | hors périmètre v1 |
| Checklist MS7 | exécution et signature par l'auteur | `PENDING` |
