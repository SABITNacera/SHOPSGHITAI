# Protocole KPI terrain — proximité au rayonnage

Date : 2026-12-03. Statut : **protocole figé, KPI non encore calculé**.
Aucune valeur de performance n'est publiée tant que les 15 observations ne sont
pas cliquées au pied et que le calcul n'a pas été exécuté.

## 1. Objet

Mesurer si le **segment de rayonnage le plus proche du pied réel** d'une
personne correspond au segment désigné par l'humain, et quantifier l'effet du
point `bottom-center` machine. Ce n'est ni un taux de conversion, ni un
engagement d'achat, ni une distance en mètres.

## 2. Unité et définitions

| Terme | Définition |
|---|---|
| Observation | Une personne identifiée par `sample_id` (frame + track), avec un segment humain de référence. |
| Segment humain | `human_segment_id` de `comparison.csv`, désigné par l'humain. |
| Segment machine | Segment le plus proche du `bottom-center` machine, `machine_segment_id`. |
| Pied réel | Point cliqué par l'humain dans `foot_point_review_all15.csv` ; jamais déduit ni interpolé. |
| Segment au pied | `nearest_at_human_foot` : segment publiable le plus proche du pied cliqué. |

## 3. Métrique principale

- **Accord au pied** : `nearest_at_human_foot == human_segment_id`.
- `n` = observations incluses avec un pied cliqué visible.
- `k` = nombre d'accords au pied.
- `p` = `k / n`.
- Intervalle de confiance à 95 % : **Wilson**, car `n` est petit et `p` proche
  des bornes.

Format de publication obligatoire :

```
n = <n>, k = <k>, p = <p> %, IC95 % Wilson = [<borne basse> ; <borne haute>]
```

## 4. Comparaison appareillée (même `n`)

| Indicateur | Définition |
|---|---|
| Accord machine | `human_segment_id == machine_segment_id` (le `bottom-center` tombe sur le segment humain). |
| Accord pied | `nearest_at_human_foot == human_segment_id`. |
| `both_match` | Machine et pied concordent avec l'humain. |
| `human_only` | Le pied corrige la machine : seul le pied retrouve l'humain. |
| `machine_only` | La machine retrouve l'humain, pas le pied : clic ou cible à réexaminer. |
| `neither` | Un troisième segment est le plus proche au pied. |

On publie les deux accords sur le **même échantillon**, plus le tableau des
quatre catégories. Aucun test de significativité n'est revendiqué à `n = 15` :
les comptes bruts suffisent.

## 5. Inclusion et exclusion (pré-enregistrées)

1. Inclure les 15 observations de `comparison.csv`.
2. Exclure une observation si le pied est `foot_not_visible` ou `not_annotated`
   dans `foot_point_results_all15.csv`. Aucune coordonnée n'est inventée.
3. `S013` est exclue si son pied reste non visible ; elle est reportée comme
   exclue, pas comme échec.
4. Ne jamais remplacer une observation exclue par une autre frame sans le
   documenter ; toute substitution crée une nouvelle observation datée.
5. Le dénominateur publié est le nombre d'observations **incluses**, pas 15.

## 6. Biais de sélection

Les 15 observations ne sont **pas un échantillon aléatoire** : les 5 désaccords
`S011`–`S015` ont été sur-représentés pour étudier le point de mesure. Le KPI
décrit donc cet échantillon, il n'estime pas la prévalence des désaccords dans
le magasin. Toute généralisation est interdite.

## 7. Interprétation

- Si `human_only` domine : le `bottom-center` déplaçait le résultat, la
  géométrie confirmée le 2026-12-03 n'est pas en cause.
- Si `machine_only` ou `neither` apparaissent : réexaminer le clic, la cible ou
  le segment avant toute conclusion.
- Un accord au pied ne prouve ni l'intention d'achat, ni la généralisation, ni
  la justesse des comptages.

## 8. Commandes

```powershell
python scripts/annotate_shelf_foot_points.py `
  --review-csv runs/20261201T101244Z_becc10/human_validation/foot_review_all15_source.csv `
  --output runs/20261201T101244Z_becc10/human_validation/foot_point_review_all15.csv `
  --reviewer "SABIT Nacera" --review-date "03/12/2026"

python scripts/recompute_shelf_foot_distances.py `
  --review-csv runs/20261201T101244Z_becc10/human_validation/foot_point_review_all15.csv `
  --output runs/20261201T101244Z_becc10/human_validation/foot_point_results_all15.csv `
  --report runs/20261201T101244Z_becc10/human_validation/foot_point_report_all15.md

python scripts/compute_shelf_kpi.py `
  --results runs/20261201T101244Z_becc10/human_validation/foot_point_results_all15.csv
```

## 9. Ce qui reste interdit

- Publier un pourcentage sans `n`, sans intervalle et sans la liste des
  exclusions.
- Présenter `distance_px` ou `distance_norm_diag` comme des mètres.
- Injecter le score dans `v_D` ou modifier le `v_D` historique.
- Conclure à une performance terrain à partir de 15 observations non
  aléatoires.
