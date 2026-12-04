# Protocole KPI terrain — proximité au rayonnage

Date du protocole : 2026-12-03. Date du calcul : 2026-12-04.
Statut : **protocole figé, KPI calculé sur un sous-ensemble, résultat exploratoire
non publiable comme performance terrain**.
Aucune valeur de performance n'est revendiquée : 6 observations sur 15 sont
exclues pour pied non visible.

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

## 3bis. Résultat calculé le 2026-12-04

Fichiers : `foot_point_review_all15.csv`, `foot_point_results_all15.csv`,
`shelf_kpi.csv`, `shelf_kpi_report.md`.

```
n = 9, k = 9, p = 100,0 %, IC95 % Wilson = [70,1 % ; 100,0 %]
accord machine = 5 / 9 (55,6 %) ; accord pied = 9 / 9 (100,0 %)
both_match = 5 ; human_only = 4 ; machine_only = 0 ; neither = 0
```

Exclusions (pied non visible) : `S002`, `S004`, `S005`, `S008`, `S009`, `S013`.

Les 4 clics `human_only` sont `S011`, `S012`, `S014`, `S015` : ce sont les
coordonnées canoniques restaurées dans la fiche 15 après que la session d'annotation
les a marqués `PIED NON VISIBLE` sans coordonnées. Aucune coordonnée n'a été
inventée. Le résultat reste exploratoire : échantillon non aléatoire, `n = 9`,
6 exclusions, intervalle large, `S013` non arbitré.

Ce calcul a été produit **avant** le retrait de `Reyon_c` de la configuration
active (2026-12-04). Pour le rejouer à l'identique, passer explicitement
`--segments runs/20261201T101244Z_becc10/human_validation/geometry_audit/shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json`.

Avec la configuration active à 5 segments, les observations dont
`machine_segment_id=Reyon_c` restent calculables : l'archive datée fournit leur
**zone** et la géométrie de référence du segment machine retiré pour la colonne
diagnostique `d(machine)`, tandis que le segment le plus proche est choisi
uniquement parmi les segments publiables **actifs** de cette zone. La source est
tracée par `machine_segment_source` (`active`, `archived`, `unresolved`,
`not_evaluated`). Le recalcul du 2026-12-04 sur la configuration active donne les
mêmes comptes `n = 9`, `k = 9`, avec `archived` pour `S011`, `S012`, `S014`,
`S015` et `active` pour les autres. Ces artefacts sont
`foot_point_results_active_config.csv`,
`foot_point_report_active_config.md`, `shelf_kpi_active_config.csv` et
`shelf_kpi_active_config_report.md`.

Une observation dont le segment machine n'existe ni dans la configuration active
ni dans l'archive est signalée `machine_segment_unresolved` : aucune zone n'est
inventée et aucun chiffre n'est produit.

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
   dans les résultats de recalcul. Aucune coordonnée n'est inventée.
3. Exclure aussi `machine_segment_unresolved` (segment machine absent des
   configurations active et archivée) et `no_publishable_segment` (aucun segment
   publiable dans la zone). Ces exclusions sont reportées, pas comptées comme
   échecs.
4. `S013` est exclue si son pied reste non visible ; elle est reportée comme
   exclue, pas comme échec.
5. Ne jamais remplacer une observation exclue par une autre frame sans le
   documenter ; toute substitution crée une nouvelle observation datée.
6. Le dénominateur publié est le nombre d'observations **incluses**, pas 15.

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
  --segments runs/20261201T101244Z_becc10/human_validation/geometry_audit/shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json `
  --output runs/20261201T101244Z_becc10/human_validation/foot_point_results_all15.csv `
  --report runs/20261201T101244Z_becc10/human_validation/foot_point_report_all15.md

python scripts/compute_shelf_kpi.py `
  --results runs/20261201T101244Z_becc10/human_validation/foot_point_results_all15.csv
```

Avec la configuration active à 5 segments, l'archive fournit la zone et la
géométrie de référence du segment machine retiré, sans jamais devenir candidate :

```powershell
python scripts/recompute_shelf_foot_distances.py `
  --review-csv runs/20261201T101244Z_becc10/human_validation/foot_point_review_all15.csv `
  --segments config/shelf_segments_reel.json `
  --archived-segments runs/20261201T101244Z_becc10/human_validation/geometry_audit/shelf_segments_reel_avant_retrait_Reyon_c_2026-12-04.json `
  --output runs/20261201T101244Z_becc10/human_validation/foot_point_results_active_config.csv `
  --report runs/20261201T101244Z_becc10/human_validation/foot_point_report_active_config.md

python scripts/compute_shelf_kpi.py `
  --results runs/20261201T101244Z_becc10/human_validation/foot_point_results_active_config.csv `
  --output runs/20261201T101244Z_becc10/human_validation/shelf_kpi_active_config.csv `
  --report runs/20261201T101244Z_becc10/human_validation/shelf_kpi_active_config_report.md
```

## 9. Ce qui reste interdit

- Publier un pourcentage sans `n`, sans intervalle et sans la liste des
  exclusions.
- Présenter `distance_px` ou `distance_norm_diag` comme des mètres.
- Injecter le score dans `v_D` ou modifier le `v_D` historique.
- Conclure à une performance terrain à partir de 15 observations non
  aléatoires.
