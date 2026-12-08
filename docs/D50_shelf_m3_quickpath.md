# D-50 — Sensibilité de M3 à la distance d'étagère (chemin rapide)

> **Statut :** proposition, non encore intégrée à `PROJECT_MAP.md`.
> **Portée :** analyse hors ligne des artefacts existants ; aucun changement du pipeline, aucun changement des chapitres 4–5.
> **Date :** 2026-12-08.
> **Runs :** `20261105T090422Z_171ff1` (calibration, référence E1–E5/M3) et `20261206T121243Z_c262d4` (évaluation).
> **Vidéo :** `legacy/cctv_heatmap/HD_CCTV.mp4`, SHA-256 `2e2b3f67d1ac…`, 634 × 360 ; `config/zones.json` SHA-256 `27cf48fc621e…`.
> **Commande :**
> `python scripts/evaluate_m3_variants.py --run runs/20261105T090422Z_171ff1 runs/20261206T121243Z_c262d4 --calibration-run runs/20261105T090422Z_171ff1 --out runs/_m3_variants_quick.csv`

## 1. Objet

Tester si la distance au segment d'étagère peut remplacer la source `D` (modèle **M1**) ou être ajoutée comme quatrième source (modèle **M2**), sans relancer le pipeline. Les artefacts de sortie sont :

- `runs/_m3_variants_quick.csv` : toutes les variantes ;
- `runs/_m3_variants_quick_rows.csv` : scores `belief_e`/`weighted_score` par ligne et par variante ;
- `runs/_m3_variants_quick_homogeneity.csv` : corrélation `D`–`S` par zone ;
- le présent document, gabarit de décision D-50.

Le script recalcule la distance au segment de la zone commerciale à partir de `tracks.parquet` et `segments.parquet`, agrège par couple `(track, zone)` comme le fait M3, puis rejoue la fusion sur les mêmes observations. La couche fonctionnelle conserve `D` : aucune étagère n'y est définie.

## 2. Définition de `d_ref` (jeu indépendant)

`d_ref` est estimé sur le **run A**, distinct du run B évalué. La distance normalisée est `distance_px / hypot(634, 360)` ; l'agrégat est la moyenne par couple `(track, zone)`, conformément à l'évidence M3.

| Quantile | `d_ref` normalisé |
|---|---:|
| Q25 | 0,061839 |
| **Médiane** | **0,117063** |
| Q75 | 0,170026 |

`n = 110` couples `(track, zone)` commerciaux sur le run A. La médiane est la valeur centrale retenue pour l'analyse ; Q25 et Q75 servent uniquement de sensibilité. Aucun choix n'a été fait sur le résultat de fusion.

**Couverture au niveau des lignes M3 :**

| Run | Lignes M3 | Lignes commerciales | Couvertes par un segment |
|---|---:|---:|---:|
| A `20261105T090422Z_171ff1` | 220 | 110 | 110/110 |
| B `20261206T121243Z_c262d4` | 210 | 105 | 105/105 |

Les 1 550 points hors zone du run B ne créent pas de ligne M3 : la couverture utile est complète sur la couche commerciale. La couche fonctionnelle reste sans étagère, ce qui interdit un remplacement global de `D`.

## 3. Homogénéité `D`–`S` par zone

Spearman entre `v_D` (proximité au centroïde) et `v_S` (proximité à l'étagère, `d_ref` médian), sur les lignes commerciales :

| Zone | Run A (n) | ρ A | Run B (n) | ρ B |
|---|---:|---:|---:|---:|
| 0 `point_de_vente` | 62 | **−0,5945** | 59 | **−0,6358** |
| 1 `zone_produits` | 37 | +0,1152 | 35 | +0,1305 |
| 2 `sas_entree` | 11 | +0,8909 | 11 | +0,8909 |

La relation change de signe et d'intensité selon la zone, de façon **reproductible sur les deux runs**. Une fiabilité `r_S` et un `d_ref` **globaux** ne sont donc pas défendables : il faudrait un paramétrage par zone, ou rejeter l'injection.

## 4. Résultats M0 / M1 / M2

`changed_vs_stored` = nombre de lignes dont la décision M3 change par rapport à la décision livrée (M0). Les poids n'affectent que la branche du score pondéré ; la décision DST dépend de `r`, `k` et `d_ref`.

**Contrôle M0 :** 0 ligne changée sur les deux runs (220/220 et 210/210). La réplication est exacte.

| Run | Modèle | Variantes | Décisions changées | Conflit moyen | Ignorance moyenne |
|---|---|---|---:|---:|---:|
| A | M0 | 1 | 0 | 0,4209 | 0,0376 |
| A | M1 (`D` remplacé) | 6 | 28–35 | 0,4160–0,4323 | 0,0377–0,0390 |
| A | M2 (`S` ajouté) | 27 | 13–32 | 0,4807–0,5260 | 0,0259–0,0313 |
| B | M0 | 1 | 0 | 0,2966 | 0,0509 |
| B | M1 (`D` remplacé) | 6 | 25–33 | 0,2906–0,3215 | 0,0511–0,0533 |
| B | M2 (`S` ajouté) | 27 | 8–26 | 0,3665–0,4261 | 0,0350–0,0425 |

Lecture :

- **M1** change 25 à 35 décisions sur 210–220, avec un conflit du même ordre que M0 sur A et légèrement supérieur sur B. Sans étiquettes, aucune preuve que ces changements sont des corrections.
- **M2** change 8 à 32 décisions et augmente nettement le conflit (jusqu'à 0,526 sur A), tout en baissant l'ignorance. La baisse de `U` vient de l'ajout d'une source, pas d'une preuve : c'est le risque de surconfiance à surveiller.
- Les poids `w_S` (0,10–0,20) ne changent **aucune** décision DST ; ils ne déplacent que le score pondéré. Ils ne doivent donc pas être présentés comme un levier de calibration du classifieur.

## 5. Décision proposée

**Maintien de M0** : la distance d'étagère reste un diagnostic en pixels, non injecté dans M3.

Motifs opposables :

1. Pas de calibration métrique (`ppm` absent, `calibration_status = PENDING`) : `d_ref` reste une échelle normalisée, pas une distance physique.
2. Pas de vérité terrain d'engagement : aucune amélioration d'exactitude ne peut être revendiquée ; seule la stabilité est mesurée.
3. Relation `D`–`S` non homogène par zone, reproductible sur deux runs : un paramétrage global serait faux.
4. Instabilité élevée des décisions (M1 : 25–35 ; M2 : 8–32) et conflit accru pour M2, sans preuve de justesse.

Cette décision est cohérente avec les chapitres 4–5 livrés : M3 utilise `T`, `D`, `V` ; la distance d'étagère est décrite comme un diagnostic géométrique non injecté.

## 6. Gabarit de décision (à compléter si adoption ultérieure)

| Champ | Valeur |
|---|---|
| Identifiant | D-50 |
| Date | 2026-12-08 |
| Statut | Proposition — maintien M0 |
| Contexte | D-42/D-43/D-46 avaient reporté la sensibilité DST/M3 et la calibration mètres |
| Options examinées | M0 ; M1 (remplacement de `D`) ; M2 (ajout de `S`) |
| `d_ref` retenu | Aucun (M0) ; valeurs examinées : 0,061839 / 0,117063 / 0,170026 |
| Source de `d_ref` | Run A `20261105T090422Z_171ff1`, 110 couples `(track, zone)` |
| Seuils M3 | `Bel(E) >= 0,50`, marge `>= 0,10`, `u_max = 0,50` |
| Runs de preuve | A `20261105T090422Z_171ff1` ; B `20261206T121243Z_c262d4` |
| Artefacts | `runs/_m3_variants_quick.csv`, `runs/_m3_variants_quick_rows.csv`, `runs/_m3_variants_quick_homogeneity.csv` |
| Résultat | M0 reproduit exactement ; M1/M2 non adoptés |
| Limites | `same_clip` ; pas de `ppm` ; pas d'étiquettes ; couche fonctionnelle sans étagère |
| Conséquences | Chapitres 4–5 inchangés ; pipeline inchangé |
| Révocation | Calibration métrique disponible, étiquettes d'engagement, ou nouveau clip |

## 7. Ce qui ferait changer la décision

- Une calibration `ppm` fournie, permettant un `d_ref` métrique pré-déclaré.
- Un jeu d'étiquettes d'engagement (≥ 50, deux classes, split par piste) montrant un gain hors échantillon.
- Un `d_ref` et une fiabilité **par zone** validés, si l'hétérogénéité observée est confirmée sur un autre clip.
- Un nouveau clip magasin avec une géométrie d'étagère complète, y compris la couche fonctionnelle si un remplacement global est visé.

L'outillage de mesure est déjà en place : `scripts/evaluate_m3.py` calcule le
kappa de Cohen et les IC95 par piste ; `scripts/evaluate_m3_variants.py
--labels` produit les scores par ligne, l'AUC/Brier et les folds groupés pour
chaque variante. Il ne manque que les étiquettes.

Tant que ces éléments manquent, M0 reste la seule décision défendable.
