# Calibration du plan sol par homographie

Date : 2026-12-03. Statut : **socle logiciel livré, aucune mesure terrain, aucune
conversion en mètres**.

`distance_m` reste `null` et `v_D` reste inchangé tant qu'aucune calibration
réelle n'est fournie.

## 1. Pourquoi un simple `pixels_per_meter` ne suffit pas

- La caméra est inclinée : un même écart de pixels ne vaut pas la même distance
  au premier plan et au fond.
- Le pied d'une personne est sur le **plan sol**, la façade d'un rayonnage est
  verticale. Convertir une distance pied-façade avec une seule échelle mélange
  deux plans.
- Une homographie du plan sol traite la perspective, à condition que les points
  de calage soient réellement mesurés dans ce plan.

## 2. Mesures nécessaires (à faire sur place)

1. Choisir une zone commerciale et une frame de référence à la résolution exacte
   de la vidéo (634×360 pour le run actuel).
2. Mesurer au mètre ruban **4 à 6 points au sol**, répartis dans la zone :
   - éviter trois points alignés ;
   - couvrir le premier plan et le fond de la zone ;
   - noter pour chacun sa position image `(x, y)` en pixels et sa position sol
     `(X, Y)` en mètres, dans un repère sol choisi (origine et axes notés).
3. Mesurer **un point de contrôle supplémentaire**, non utilisé pour le calage,
   pour estimer l'erreur de reprojection.
4. Documenter : date, opérateur, mètre ruban, repère sol, frame utilisée.

Aucune valeur n'est fournie par défaut : les points ci-dessus doivent être
relevés, pas estimés à partir de l'image.

## 3. Format JSON

Exemple de **structure** (les valeurs sont à remplacer par des mesures réelles) :

```json
{
  "version": 1,
  "image_width": 634,
  "image_height": 360,
  "world_unit": "m",
  "source_image": "frame_source_634x360.png",
  "points": [
    {"name": "P1", "image": [0, 0], "world": [0, 0]},
    {"name": "P2", "image": [0, 0], "world": [0, 0]},
    {"name": "P3", "image": [0, 0], "world": [0, 0]},
    {"name": "P4", "image": [0, 0], "world": [0, 0]}
  ],
  "control_points": [
    {"name": "C1", "image": [0, 0], "world": [0, 0]}
  ]
}
```

Le chargeur refuse : moins de 4 points, points alignés, coordonnées non finies,
point hors image, unité autre que `m`, version inconnue. Les valeurs `[0, 0]`
ci-dessus sont volontairement invalides comme mesure et ne doivent pas être
utilisées telles quelles.

## 4. Module livré

`src/shopsight/geometry/ground_plane.py` :

| Fonction | Rôle |
|---|---|
| `compute_homography(image_points, world_points)` | DLT à partir d'au moins 4 points mesurés, refuse les configurations dégénérées |
| `apply_homography(H, point)` | projette un point image dans le plan sol |
| `planar_distance_m(H, a, b)` | distance planaire en mètres entre deux points image |
| `control_point_errors_m(H, controls)` | écarts de reprojection sur des points de contrôle |
| `load_ground_plane(path)` | charge un JSON strict et recalcule `H` |
| `GroundPlaneCalibration` | homographie + taille d'image + points, avec `distance_m()` |

Tests : `tests/test_ground_plane.py` (8 tests synthétiques). Ils vérifient la
géométrie, pas une mesure terrain.

## 5. Utilisation prévue pour le rayonnage

La distance cliente-rayon en mètres exige **deux points sur le plan sol** :

1. le pied cliqué par l'humain ;
2. la **base** du rayonnage au sol, à proximité du pied.

Le segment actuel de `config/shelf_segments_reel.json` suit la façade vue de la
caméra ; il ne donne pas directement la base au sol. Une annotation spécifique
de la ligne de base (ou une projection argumentée) reste à définir avant toute
conversion. Tant que ce point n'est pas mesuré, `distance_m` reste `null`.

## 6. Erreur et interprétation

- Publier l'erreur de reprojection du point de contrôle, en mètres.
- Refuser une calibration dont l'erreur dépasse la tolérance fixée avant mesure
  (à décider explicitement, par exemple 5 cm ou 10 cm selon la zone).
- Une distance en mètres reste une estimation planaire : elle ne mesure ni la
  hauteur, ni l'engagement, ni l'intention d'achat.
- Aucune injection dans `v_D` sans A/B distinct et décision tracée.
