# Audit et architecture — segments de rayonnage multiples par zone

Date : 2026-11-30. Mission : plusieurs segments par zone commerciale, distance
normalisée minimale au segment validé le plus proche, séparation stricte entre
validation géométrique automatique et confirmation visuelle humaine.

## 1. Périmètre de l'audit

Audit **lecture seule** réalisé avant toute modification, sur deux axes :
géométrie → distance → artefact → pipeline/CLI, et association client → zone →
streaming/dashboard. Aucune coordonnée n'a été déduite de l'image jointe
`C:\Users\win\Pictures\Trait_distance.jpg` (634×360) : le modèle ne peut pas en
lire le contenu visuel. L'utilisateur a précisé son rôle = « preuve visuelle à
joindre », sans déclaration de confirmation.

## 2. Constats de l'audit

| Constat | Preuve | Conséquence pour la mission |
|---|---|---|
| Le trait existant est **unique, en pixels** | `geometry/shelf_line.py` : `x1/y1/x2/y2`, validateur qui les met à `None` tant que `validated != True` | Il faut un nouveau modèle normalisé `0..1`, distinct, sans casser l'API D-43. |
| Un seul booléen `validated` **confond** géométrie et preuve | `geometry/shelf_line.py` `_check_validation_state()` exige `visual_evidence_ref` dès `validated=True` | Il faut deux champs indépendants : `geometry_valid` et `visual_confirmed`. |
| Aucune notion de zone dans la géométrie | `ShelfDistanceResult` n'a ni `zone_id` ni `segment_id` proche | Ajout de champs **en fin de structure** (compatibilité ascendante) et jointure sur les `Observation` existantes. |
| `config/zones.json` est `extra="forbid"` et T01 interdit tout champ de segment | `zones.py:91`, `tests/test_shelf_distance.py:58-65` | La configuration multi-segments reste un **JSON distinct** ; `zones.json` n'est pas enrichi. |
| L'affectation client → zone existe déjà et utilise le **bottom-center** | `perception/detector.py:31-35` (`foot`), `spatial/zones.py:117-140`, `zones.py:131-159` | Aucun nouveau mécanisme d'affectation : réutilisation de `Observation.zone_for(layer)`. |
| Identifiant effectif = `(layer, zone_id)` | `zones.py:99-120` | Le calcul filtre sur les deux composants, pas sur le seul `zone_id`. |
| `v_D` historique = `exp(-reach_k * mean_dist_norm)` au centroïde | `spatial/indicators.py:344-384`, `config.py:46` (`reach_k=1.5`) | Le score de proximité du rayonnage est **distinct** et n'est pas injecté dans la fusion DST/M3. |
| `d_ref` n'a aucune valeur numérique par défaut | `geometry/shelf_line.py:36`, `cli.py:51-59`, `distance.py:80-92` | Conservation stricte : sans `d_ref`, `shelf_proximity_score` reste `None`. |
| Le streaming est un socle B1 non suivi, sans consommation de géométrie | `streaming/worker.py:32-33, 88-89`, `Sink = Callable[[FramePacket, list[Detection]], None]` | Le calcul pur reste partageable ; aucun fichier streaming n'est modifié ni indexé. |
| Le dashboard Streamlit est lecture seule | `dashboard/data.py:1-13`, `tests/test_dashboard.py:459-470` | Aucune modification du dashboard ; l'outil de dessin reste l'annotateur OpenCV legacy. |
| Schémas figés | `observations.parquet`/`OBSERVATION_COLUMNS`, `distance_norm_diag`, `zones.json` v2/6 zones | Ajout uniquement ; aucune colonne historique renommée, déplacée ou supprimée. |

## 3. Architecture proposée et retenue

```
Annotateur OpenCV (legacy)  →  config/shelf_segments.json  →  validateur strict
        (dessin + C)                (JSON distinct)            (2 validations)
                                                                     │
                                                                     ▼
                                                    calcul PUR (shopsight.geometry)
                                                    bottom-center + projection bornée
                                                    + min par zone + arrondi 6 déc.
                                                                     │
                                  ┌──────────────────────────────────┴───────────┐
                                  ▼                                              ▼
                          Batch : pipeline.run()                       Streaming : sink
                          shelf_distance.parquet                       Detection.foot
                          + bloc manifeste                              + même fonction pure
```

### 3.1 Couches

| Couche | Fichier | Rôle |
|---|---|---|
| Modèle | `geometry/shelf_segments.py` | `ShelfSegmentGeometry` (coordonnées `0..1`, `geometry_valid`, `visual_confirmed`, note, preuve, `d_ref`) et `ShelfSegmentSet` (résolution, zones, unicité des ids). Les coordonnées sont **masquées** tant que `geometry_valid` n'est pas `True`. |
| Validation | `geometry/validation.py` | `validate_shelf_segment_set()` et `load_shelf_segment_set()`. Géométrie : bornes `0..1`, extrémités distinctes, résolution identique à la vidéo. Confirmation : preuve existante + note explicite, **uniquement** si `visual_confirmed=True`. |
| Calcul pur | `geometry/distance.py` | `_projection()` bornée `[0,1]`, `project_to_normalized_segment()`, `compute_zone_shelf_distance_from_point()` : filtre `(layer, zone_id)` et `publishable`, distance minimale, départage lexicographique sur `segment_id`, normalisation par `hypot(width, height)`, `d_ref` explicite. |
| Pont artefact | `shelf_distance.py` | `SHELF_DISTANCE_COLUMNS` étendu **en fin de liste**, `compute_zone_shelf_distances()`, `measured_segments_block()`, `pending_block()` étendu. |
| Orchestration | `pipeline.py`, `cli.py` | `--shelf-segments`, chargement, `zone_lookup` issu des `Observation` existantes, bloc manifeste `shelf_line_distance`, écriture de `shelf_distance.parquet`. `--shelf-line` conservé (mutuellement exclusif). |
| Persistance outil | `shelf_segment_annotation.py` | Normalisation des clics, image de preuve commune `*_evidence.png`, ajout, confirmation explicite avec note, suppression, rendu des segments. |
| Interface | `legacy/cctv_heatmap/core/zone_manager.py`, `main.py` | Outil 2 = segments indépendant du polygone ; outil 3 = sélection de zone/segment ; `N` ajoute, `C` confirme, `Suppr` supprime, glisser déplace et **invalide** `visual_confirmed`. |

### 3.2 Séparation des validations (point non négociable)

- **A. Validation géométrique automatique** : déclenchée au dessin (`build_segment_entry`) et revérifiée au chargement. Elle ne produit **aucun** score et ne dit rien de la correspondance au rayonnage réel.
- **B. Confirmation visuelle humaine** : action explicite `C`, note obligatoire, référence de preuve existante. Un déplacement d'extrémité remet `visual_confirmed=False` et efface la note.
- Un segment n'est utilisé que si **A ET B** sont vrais (`publishable`). Sans segment publiable, le pipeline écrit un bloc `PENDING`, aucune ligne chiffrée, aucun artefact. Le mode legacy `--shelf-line` reste techniquement disponible mais son bloc manifeste porte `shelf_visual_confirmed=False` : il n'est donc **pas publiable** selon la nouvelle règle.

### 3.3 Compatibilité ascendante

- Colonnes historiques conservées dans l'ordre ; cinq champs ajoutés à la fin :
  `shelf_nearest_id`, `shelf_segments_count`, `shelf_visual_confirmed`, `zone_layer`, `zone_id`.
- `distance_norm_diag`, `observations.parquet`, `OBSERVATION_COLUMNS`, `v_D`, `reach_k`,
  `zones.json`, le dashboard et les fichiers streaming non suivis sont inchangés.
- Le calcul par zone n'introduit pas de nouvelle affectation : `zone_lookup` est
  construit à partir des `Observation` déjà produites. Les tracklets restent des
  chaînes, jamais des clients uniques.

### 3.4 Exemple de configuration

`config/shelf_segments_example.json` : 634×360, trois segments fictifs sur deux
zones commerciales, `visual_confirmed=false`, `d_ref=null`, `source_image`
explicitement marqué comme fictif. Chargement vérifié : 3 segments, **0 publiable**,
donc non publiable par construction. Aucune coordonnée réelle n'est inventée.

## 4. Décisions actées pendant la mission

1. JSON multi-segments distinct de `zones.json`.
2. Confirmation visuelle séparée, avec note et référence de preuve ; image jointe
   référencée comme support de preuve, sans lecture de son contenu ni confirmation déclarée.
3. Exemple fictif non publiable.
4. Départage déterministe en cas d'égalité : `segment_id` lexicographique le plus petit.
5. `--shelf-line` et `--shelf-segments` mutuellement exclusifs.
6. Calibration mètres et injection dans `v_D` reportées, hors de cette mission.
