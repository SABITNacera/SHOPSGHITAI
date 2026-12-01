# Rapport de tests — segments de rayonnage multiples par zone

Date : 2026-11-30. Environnement : `.venv` du projet, Python 3.13, pytest, Ruff.

## 1. Commandes exécutées et résultats

| Commande | Résultat |
|---|---|
| `pytest -o addopts='' -q --tb=short tests/test_shelf_segments.py` | **13 passed** |
| `pytest -o addopts='' -q --tb=short tests/test_pipeline_shelf_segments.py` | **6 passed** |
| `pytest -o addopts='' -q --tb=short tests/test_shelf_distance.py tests/test_pipeline_shelf_distance.py tests/test_shelf_annotation.py tests/test_zone_annotator_tools.py` | **44 passed** (non-régression D-42 → D-45) |
| `pytest -o addopts='' -q --tb=short` (suite complète, streaming non suivi inclus) | **467 passed, 1 skipped** |
| `ruff check src tests scripts` | **All checks passed** |
| `py_compile` sur les 9 fichiers Python modifiés | **OK, aucune erreur** |
| `git diff --check` | voir §4 |

Le test ignoré est celui déjà documenté dans le projet (codec vidéo indisponible),
sans rapport avec cette mission.

## 2. Couverture T01–T14

| Test | Fichier | Sujet | Statut |
|---|---|---|---|
| T01 | `tests/test_shelf_distance.py` | Schéma `zones.json` inchangé, `extra="forbid"` | vert (existant) |
| T02 | idem | Géométrie par défaut non validée, coordonnées nulles | vert (existant) |
| T03 | idem | Bottom-center et `Detection.foot` | vert (existant) |
| T04 | idem | Rejet NaN, extrémités égales, hors image | vert (existant) |
| T05 | idem | Preuve visuelle obligatoire | vert (existant) |
| T06 | idem | Projection perpendiculaire bornée `t∈[0,1]` | vert (existant) |
| T07 | idem | Segment oblique | vert (existant) |
| T08 | idem | Normalisation par la diagonale, pas de mètres | vert (existant) |
| T09 | idem | `d_ref` absent → score `None` | vert (existant) |
| T10 | idem | `exp(-d/d_ref)` borné, `d_ref ∉ FusionConfig` | vert (existant) |
| T11 | idem | Garde-fou `pending_block`, projection refusée si non validé | vert (existant) |
| T12 | idem | `v_D` historique inchangé, pas de champs shelf dans `observations` | vert (existant) |
| **T13** | `tests/test_shelf_segments.py` | Distance **minimale** multi-segments d'une zone + `shelf_nearest_id` + `shelf_segments_count` ; exclusion de l'autre zone et du segment non confirmé | **vert (nouveau)** |
| **T14** | `tests/test_shelf_segments.py` | Validation géométrique **séparée** de `shelf_visual_confirmed` : géométrie seule → aucun chiffre ; confirmation avec preuve + note → calcul ; confirmation sans preuve rejetée | **vert (nouveau)** |

## 3. Tests additionnels demandés

| Propriété | Test | Résultat |
|---|---|---|
| Déterminisme (ordre des segments, ex æquo) | `test_tie_break_is_deterministic_regardless_of_input_order` (`a` gagne sur `b` dans les deux ordres) | vert |
| Déterminisme batch | `test_pipeline_multi_segments_is_deterministic` (deux `run_id` → Parquet identique) | vert |
| Projections bornées | `test_projection_is_bounded_for_normalized_segments` (`t=1`, distance au-delà du segment) | vert |
| Normalisation `0..1` | `test_normalization_uses_image_diagonal_and_never_meters`, `test_coordinates_are_masked_until_geometry_validation` | vert |
| Résolution cohérente | `test_resolution_mismatch_is_rejected`, `test_pipeline_rejects_resolution_mismatch` | vert |
| Multi-zones / multicouche | `test_multi_zone_isolation`, `test_layer_isolation`, `test_segment_set_helper_filters_by_zone_and_publication` | vert |
| Non-régression DST/M3 | `test_multi_segments_do_not_change_legacy_dst_and_v_d` + T12 existant | vert |
| Batch | `test_pipeline_multi_segments_writes_additive_artifact` (colonne ajoutées, ids, compteur, `distance_m` absent) | vert |
| Streaming | `test_streaming_sink_uses_the_same_pure_geometry` : `Detection.foot` alimente la même fonction pure ; suite `test_streaming_*.py` existante préservée | vert |
| Garde-fou publication | `test_pipeline_without_visual_confirmation_stays_pending` (aucun artefact, bloc `PENDING`) | vert |
| CLI | `test_cli_exposes_multi_segment_option` | vert |

Les coordonnées utilisées dans ces tests sont des **fixtures synthétiques** ; aucune
confirmation visuelle réelle n'y est simulée.

## 4. Vérifications transverses

- `ruff check src tests scripts` : aucune erreur. Les fichiers `legacy/` conservent
  leur style historique (non inclus dans la cible Ruff habituelle du projet) ; seules
  les lignes ajoutées y ont été contrôlées à la lecture.
- `py_compile` : aucun échec de syntaxe sur les fichiers modifiés.
- `git diff --check` : propre.
- Trois correctifs ajoutés après la première passe : la référence de preuve est
  désormais absolue à l'annotation (un chemin relatif était préfixé deux fois au
  rechargement), `ZoneAnnotator.load()` accepte le format v2 de `zones.json`
  (un objet `{version, zones}` provoquait auparavant un `TypeError`), et
  `--preload-zones` charge les zones existantes **dans l'écran d'annotation**
  sans les réécrire (`--load` reste un aperçu), la touche `H` masque la
  barre d'aide, et une barre HUD cliquable (`1 POLY`…`Q FIN`) permet d'utiliser
  l'annotateur à la souris quand le focus clavier OpenCV n'est pas capté (avec
  `DEL` pour retirer un segment déjà tracé). Chacun a son test de non-régression ;
  suite complète portée à **467 passed, 1 skipped**.
- Correctif supplémentaire : `measured_segments_block()` filtre désormais les
  `NaN` de `shelf_nearest_id` (un `NaN` est truthy en Python et était reporté
  comme identifiant dans le manifeste au lieu du premier vrai segment).
- Fichiers non suivis préexistants (`.vscode/`, `docs/STREAMING_*`, `export_csv.py`,
  `src/shopsight/streaming/`, `tests/test_streaming_*.py`) : **non indexés**.
- `README.md` : **non modifié**.

## 5. État de clôture logicielle

La fonctionnalité logicielle est implémentée et les intégrations existantes sont
préservées (467 tests verts). La validation terrain reste une étape distincte et
non réalisée : voir `docs/SEGMENTS_RAYONNAGE_VALIDATION_TERRAIN.md`.
