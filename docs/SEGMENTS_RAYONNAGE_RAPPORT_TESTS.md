# Rapport de tests — segments de rayonnage multiples par zone

Date : 2026-12-04. Environnement : `.venv` du projet, Python 3.13, pytest, Ruff.

## 1. Commandes exécutées et résultats

| Commande | Résultat |
|---|---|
| `pytest -o addopts='' -q --tb=short tests/test_shelf_segments.py` | **13 passed** |
| `pytest -o addopts='' -q --tb=short tests/test_pipeline_shelf_segments.py` | **6 passed** |
| `pytest -o addopts='' -q --tb=short tests/test_shelf_distance.py tests/test_pipeline_shelf_distance.py tests/test_shelf_annotation.py tests/test_zone_annotator_tools.py` | **44 passed** (non-régression D-42 → D-45) |
| `pytest -o addopts='' -q --tb=short tests/test_foot_point.py` | **18 passed** (solution B, clic du pied, résolution active/archivée) |
| `pytest -o addopts='' -q --tb=short tests/test_geometry_audit.py` | **11 passed** (pack d'audit géométrique + lecteur guidé) |
| `pytest -o addopts='' -q --tb=short tests/test_shelf_kpi.py` | **7 passed** (KPI terrain : Wilson, inclusions, exclusions) |
| `pytest -o addopts='' -q --tb=short tests/test_ground_plane.py` | **8 passed** (homographie du plan sol) |
| `pytest -o addopts='' -q --tb=short tests/test_convert_ground_plane_measurements.py` | **12 passed** (gabarit CSV → JSON) |
| `pytest -o addopts='' -q --tb=short` (suite complète, streaming non suivi inclus) | **523 passed, 1 skipped** |
| `ruff check src/shopsight/foot_point.py scripts/annotate_shelf_foot_points.py scripts/recompute_shelf_foot_distances.py tests/test_foot_point.py` | **All checks passed** |
| `ruff check src tests scripts` | **All checks passed** |
| `py_compile` sur les 4 fichiers Python de la solution B | **OK, aucune erreur** |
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
| **T15** | `tests/test_foot_point.py` | Clic du pied réel indépendant du `bottom-center` : bornage, effacement, non-visible, persistance CSV, recalcul `human_only` / `machine_only` / `both_match` / `neither`, refus d'un pied hors image, aucun chiffre si `foot_not_visible` ou `not_annotated`, garde-fou contre le clic sur une autre personne, panneau repliable et onglet `AIDE` | **vert (nouveau, 18 tests)** |

## 2.1 Tests de la solution B (pied cliqué)

| Propriété | Test | Résultat |
|---|---|---|
| Clic borné et réversible | `test_foot_point_draft_clamps_clears_and_marks_not_visible` | vert |
| Rendu sans mutation de l'image source | `test_draw_foot_point_does_not_mutate_source_frame` | vert |
| Persistance des clics et lignes en attente | `test_build_foot_point_rows_records_clicks_and_pending_rows` | vert |
| Pied non visible sans coordonnées inventées | `test_build_foot_point_rows_marks_not_visible_without_coordinates` | vert |
| Repère machine chargé depuis le Parquet, fichier absent toléré | `test_load_original_points_maps_samples_and_tolerates_missing_file` | vert |
| Boîte cible chargée depuis `tracks.parquet`, fichier absent toléré | `test_load_target_boxes_maps_samples_and_tolerates_missing_file` | vert |
| Refus d'un clic sur une autre personne / au-dessus du pied | `test_foot_click_is_consistent_rejects_another_person` | vert |
| Onglet `AIDE` cliquable et message du panneau replié | `test_panel_tab_hit_and_message_wrapping` | vert |
| Recalcul qui confirme l'humain | `test_recompute_at_human_foot_confirms_human_label` | vert |
| Recalcul qui confirme la machine | `test_recompute_at_human_foot_confirms_machine_label` | vert |
| Aucun chiffre sans pied visible | `test_recompute_does_not_invent_distance_when_foot_is_not_visible` | vert |
| Refus d'un pied hors image | `test_recompute_rejects_foot_outside_image` | vert |
| Source machine tracée et colonnes stables | `test_result_rows_follow_declared_columns` | vert |
| Résolution active, archivée ou introuvable | `test_resolve_machine_segment_prefers_active_then_archive` | vert |
| Candidats actifs pour une zone archivée | `test_recompute_uses_active_candidates_for_archived_machine_zone` | vert |
| Zone archivée sans segment actif : aucun chiffre | `test_recompute_archived_machine_without_active_zone_has_no_figure` | vert |
| Segment machine non résolu : aucun chiffre | `test_recompute_unresolved_machine_segment_is_reported_without_figures` | vert |
| Aller-retour CSV et compteurs | `test_foot_point_csv_roundtrip_and_summary` | vert |

Ces tests utilisent des fixtures synthétiques. Les clics humains réels sont
enregistrés séparément dans `foot_point_review.csv` ; ils ne sont pas simulés par
les tests.

## 2.2 Tests de l'audit géométrique (D-47)

| Propriété | Test | Résultat |
|---|---|---|
| Parsing des frames (dédoublonnage, bornes) | `test_parse_frame_indices_dedup_and_order`, `test_parse_frame_indices_rejects_invalid_values` | vert |
| Tolérance proportionnelle à la diagonale | `test_tolerance_px_is_a_diagonal_ratio` | vert |
| Recadrage borné à l'image | `test_crop_window_contains_segment_and_stays_in_image`, `test_crop_window_clamps_at_borders` | vert |
| Champs humains vides par contrat | `test_audit_columns_keep_human_fields_empty_by_contract` | vert |
| Groupement par segment et ordre stable | `test_group_by_segment_preserves_order_and_skips_blank_ids` | vert |
| Mise à l'échelle et pointillés du lecteur | `test_fit_scale_fits_both_dimensions`, `test_dashed_segments_cover_the_line_and_reject_degenerate_input` | vert |
| Mapping fenêtre et repli de résolution | `test_to_display_maps_and_clamps_to_the_window`, `test_video_size_falls_back_when_frames_are_missing` | vert |

Le lecteur guidé n'invente aucune décision : une ligne sans appui reste
`pending`. Le verdict réel du 2026-12-03 est dans `geometry_audit_decisions.csv`
(6 `confirmed`) ; il n'est pas simulé par les tests.

## 2.3 Tests du KPI et de la calibration sol

| Propriété | Test | Résultat |
|---|---|---|
| Intervalle de Wilson et bornes | `test_wilson_interval_known_value`, `test_wilson_interval_rejects_invalid_bounds`, `test_wilson_interval_stays_in_unit_range` | vert |
| Inclusions et exclusions pré-enregistrées | `test_exclusion_reason_requires_a_visible_foot`, `test_summarize_counts_agreements_and_exclusions` | vert |
| CSV par observation | `test_kpi_rows_mark_inclusion_and_agreement` | vert |
| Portée explicite du rapport | `test_report_is_explicit_about_scope_and_exclusions` | vert |
| Homographie image → plan sol | `test_homography_maps_known_points`, `test_planar_distance_uses_meters_of_the_world_plane` | vert |
| Points de contrôle et refus dégénérés | `test_control_point_errors_do_not_invent_accuracy`, `test_compute_homography_rejects_degenerate_inputs`, `test_apply_homography_rejects_invalid_points` | vert |
| Chargement JSON strict | `test_load_ground_plane_recomputes_the_homography`, `test_load_ground_plane_rejects_invalid_payloads`, `test_calibration_rejects_invalid_dimensions` | vert |

Aucune mesure terrain n'est simulée : les points d'homographie sont synthétiques
et `distance_m` reste `null` tant qu'aucune calibration réelle n'est fournie.

## 2.4 Tests du gabarit de calibration (2026-12-04)

| Propriété | Test | Résultat |
|---|---|---|
| Gabarit vide : aucune valeur préremplie | `test_template_requires_real_measurements` | vert |
| Conversion, écriture et rechargement | `test_build_write_and_reload_roundtrip` | vert |
| En-tête strict | `test_header_must_match_the_template` | vert |
| Identifiant dupliqué | `test_duplicate_point_id_is_rejected` | vert |
| Rôle inconnu | `test_unknown_role_is_rejected` | vert |
| Opérateur et date obligatoires | `test_operator_and_date_are_required` | vert |
| Frame unique | `test_mixed_frames_are_rejected` | vert |
| Point hors image | `test_point_outside_image_is_rejected` | vert |
| Points de calage alignés | `test_collinear_calibration_points_are_rejected` | vert |
| Au moins 4 calages et 1 contrôle | `test_four_calibration_points_and_one_control_are_required` | vert |
| Rôle en majuscules accepté | `test_lowercase_role_is_accepted` | vert |
| CLI et erreur de contrôle affichée | `test_cli_writes_json_and_reports_control_error` | vert |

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
  suite complète portée à **523 passed, 1 skipped** avec les 18 tests du pied
  cliqué, les 11 tests d'audit géométrique, les 7 tests du KPI, les 8 tests de
  calibration sol et les 12 tests de conversion du gabarit CSV.
- Correctif supplémentaire : `measured_segments_block()` filtre désormais les
  `NaN` de `shelf_nearest_id` (un `NaN` est truthy en Python et était reporté
  comme identifiant dans le manifeste au lieu du premier vrai segment).
- Fichiers non suivis préexistants (`.vscode/`, `docs/STREAMING_*`, `export_csv.py`,
  `src/shopsight/streaming/`, `tests/test_streaming_*.py`) : **non indexés**.
- `README.md` : **non modifié**.

## 5. État de clôture logicielle

La fonctionnalité logicielle est implémentée et les intégrations existantes sont
préservées (523 tests verts). La solution B (clic humain du pied réel) est livrée
et **exécutée le 2026-12-03** : `foot_point_review.csv` contient 4 clics
acceptés par le garde-fou (`S011`, `S012`, `S014`, `S015`) et 1 `PIED NON VISIBLE`
(`S013`) ; le recalcul produit `human_only` 4 et `foot_not_visible` 1. `S013`
reste non arbitré. L'audit géométrique direct du 2026-12-03 confirme les 6
segments, dont `Reyon_c` (frame 26, tolérance 14,58 px). Le protocole KPI est figé
(`docs/SEGMENTS_RAYONNAGE_KPI_TERRAIN.md`) et le socle d'homographie du plan sol
est livré (`src/shopsight/geometry/ground_plane.py`), sans mesure réelle.
`Reyon_c` est retiré de la configuration active depuis le 2026-12-04 ; le recalcul
sur les 5 segments actifs, avec l'archive datée pour retrouver la zone, reproduit
les mêmes comptes (`n=9`, `k=9`) et trace `machine_segment_source`. Le gabarit de
calibration `config/ground_plane_measurements_template.csv` et son convertisseur
sont livrés, mais aucune mesure réelle n'est saisie. Aucun KPI terrain publiable :
voir `docs/SEGMENTS_RAYONNAGE_VALIDATION_TERRAIN.md`.
