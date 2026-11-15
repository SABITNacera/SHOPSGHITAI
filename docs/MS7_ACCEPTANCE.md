# MS7 — Checklist d'acceptation manuelle du dashboard

**Statut global : `PENDING`.**

Cette checklist ne peut pas être signée par l'assistant : elle doit être
exécutée et signée par l'auteur du projet sur la machine de démonstration.
Tant que la section 3 n'est pas cochée et signée, le critère MS7 « checklist
d'acceptation manuelle signée » reste **`PENDING`**.

## 1. Contexte de la vérification

| Champ | Valeur |
|---|---|
| Date de vérification | `PENDING` |
| Opérateur | `PENDING` |
| Signature | `PENDING` |
| Machine | `PENDING` |
| Run utilisé | `PENDING` |
| Commande | `& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py -- --run runs\<run_id>` |

## 2. Preuves automatisées déjà acquises

| Élément | Résultat | Référence |
|---|---|---|
| 5 vues déclarées et exécutées sans exception | **PASS** : `Synthese`, `Zones`, `Heatmap`, `Trajectoires`, `Preuves M3` | `scripts/bench_dashboard.py` (`views_match = true`) |
| Performance sur artefacts d'échelle 1 h, cache chaud | **PASS synthétique** : médiane **0,4427 s**, max **0,4566 s** (< 2 s) | `runs/dashboard_bench/ms7_20261114/benchmark.json` (hors dépôt) |
| Base du benchmark | run réel de 97,991 s tuilé ×37 → **3 625,678 s** ; 539 682 lignes de tracks, 8 140 observations | même rapport |
| Artefact absent ou corrompu | message explicite, aucune exception | `tests/test_dashboard.py` |
| Filtres `video_id`, couche, catégorie, zone | testés sur tables synthétiques | `tests/test_dashboard.py` |
| Repli M3 `observations.parquet` → `engagement.parquet` | testé, mêmes fonctions que le pipeline | `tests/test_dashboard.py` |
| Colonnes PII interdites | détection et arrêt d'affichage | `tests/test_dashboard.py` |
| Vidéo de 1 h réelle | **`PENDING`** : aucune vidéo de 1 h fournie | `PROJECT_MAP.md` §5 |
| Rendu navigateur (peinture, latence locale) | **`PENDING`** : le benchmark mesure l'exécution headless, pas le rendu | `PROJECT_MAP.md` §5 |

## 3. Contrôles manuels à effectuer

Cocher `PASS` ou `FAIL` dans la colonne « Résultat ». Laisser `PENDING` tant que
le contrôle n'a pas été exécuté. Aucune case ne doit être cochée sans observation
réelle.

| # | Contrôle | Attendu | Résultat | Commentaire / preuve |
|---:|---|---|---|---|
| 1 | Lancement local | l'interface s'ouvre sur `127.0.0.1:8501` | `PENDING` | |
| 2 | Navigation | les 5 onglets sont visibles et cliquables | `PENDING` | |
| 3 | Filtre `video_id` | la liste des runs se restreint à la vidéo choisie | `PENDING` | |
| 4 | Filtre run | le run sélectionné est bien celui affiché | `PENDING` | |
| 5 | Filtre couche (Zones, Trajectoires, M3) | les tableaux et figures changent de couche | `PENDING` | |
| 6 | Filtre catégorie | seules les zones de la catégorie choisie restent | `PENDING` | |
| 7 | Filtre zone | seules les lignes de la zone choisie restent | `PENDING` | |
| 8 | État vide | un run sans `zone_metrics.parquet` affiche un message, pas une erreur | `PENDING` | |
| 9 | Artefact absent | un run sans `heatmap.npz` affiche un message explicite | `PENDING` | |
| 10 | Heatmap | matrice brute + rendu PNG, aucune frame vidéo ni crop de personne | `PENDING` | |
| 11 | Trajectoires | coordonnées pixels, tracks limités, aucune image brute de personne | `PENDING` | |
| 12 | Preuves M3 | score, `Bel/Pl/U/K`, décision, accord et incertitude visibles | `PENDING` | |
| 13 | Repli M3 | sans `observations.parquet`, l'avertissement de repli s'affiche | `PENDING` | |
| 14 | Avertissement sémantique | « engagement observé ≠ intention d'achat » visible | `PENDING` | |
| 15 | Portée d'évaluation | l'avertissement `same_clip` est visible | `PENDING` | |
| 16 | Absence de PII | aucun visage, nom, crop, biométrie ni identité nominale affichés | `PENDING` | |
| 17 | Performance perçue | les 5 vues restent utilisables sans attente visible | `PENDING` | |
| 18 | Vidéo de 1 h réelle | artefacts d'une vraie vidéo de 1 h chargés en < 2 s à cache chaud | `PENDING` | non disponible à ce jour |
| 19 | Rendu navigateur | temps de peinture mesuré dans le navigateur local | `PENDING` | non instrumenté à ce jour |

## 4. Signature

| Champ | Valeur |
|---|---|
| Résultat global | `PENDING` |
| Signé par | `PENDING` |
| Date | `PENDING` |
| Commentaires | |

Toute case `FAIL` doit être documentée ci-dessus et suivie d'une correction ou
d'un `PENDING` explicite dans `PROJECT_MAP.md` §5. Aucune signature ne peut être
antidatée.
