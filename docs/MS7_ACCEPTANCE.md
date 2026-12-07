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
| 6 vues déclarées et exécutées sans exception | **PASS** : `Synthèse`, `Démonstration`, `Zones`, `Heatmap`, `Trajectoires`, `Preuves M3` | `scripts/bench_dashboard.py` (`views_match = true`) ; `AppTest` détecte l'élément `video` |
| Vue Démonstration : overlay du run et repli | **PASS headless** : `overlay.mp4` affiché si présent, message explicite sinon | `tests/test_dashboard.py` (`overlay_path`) ; `AppTest` sur `20261205T135318Z_0eddb2` |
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

**Observations du 2026-11-20, relevées à la demande explicite de l'auteur.**
Les contrôles marqués `OBSERVÉ` ont été exercés dans le navigateur intégré :
run complet `20261120T082434Z_5f8da7` sur le port 8502, run ancien
`20261105T090422Z_171ff1` sur le port 8503 pour le repli M3. Ces observations
ne valident pas la checklist : l'auteur doit les confirmer et signer. Les
contrôles restés `PENDING` n'ont pas été exercés ou sont bloqués par une donnée
absente.

| # | Contrôle | Attendu | Résultat | Commentaire / preuve |
|---:|---|---|---|---|
| 1 | Lancement local | l'interface s'ouvre sur `127.0.0.1:8501` | `OBSERVÉ` | Interface ouverte sur `127.0.0.1:8502` ; port 8501 non testé. La session s'est terminée par une erreur Python interne à la déconnexion WebSocket, sans exception applicative. |
| 2 | Navigation | les 6 onglets sont visibles et cliquables | `OBSERVÉ (partiel)` | Cinq onglets cliqués le 2026-11-20 ; l'onglet Démonstration ajouté le 2026-12-05 n'a pas été re-testé au navigateur (`PENDING`). |
| 3 | Filtre `video_id` | la liste des runs se restreint à la vidéo choisie | `PENDING` | Widget de barre latérale non exercé en navigateur ; couvert par `tests/test_dashboard.py`. |
| 4 | Filtre run | le run sélectionné est bien celui affiché | `OBSERVÉ` | `--run runs\20261120T082434Z_5f8da7` → en-tête `run : 20261120T082434Z_5f8da7`. |
| 5 | Filtre couche (Zones, Trajectoires, M3) | les tableaux et figures changent de couche | `PENDING` | Non exercé en navigateur ; couvert par tests automatisés. |
| 6 | Filtre catégorie | seules les zones de la catégorie choisie restent | `PENDING` | Non exercé en navigateur ; couvert par tests automatisés. |
| 7 | Filtre zone | seules les lignes de la zone choisie restent | `PENDING` | Non exercé en navigateur ; couvert par tests automatisés. |
| 8 | État vide | un run sans `zone_metrics.parquet` affiche un message, pas une erreur | `PENDING` | Aucun run disponible sans ce fichier ; couvert par tests automatisés. |
| 9 | Artefact absent | un run sans `heatmap.npz` affiche un message explicite | `OBSERVÉ` | Sur le run `20261105T090422Z_171ff1` : bandeau « Artefacts absents ou illisibles : flow_matrix, events, observations, visits. Aucun chiffre n'est fabriqué. » Aucun run sans `heatmap.npz`. |
| 10 | Heatmap | matrice brute + rendu PNG, aucune frame vidéo ni crop de personne | `OBSERVÉ` | 14 586 points de pied, résolution 634×360, pic 129,0 ; mention explicite « aucune image de personne, aucun crop ». |
| 11 | Trajectoires | coordonnées pixels, tracks limités, aucune image brute de personne | `OBSERVÉ` | Coordonnées pixels et nombre de tracks affiché ; mention « identités de suivi, pas des personnes identifiées ». |
| 12 | Preuves M3 | score, `Bel/Pl/U/K`, décision, accord et incertitude visibles | `OBSERVÉ` | Score pondéré vs croyance DST, `undecided`, accord, taux d'accord 74,3 %. |
| 13 | Repli M3 | sans `observations.parquet`, l'avertissement de repli s'affiche | `OBSERVÉ` | Run ancien : « observations.parquet absent : compteurs dérivés de engagement.parquet avec les mêmes fonctions que le pipeline ». |
| 14 | Avertissement sémantique | « engagement observé ≠ intention d'achat » visible | `OBSERVÉ` | Visible dans la vue Preuves M3 ; bandeau d'en-tête retiré par D-33, garde-fou conservé dans la documentation. |
| 15 | Portée d'évaluation | l'avertissement `same_clip` est visible | `OBSERVÉ` | Cellule `evaluation_scope = same_clip` dans le bloc « États d'évaluation ». |
| 16 | Absence de PII | aucun visage, nom, crop, biométrie ni identité nominale affichés | `OBSERVÉ (hors Démonstration)` | Aucun affiché dans les cinq vues analytiques ; la vue Démonstration affiche l'overlay source explicitement, sans crop ni biométrie, avec avertissement `same_clip`. Garde PII et tests automatisés. |
| 17 | Performance perçue | les 5 vues analytiques restent utilisables sans attente visible | `OBSERVÉ (partiel)` | Navigation : réponse 148 ms, DCL/load 1 591/1 594 ms, 135 ressources ; changement d'onglet mesuré à 218 ms ; 6 tâches longues (1 110 ms cumulés, max 742 ms). La vue Démonstration charge une vidéo locale et n'est pas incluse dans cette mesure. |
| 18 | Vidéo de 1 h réelle | artefacts d'une vraie vidéo de 1 h chargés en < 2 s à cache chaud | `PENDING` | Aucune vidéo de 1 h fournie ; non disponible à ce jour. |
| 19 | Rendu navigateur | temps de peinture mesuré dans le navigateur local | `PENDING (partiel)` | Latence mesurée en #17 ; peinture non instrumentée (Paint Timing vide, `requestAnimationFrame` bridé à 1 image), LCP/INP/CLS non calculés par l'outil de trace. |
| 20 | Vue Démonstration | overlay `overlay.mp4` du run affiché avec avertissement `same_clip` ; segments d'étagère publiables déclarés par le run tracés sur la vidéo ; absence gérée sans vidéo de remplacement | `OBSERVÉ (navigateur)` | Chromium local sur `20261205T135318Z_0eddb2` : overlay hérité converti en H.264 (5,43 s, cache 0,02 s), `videoWidth = 634`, `videoHeight = 360`, `readyState = 4`, aucune erreur, `currentTime` progresse de 0 à 2,51 s. `AppTest` : 0 exception, élément `video` présent. Run `20261206T121243Z_c262d4` (5 segments actifs, `status=MEASURED`) : 5 segments tracés, 100 % des points échantillonnés, boîtes de suivi conservées, aucune erreur console. Run `20261201T101244Z_becc10` : 6 segments historiques `Reyon_*` tracés dans la copie H.264. Depuis le 2026-12-07, la copie servie est un MP4 H.264 **faststart** (`moov` avant `mdat`) : `duration = 97,991 s` dès `loadedmetadata`, `readyState = 4`, aucune fenêtre de téléchargement ; le point media répond `206 Partial Content` (`Content-Type: video/mp4`, `Accept-Ranges: bytes`). |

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
