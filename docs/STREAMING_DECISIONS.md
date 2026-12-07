# Registre des décisions — streaming V1 (gelées le 2026-11-20)

> Ce registre consigne les décisions de conception du mode streaming V1 de
> ShopSight AI, prises après l'audit technique complet et les missions A/A2.
> La conception détaillée est dans `docs/STREAMING_ARCHITECTURE.md`.
> Statut du produit inchangé : le pipeline batch reste le produit livré ;
> aucune ligne de code n'a été modifiée pour ces décisions.
> Chaque chiffre cité est une mesure existante du dépôt (audit ou runs).

| ID | Décision | Justification | Portée | Statut |
|---|---|---|---|---|
| DEC-01 | Architecture principale : streaming ; mode batch conservé comme référence expérimentale | exigence produit ; le batch reste le socle sémantique partagé et la référence de régression (376 tests) | globale | Gelée |
| DEC-02 | Sources V1 : replay des trois vidéos existantes (V01, V02, V03) ; RTSP hors périmètre fonctionnel V1, interface de source conçue pour une extension V2 | aucune source live disponible ni mesurée ; l'abstraction évite un développement prématuré | B1 | Gelée |
| DEC-03 | Détection : YOLO11 avec `best.pt` existant ; ByteTrack avec buffer normalisé au FPS effectif (correctif de l'incohérence 26 frames = 2,0 s à 13,09 fps mais 0,87 s à 30 fps) | réutilisation du socle ; correction d'un défaut d'audit (F-07) ; V02/V03 sont à 30 fps | B1 | Gelée |
| DEC-04 | Réconciliation d'identité : post-hoc à l'arrêt en V1 | coût du linkage incrémental non mesuré ; le post-hoc est déjà couvert par les tests existants | B1 | Gelée |
| DEC-05 | Dashboard : Streamlit dynamique (`st.fragment`, `run_every`) ; vidéo directe par MJPEG | couvre le besoin sans dépendance nouvelle ; WebRTC reporté | B4 | Gelée |
| DEC-06 | Classification du personnel : approche hybride — heuristique temporo-spatiale provisoire + correction manuelle UI. Les classifications non vérifiées restent identifiées comme `estimation` (statut distinct de `manually_corrected`). Aucune précision de classification revendiquée sans vérité terrain | la règle actuelle classe 61 % des pistes comme employés sur V01 (une observation en caisse suffit) ; correction humaine nécessaire en attendant une vérité terrain | B2, B4 | Gelée |
| DEC-07 | FP16 : désactivé par défaut. Comparaison FP32/FP16 réalisée sur les mêmes vidéos et la même configuration ; le seuil τ sera proposé après analyse des résultats, puis gelé ici | ne pas fixer τ arbitrairement ; aucune précision FP16 mesurée à ce jour | B5 | Gelée (τ ouvert) |
| DEC-08 | Ligne de passage : géométrie définie manuellement à partir de la scène réelle, documentée et versionnée. Ancres produits facultatives en V1 ; sans géométrie produit, D est présenté comme proximité de zone (`d_semantics = zone_centroid`), libellé ainsi dans l'UI et le manifeste | la géométrie doit refléter la scène, pas être inventée ; D centroïde ≠ distance produit (audit F-09) | B2, B3 | Gelée |
| DEC-09 | Zones V03 : vérification manuelle des polygones et de leur correspondance avec la vidéo, préalable à tout run V03 ; configurations de zones versionnées | `zones_V02.json` couvre 640×360 mais la scène V03 n'est pas confirmée | B1 | Gelée |
| DEC-10 | Validation DST : pilote de 50 observations annotées évaluant faisabilité et reproductibilité de l'annotation. Le pilote n'est pas une validation scientifique définitive ; statut `PILOT` distinct de `PENDING` | un étiquetage complet n'est pas encore budgété ; le pilote mesure le coût avant engagement | B6 | Gelée |
| DEC-11 | Écart batch/streaming : comparaison sur GPU avec mêmes paramètres, modèle, séquence et stride ; distinction stricte entre replay sans perte et streaming avec pertes ; tolérances définies après une première mesure comparative documentée | l'égalité stricte n'est pas exigible sur GPU (non-déterminisme) ; les tolérances doivent découler d'une mesure, pas d'une hypothèse | B1, B5 | Gelée (tolérances ouvertes) |
| DEC-12 | Indicateur I (interaction) : `unavailable` explicite dans le manifeste et l'UI ; aucun modèle geste en V1 | « interaction non mesurée » doit rester visible, jamais simulée (règle : ne pas inventer de fonctionnalités) | B3 | Gelée |
| DEC-13 | Journal de traçabilité : SHA-256 de `best.pt` (absent aujourd'hui), bloc `engine`, `d_semantics`, `evidence_status`, `classification_status`, `live_status.jsonl` ; statuts `PENDING` existants conservés, `PILOT` ajouté | le manifeste actuel n'empreinte que tracker/zones/config ; la traçabilité streaming exige le modèle et l'état machine | B1, B4 | Gelée |

## Décisions restant ouvertes (à trancher sur mesure)

| ID | Sujet | Condition de clôture |
|---|---|---|
| DEC-O1 | Seuil τ du FP16 | après la comparaison FP32/FP16 publiée (B5) |
| DEC-O2 | Tolérances d'écart batch/streaming sur GPU | après la première mesure comparative documentée (B5) |
| DEC-O3 | Géométrie de la ligne de passage | après inspection de la scène réelle |
| DEC-O4 | Ancres produits (facultatives V1) | après fourniture de la géométrie produit |
| DEC-O5 | Validation des zones V03 | après vérification manuelle des polygones |
| DEC-O6 | Budget et outil d'annotation DST | après le pilote de 50 observations (B6) |
| DEC-O7 | Extension RTSP (V2) | après V1 stabilisée et mesurée |
| DEC-O8 | Règle employés définitive | après vérité terrain ; l'hybride DEC-06 est provisoire |

## Références de mesure (existantes, aucune valeur nouvelle)

- CPU batch, V01 : 4,911 fps ; 261,228 s pour 97,991 s de vidéo
  (`runs/20261120T082434Z_5f8da7/manifest.json`).
- Fragmentation mesurée : 97 tracklets → 82 visites, 15 liens (même run).
- `best.pt` sur le dataset existant (`runs/train_export_video_split_293/verdict.json`) :
  val — précision 0,9615, rappel 0,6298, mAP50 0,7309 ;
  test — précision 0,9461, rappel 0,8547, mAP50 0,9108 ; `adoption: false`.
- Incertitude structurelle DST : ≤ 0,103 à 2 sources (audit).
- Suite de tests : 376 tests verts — référence de régression intouchée.
