# Validations terrain restantes — segments de rayonnage

Date : 2026-11-30. Statut : **logiciel livré, résultat terrain non publiable**.

L'image jointe `C:\Users\win\Pictures\Trait_distance.jpg` (634×360) a été reçue et
rôle confirmé par l'auteur : « preuve visuelle à joindre ». Le modèle ne peut pas en
lire le contenu visuel ; **aucune coordonnée n'en a été déduite et aucune
confirmation visuelle réelle n'a été déclarée**. Le fichier n'a pas été copié dans
le dépôt : seul le mécanisme de référence de preuve est implémenté.

## 1. Étapes encore à réaliser sur le terrain

| # | Action | Responsable | Critère d'acceptation | Bloque la publication ? |
|---|---|---|---|---|
| 1 | Ouvrir l'annotateur sur une image ou une frame de la vidéo source à la résolution exacte (634×360 pour `config/zones.json`) et sélectionner la zone commerciale visée | Auteur / annotateur humain | La zone affichée correspond au polygone de `zones.json` (couche `commercial`) | oui |
| 2 | Dessiner chaque façade de rayonnage avec l'outil 2 : deux extrémités, identifiant unique | Auteur | Chaque segment visible touche réellement la façade ; extrémités distinctes ; coordonnées `0..1` générées par les clics | oui |
| 3 | Vérifier la validation géométrique automatique (A) | Outil | `geometry_valid=true`, coordonnées dans `[0,1]`, résolution cohérente, aucun segment dégénéré | oui |
| 4 | Fournir la preuve visuelle effective (`*_evidence.png`) et confirmer chaque segment avec **C** + note explicite de correspondance (B) | Auteur humain | `visual_confirmed=true`, `visual_evidence_ref` pointe un fichier existant, `visual_confirmation_note` non vide | oui |
| 5 | Vérifier qu'aucune extrémité n'a été déplacée après confirmation | Auteur | Un déplacement remet automatiquement `visual_confirmed=false` ; le cas échéant, refaire l'étape 4 | oui |
| 6 | Fournir explicitement `d_ref` (`--shelf-d-ref`) si un score de proximité est souhaité | Auteur | Valeur positive et finie, justifiée par le protocole ; sans elle, `shelf_proximity_score` reste `null` | non (distance utilisable, score non) |
| 7 | Lancer le pipeline avec `--shelf-segments <JSON>` et contrôler le bloc manifeste | Auteur | `status=MEASURED`, `shelf_visual_confirmed=true`, `shelf_segments_count` = nombre de segments publiables, `distance_m=null` | oui |
| 8 | Comparer visuellement `shelf_nearest_id` sur quelques frames avec le rayonnage réellement le plus proche du pied de la boîte | Auteur | Accord sur un échantillon documenté ; tout désaccord relance les étapes 2–4 | oui |
| 9 | Décider séparément de la calibration mètres et d'une éventuelle injection du score dans la fusion DST/M3 | Auteur / scientifique | Décision arbitrée et tracée ; hors de cette mission | non (reporté) |

## 2. Ce qui reste interdit tant que les étapes 1–8 ne sont pas faites

- Publier un résultat terrain, un KPI ou une figure issue de `shelf_distance.parquet`.
- Présenter `shelf_distance_norm` comme une distance en mètres (`distance_m` reste `null`,
  `calibration_status="PENDING"`).
- Confondre proximité au rayonnage et intention d'achat : le score est une
  proximité géométrique, pas un engagement.
- Considérer un tracklet comme un client unique : les visites restent des chaînes
  de tracklets.
- Réutiliser l'exemple `config/shelf_segments_example.json` comme configuration
  réelle : ses coordonnées sont fictives et `visual_confirmed=false` (0 segment
  publiable, chargement vérifié).
- Modifier `zones.json`, les annotations historiques, `observations.parquet`, le
  `v_D` au centroïde, le dashboard lecture seule ou les fichiers streaming non suivis.

## 3. État des validations au 2026-11-30

| Validation | État |
|---|---|
| A — validation géométrique automatique | **Implémentée et testée** ; à appliquer aux coordonnées réelles (étapes 1–3) |
| B — confirmation visuelle humaine | **Mécanisme implémenté** (note + preuve + révocation sur déplacement) ; **pas encore effectuée par un humain** sur la vidéo source |
| `d_ref` explicite | Mécanisme prêt, aucune valeur numérique par défaut ; valeur terrain à fournir si le score est souhaité |
| Calibration mètres | **Reportée** (`distance_m=null`) |
| Injection du score dans DST/M3 | **Reportée** ; `v_D` historique inchangé |
| Publication terrain | **Bloquée** tant que A et B ne sont pas réunis |

## 4. Commandes de mise en œuvre

### 4.1 Annotation des façades (étapes 1–5)

Extraire d'abord une frame à la **résolution exacte** de la vidéo source
(634×360 pour `config/zones.json`), puis ouvrir l'annotateur standalone :

```bash
python legacy/cctv_heatmap/core/zone_manager.py \
  --image <frame_source_634x360.png> \
  --preload-zones config/zones.json \
  --shelf-segments <configuration_annotee.json>
```

`--preload-zones` affiche les polygones existants **dans l'écran d'annotation**
et ne réécrit pas `config/zones.json`. `--load` ne donne qu'un aperçu et ferme
l'écran : il ne doit pas être utilisé pour dessiner les façades.

Dans la fenêtre : outil `3` pour sélectionner la zone commerciale, outil `2`
puis deux clics par façade, `N` pour ajouter avec un identifiant unique, puis
outil `3` + `C` pour confirmer chaque segment avec une note explicite.

Si le clavier n'est pas pris en compte (fenêtre OpenCV sans focus), utilise
**uniquement la souris** : les boutons `1 POLY`, `2 SEG`, `3 SEL`, `N ADD`,
`C OK`, `DEL`, `H AIDE` et `Q FIN` du haut de la fenêtre exécutent exactement les
mêmes actions et ne dessinent rien dans l'image. Le bouton `H AIDE` masque
la barre ; un petit `?` en haut à droite permet de la réafficher. Le fichier
`<configuration_annotee>_evidence.png` est écrit à côté du JSON : l'ouvrir pour
le contrôle visuel. `Q` termine sans toucher aux zones préchargées.

### 4.2 Calcul (une fois les étapes 1–8 réalisées)

```bash
python -m shopsight.cli run \
  --video <video_source.mp4> \
  --zones config/zones.json \
  --shelf-segments <configuration_annotee.json> \
  --shelf-d-ref <valeur_explicite_justifiee>
```

Sans `--shelf-d-ref`, la distance est calculée mais `shelf_proximity_score` reste
`null`. Sans segments confirmés visuellement, le bloc `shelf_line_distance` reste
`PENDING` et aucun `shelf_distance.parquet` n'est écrit.
