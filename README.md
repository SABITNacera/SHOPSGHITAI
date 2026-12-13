# ShopSight AI

ShopSight AI analyse **hors ligne** une video CCTV de magasin et mesure
l'engagement client **par zone**. Le produit transforme un clip enregistre et un
plan de zones en indicateurs auditables, puis les restitue dans un dashboard de
lecture seule. Il ne s'agit pas d'un flux temps reel : le traitement est batch,
execute apres l'enregistrement.

## Ce que fait le projet

A partir d'une video et d'une configuration de zones, ShopSight AI :

- detecte les personnes et suit leurs deplacements dans l'image ;
- affecte chaque piste a deux lectures independantes de l'espace : une couche
  **fonctionnelle** (`caisse`, `centre`, `entree`) et une couche **commerciale**
  (`point_de_vente`, `zone_produits`, `sas_entree`) ;
- mesure, pour chaque visite de zone, le temps de sejour, la proximite du centre
  de zone et les revisites ;
- chaine les tracklets fragmentes par les occlusions (Re-ID d'apparence HSV,
  meme camera) pour reconstruire des visites ;
- fusionne ces observations pour decider si la visite est **engagee**, **non
  engagee** ou **indecise**, sans masquer l'incertitude ;
- produit un dashboard qui presente la synthese du run, une demonstration video
  annotee, les indicateurs par zone, la heatmap des points de pied, les
  trajectoires et les preuves de decision.

Le dashboard ne relance pas le pipeline : il lit les artefacts du run et signale
tout fichier absent ou illisible plutot que d'afficher un chiffre invente. Seul
repli : quand `observations.parquet` manque (anciens runs), les codes M3 sont
reconstruits depuis `engagement.parquet` avec les memes regles, et le repli est
affiche.

## Comment il fonctionne

1. **Perception.** Un detecteur YOLO11n (`models/best.pt`) localise les
   personnes frame par frame ; ByteTrack leur attribue un identifiant de suivi
   stable. Chaque piste fournit une boite, un point de pied
   (`x = (x1 + x2) / 2`, `y = y2`) et une trajectoire.
2. **Analyse spatiale.** Les zones sont resolues separement sur chaque couche,
   avec une hysteresis geometrique et temporelle pour eviter le clignotement aux
   frontieres. Le systeme en deduit des segments de visite, des durees de
   sejour, des revisites, des flux entre zones et des evenements d'entree et de
   sortie.
3. **Re-identification et chainage post-hoc.** Chaque tracklet recoit un
   descripteur HSV ; les tracklets compatibles (apparence, temps, position) sont
   fusionnes en visites. Ce mecanisme reste limite a la meme camera : il reduit
   la fragmentation, il ne prouve pas l'identite d'une personne.
4. **Fusion M3.** Trois evidences seulement sont utilisees, car ce sont les
   seules observables sans annotation d'interaction produit : la saturation du
   temps de sejour (`T`), la proximite du centre de zone (`D`) et l'effet des
   revisites (`V`). Elles sont lues de deux facons : un score pondere et une
   fusion Dempster-Shafer qui expose croyance, plausibilite et conflit. La
   decision est tri-etat : une visite n'est declaree engagee que si la croyance
   depasse un seuil et se detache nettement de la croyance contraire ; sinon
   elle reste indecise. La distance a l'etagere reste un diagnostic en pixels,
   non injecte dans M3.
5. **Restitution.** Chaque execution ecrit un dossier de run contenant un
   manifeste (source de verite, avec empreintes SHA-256), les tables de pistes,
   de re-identification, de visites, d'indicateurs par zone, les preuves M3, la
   heatmap et un overlay video annote. Le dashboard Streamlit expose six vues :
   Synthese, Demonstration, Zones, Heatmap, Trajectoires et Preuves M3, avec
   l'engagement par identifiant de suivi.

## Architecture

![Architecture generale de ShopSight AI](docs/figures/architecture.png)

Le detail des composants, de leurs roles et de leurs interactions est dans
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). La figure est generee par
`scripts/make_architecture_figure.py` (PNG pour le README, SVG dans
`docs/figures/architecture.svg` pour une retouche vectorielle).

## Portee et limites

- **Re-ID limite a la meme camera** : un identifiant de suivi n'est pas une
  personne identifiee, et le nombre de pistes ou de visites n'est pas un nombre
  de visiteurs uniques. Le chainage post-hoc (descripteur HSV) ne fait que
  re-associer des tracklets d'un meme clip ; le Re-ID inter-cameras reste hors
  perimetre (`PENDING`).
- **Un seul clip magasin de demonstration** : `legacy/cctv_heatmap/HD_CCTV.mp4`
  (634x360, 97,99 s, 13,09 fps). Le pipeline complet n'a ete execute que sur ce
  clip et toutes les metriques d'engagement sont en `same_clip` ; la detection
  dispose en plus d'un benchmark `cross_video` qui ne mesure que le detecteur.
  Aucune generalisation a un autre magasin n'est revendiquee.
- **Aucune verite terrain annotee** : ni identites MOT, ni paires Re-ID, ni
  labels d'engagement. Les metriques d'identite (IDF1, HOTA, CCE, IDS), l'AUC,
  le Brier et la calibration M3 restent `PENDING` ; aucun score n'est invente.
- **Aucune donnee biometrique** : pas de reconnaissance faciale, pas d'analyse
  demographique, pas de classification ni d'identification de personne. Toutes
  les pistes sont comptees, y compris celles observees en caisse.
- **Distances metriques optionnelles** : sans calibration pixel/metre
  (`--ppm`), seules les distances en pixels sont produites. La distance a
  l'etagere est un diagnostic geometrique, pas une mesure metrique.
- **Pas de temps reel** : le produit traite un fichier enregistre, pas un flux
  de camera.

## Execution

Prerequis : Python 3.13 et les dependances pinnees de `requirements.txt`, avec le
paquet installe en mode editable dans l'environnement du projet.

Lancer un run complet sur une video et un plan de zones :

```powershell
& '.\.venv\python.exe' -m shopsight run `
  --video legacy\cctv_heatmap\HD_CCTV.mp4 `
  --zones config\zones.json `
  --shelf-segments config\shelf_segments_reel.json `
  --out runs
```

`--shelf-segments` est optionnel : sans lui, la distance a l'etagere reste
`PENDING` et le reste du run est inchange. Pour une autre video, remplacer le
chemin par le fichier voulu ; le plan de zones doit correspondre a sa resolution.

Ouvrir le dashboard sur le run le plus recent :

```powershell
& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py
```

Pour imposer un run precis, ajouter `-- --run runs\<run_id>` a la commande du
dashboard.

Chaque run produit un dossier autonome dans `runs/<run_id>/` : manifeste,
pistes, tracklets et liens de re-identification, visites, indicateurs par zone,
preuves M3, heatmap, overlay annote et journal d'execution. Les zones et leurs
deux couches sont definies dans `config/zones.json`.

Selon le codec disponible, l'ecriture de `overlay.mp4` peut signaler un
avertissement OpenH264 ; le run n'est pas interrompu et l'overlay est ecrit si un
codec de repli est disponible, sinon il est simplement absent du manifeste.
