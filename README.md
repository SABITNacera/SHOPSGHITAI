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
  **fonctionnelle** (entree, centre, caisse) et une couche **commerciale**
  (sas d'entree, zone produits, point de vente) ;
- mesure, pour chaque visite de zone, le temps de sejour, la proximite du centre
  de zone et les revisites ;
- fusionne ces observations pour decider si la visite est **engagee**, **non
  engagee** ou **indecise**, sans masquer l'incertitude ;
- produit un dashboard qui presente la synthese du run, une demonstration video
  annotee, les indicateurs par zone, la heatmap des centres de piste, les
  trajectoires et les preuves de decision.

Le dashboard ne recalcule rien : il lit les artefacts du run et signale tout
fichier absent ou illisible plutot que d'afficher un chiffre invente.

## Comment il fonctionne

1. **Perception.** Un detecteur YOLO11 localise les personnes frame par frame ;
   ByteTrack leur attribue un identifiant de suivi stable. Chaque piste fournit
   une boite, un centre de piste et une trajectoire.
2. **Analyse spatiale.** Les zones sont resolues separement sur chaque couche,
   avec une hysteresis geometrique et temporelle pour eviter le clignotement aux
   frontieres. Le systeme en deduit des segments de visite, des durees de
   sejour, des revisites, des flux entre zones et des evenements d'entree et de
   sortie.
3. **Fusion M3.** Trois evidences seulement sont utilisees, car ce sont les
   seules observables sans annotation d'interaction produit : la saturation du
   temps de sejour, la proximite du centre de zone et l'effet des revisites.
   Elles sont lues de deux facons : un score pondere et une fusion
   Dempster-Shafer qui expose croyance, plausibilite et conflit. La decision est
   tri-etat : une visite n'est declaree engagee que si la croyance depasse un
   seuil et se detache nettement de la croyance contraire ; sinon elle reste
   indecise.
4. **Restitution.** Chaque execution ecrit un dossier de run contenant un
   manifeste (source de verite), les tables de pistes, de visites, d'indicateurs
   par zone, les preuves M3, la heatmap et un overlay video annote. Le dashboard
   Streamlit expose six vues : Synthese, Demonstration, Zones, Heatmap,
   Trajectoires et Preuves M3, avec l'engagement par identifiant de suivi.

## Architecture

![Architecture generale de ShopSight AI](docs/figures/architecture.png)

Le detail des composants, de leurs roles et de leurs interactions est dans
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). La figure est generee par
`scripts/make_architecture_figure.py` (PNG pour le README, SVG dans
`docs/figures/architecture.svg` pour une retouche vectorielle).

## Portee et limites

- **Pas de Re-ID** : un identifiant de suivi n'est pas une personne identifiee ;
  le nombre de pistes n'est donc pas un nombre de visiteurs uniques.
- **Une seule video source** : le pipeline est evalue sur le meme clip que celui
  utilise pour l'entrainement (`same_clip`) ; aucune generalisation a un autre
  magasin n'est revendiquee.
- **Aucune donnee biometrique** : pas de reconnaissance faciale, pas d'analyse
  demographique, pas de classification ni d'identification de personne. Toutes
  les pistes sont comptees, y compris celles observees en caisse.
- **Distances metriques optionnelles** : sans calibration pixel/metre, seules
  les distances en pixels sont produites.
- **Pas de temps reel** : le produit traite un fichier enregistre, pas un flux
  de camera.

## Execution

Prerequis : Python 3.13 et les dependances applicatives installees dans
l'environnement du projet.

Lancer un run complet sur une video et un plan de zones :

```powershell
& '.\.venv\python.exe' -m shopsight run --video <video.mp4> --zones config\zones.json --out runs
```

Ouvrir le dashboard sur le run le plus recent :

```powershell
& '.\.venv\Scripts\streamlit.exe' run src\shopsight\dashboard\app.py
```

Pour imposer un run precis, ajouter `-- --run runs\<run_id>` a la commande du
dashboard.

Chaque run produit un dossier autonome dans `runs/<run_id>/` : manifeste,
pistes, visites, indicateurs par zone, preuves M3, heatmap, overlay annote et
journal d'execution. Les zones et leurs deux couches sont definies dans
`config/zones.json`.
