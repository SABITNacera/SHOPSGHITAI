# Site vitrine ShopSight AI

Site statique de présentation du projet, dans `web/`. Aucune dépendance,
aucun build, aucune connexion réseau : tout est local.

**Vitrine institutionnelle et commerciale** distincte du produit technique
évalué : elle présente le concept, les objectifs, les technologies et les
perspectives de ShopSight AI. Ce site n'est ni une interface fonctionnelle du
système d'analyse vidéo, ni une source de métriques nouvelles ; il ne modifie
pas le périmètre d'évaluation du prototype. Un lien est disponible dans la
barre latérale du dashboard Streamlit, sous « Site vitrine (hors produit) ».

## Ouvrir le site

- Double-cliquer sur `index.html`, ou
- servir le dossier localement :

```powershell
py -3 -m http.server 8765 --directory web
# puis http://127.0.0.1:8765/
```

## Contenu des fichiers

| Fichier | Rôle |
|---|---|
| `index.html` | Structure et textes (fr), dashboard d'aperçu interactif |
| `styles.css` | Thème sombre, mise en page responsive, animations |
| `script.js` | Révélation au scroll, compteurs, heatmap générée, onglets, navigation mobile |

## Sources des chiffres affichés

Tous les indicateurs proviennent du run de référence
`20261105T090422Z_171ff1` documenté dans le `README.md` racine et dans
`runs/<run_id>/` :

- 97 tracks, 14 586 observations, 254 segments par couche ;
- 220 visites classées : 68 engagées, 128 non engagées, 24 indécises ;
- taux d'engagement global 34,69 % ;
- engagement commercial : point de vente 42,6 %, zone produits 28,6 %,
  sas d'entrée 11,1 % ;
- cohérence E2 17/17, reproductibilité E3 9/9 ;
- ablation M3 : accord 0,891 (pondéré) et 0,918 (consensus/DST) ;
- détecteur seul, cross-video V03 (benchmark E6 historique, 144 images) : mAP50 0,915. Le registre des revendications retient mAP50 0,911 / mAP50-95 0,594 sur le split défendable de 139 images (D-18/D-19) : ne pas confondre les deux protocoles ;
- débit 280,15 s pour 98,0 s, soit 0,35× le temps réel.

Les zones fonctionnelles (`caisse`, `centre`, `entree`) sont affichées sans
taux d'engagement : la mesure porte sur la couche commerciale. La heatmap du
dashboard d'aperçu est un **rendu illustratif** (générée côté client, seed
fixe), pas un artefact du run.

## Modifier

- Couleurs, rayons, largeur : variables CSS en tête de `styles.css`.
- Textes : directement dans `index.html`.
- Le site est en français ; la structure est sémantique (`main`, `section`,
  titres hiérarchisés, onglets ARIA, lien d'évitement).
