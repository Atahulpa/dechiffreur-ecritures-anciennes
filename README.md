# Déchiffreur d'écritures anciennes

![tests](https://github.com/Atahulpa/dechiffreur-ecritures-anciennes/actions/workflows/tests.yml/badge.svg)

Une image ou du texte en écriture ancienne → les signes → leur lecture → un sens.
Hiéroglyphes, akkadien (cunéiforme), ougaritique, vieux-perse, linéaire B, phénicien.
Tout tourne en local, avec PyTorch, sur un ordinateur portable.

![L'interface](docs/interface.jpg)

C'est un **prototype de recherche** : il aide à lire, il ne remplace pas un spécialiste.

## Démarrer

Python 3.10 ou plus récent.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python serveur.py
```

Puis ouvrir <http://localhost:8765>. Sous Windows, remplacer `.venv/bin/` par `.venv\Scripts\`.

Les modèles fournis suffisent pour les textes et les images nettes. Pour les **photos**
(reliefs égyptiens, tablettes), il faut télécharger des données tierces et entraîner une
fois, environ 45 minutes sur un Mac M4 et 600 Mo de disque :

```bash
.venv/bin/python preparer.py
```

En ligne de commande, pour les hiéroglyphes :

```bash
.venv/bin/python dechiffrer.py exemples/toutankhamon.png --annoter sortie.png
.venv/bin/python dechiffrer.py --mdc "V30-X1:O1"
```

## Résultats sur des données jamais vues à l'entraînement

| Mesure | Résultat |
|---|---|
| Hiéroglyphes sur images générées | environ 98 % des signes |
| Hiéroglyphes : relief d'Ounas jamais vu, signes découpés (photo) | 92 % |
| Hiéroglyphes : une photo d'Abydos, signes encadrés (photo) | 8 sur 17, 15 sur 17 dans les 5 premiers |
| Cunéiforme : signes bien lus, cadres donnés (photo) | 71 % |
| Cunéiforme : signes trouvés et bien lus (photo) | 49 % |
| Akkadien : signes vers translittération | 93 % |
| Akkadien : traduction anglaise | BLEU 23 |

Les lignes « photo » demandent `preparer.py`.

## Comment ça marche

**Hiéroglyphes.** Aucune base d'images n'est nécessaire au départ : les signes sont dessinés
depuis une police puis dégradés (usure, grain, ombres). Un petit ResNet note chaque découpage
possible de l'image, une classe « rejet » lui permettant de dire « ceci n'est pas un signe »,
et un décodage de Viterbi avec lexique choisit la lecture. L'affinage sur de vrais reliefs a
fait passer la reconnaissance de 37 % à 92 %.

**Cunéiforme.** Un détecteur de type CenterNet trouve les signes, un ResNet les nomme. Il n'y
avait que 3 300 signes annotés à la main : `aligner_tablettes.py` en tire **24 500 de plus** en
alignant des transcriptions publiées (qui disent *quels* signes se suivent) avec les détections
(qui disent *où*), par programmation dynamique.

**Akkadien.** Un modèle de Markov semi-caché découpe les signes en lectures, un petit
Transformer traduit en anglais, et l'interface montre le passage d'archive le plus proche,
traduit par des spécialistes, pour contrôler la machine.

| Fichier | Rôle |
|---|---|
| `signes.py`, `lexique.py`, `rendu.py` | signes Gardiner, lexique, dessin d'inscriptions |
| `entrainer.py`, `affiner_reel.py`, `dechiffrer.py`, `evaluer.py` | hiéroglyphes |
| `cuneiforme.py`, `entrainer_cuneiforme.py`, `aligner_tablettes.py` | photos de tablettes |
| `akkadien.py`, `entrainer_akkadien.py`, `evaluer_akkadien.py` | translittération et traduction |
| `ecritures.py` | les quatre autres écritures |
| `serveur.py`, `web/index.html` | interface |
| `preparer.py`, `tests/` | données et vérifications |

## Limites

- Hiéroglyphes sur photo : il faut souvent encadrer les signes à la main.
- Avec le modèle fourni, des signes empilés sont parfois lus dans le mauvais ordre.
- Tablettes : époque néo-assyrienne seulement, et beaucoup de signes restent mal lus.
- La traduction akkadienne est en anglais et **peut inventer**, surtout sur les lettres.
- Hiéroglyphes traduits mot à mot, sans grammaire. Le lexique français a été écrit sans
  relecture d'égyptologue.
- Ougaritique, vieux-perse, linéaire B, phénicien : testés sur des images générées seulement.

## Données et crédits

| Source | Usage | Licence | Dans ce dépôt |
|---|---|---|---|
| [Polices Noto](https://github.com/notofonts) | dessin des signes | SIL OFL 1.1 (`polices/OFL.txt`) | oui |
| [Akkademia](https://github.com/gaigutherz/Akkademia), d'après [ORACC](http://oracc.org) | translittération, traduction | MIT (code) ; textes ORACC CC BY-SA 3.0 | les modèles seulement |
| [Egyptian_hieroglyphs](https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs) | reliefs d'Ounas, lexique OpenGlyph | non indiquée | non |
| [cuneiform-sign-detection-dataset](https://github.com/CompVis/cuneiform-sign-detection-dataset) | annotations, transcriptions | non indiquée | non |
| [CDLI](https://cdli.earth) | photos de tablettes | conditions du CDLI | non |

Le code est sous licence MIT. Les modèles d'akkadien, entraînés sur des textes d'ORACC, sont
à réutiliser avec la même attribution (CC BY-SA 3.0).
