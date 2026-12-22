# Une ville peut-elle survivre à la fermeture de ses stations ?

## Question étudiée

On modélise un réseau de transport comme un graphe pondéré : les stations sont les sommets,
les liaisons sont les arêtes, et leur poids représente un temps de trajet simplifié.
Le projet cherche à identifier les stations dont la fermeture dégrade le plus le réseau.

Le réseau est volontairement synthétique (trois lignes et des correspondances). Cela permet
de contrôler sa structure et de reproduire exactement les expériences, sans dépendre d'une
API ou d'un fichier externe. Il ne représente pas une ville réelle.

## Notions du module mobilisées

- **Matrices de transition et marches aléatoires** : déplacement d'un voyageur sur le réseau.
- **PageRank** : importance d'une station dans le réseau de déplacements, avec téléportation.
- **Méthodes itératives** : calcul du vecteur stationnaire par itération de puissance.
- **SVD et rang faible** : compression d'une matrice synthétique de demande origine-destination.
- **Entropie** : mesure de la dispersion des destinations accessibles.
- **Conditionnement** : influence du paramètre d'amortissement sur la stabilité du calcul.

## Installation et lancement

Python 3.10 ou plus récent recommandé.

```bash
python -m pip install -r requirements.txt
python tests.py
python experiences.py
```

Les figures sont enregistrées dans `figures/`.

## Organisation

- `reseau.py` : construction du réseau et matrice origine-destination.
- `algorithmes.py` : PageRank, marche aléatoire, entropie et SVD.
- `experiences.py` : expériences, mesures et figures.
- `tests.py` : tests sur de petits graphes.
- `figures/` : graphiques produits par le programme.

## Expériences et résultats à observer

Le programme réalise quatre expériences :

1. **Importance des stations** : compare PageRank, degré pondéré et nombre de correspondances.
   Les classements ne mesurent pas la même chose.
2. **Fermeture d'une station** : retire successivement chaque station et mesure la perte
   d'accessibilité ainsi que l'augmentation des distances moyennes.
3. **Marche aléatoire** : compare le vecteur stationnaire théorique à une estimation Monte-Carlo.
   L'erreur doit diminuer quand le nombre de pas augmente, sans nécessairement décroître
   de façon monotone pour chaque graine.
4. **Compression des flux** : applique la SVD à la matrice origine-destination et mesure
   l'énergie conservée selon le rang retenu.

Le programme affiche aussi l'effet du paramètre d'amortissement `alpha` sur le nombre
d'itérations et le conditionnement de la matrice `I - alpha P.T`.

## Interprétation et limites

Une station très bien classée par PageRank n'est pas nécessairement celle dont la fermeture
est la plus grave. PageRank mesure une importance structurelle dans une marche aléatoire ;
la simulation de fermeture mesure une conséquence sur les trajets. Cette différence est
précisément l'un des résultats à discuter.

Le réseau est petit et artificiel. Les temps de trajet sont simplifiés, les fréquences,
capacités, horaires, correspondances réelles et solutions de remplacement ne sont pas pris
en compte. Une extension naturelle serait de remplacer le réseau synthétique par un réseau
GTFS ouvert, puis de refaire les expériences sur des données réelles.

## Usage de l'intelligence artificielle

Utilisation de CLaude pour rédaction de codes et de chatGPT pour retravailler la rédaction du README et du notebook.
