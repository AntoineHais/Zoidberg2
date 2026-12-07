# Zoidberg — Classification de radiographies pulmonaires

Projet académique de machine learning réalisé à Epitech par le groupe **LYO_5** :
Mélanie Duperret, Ryan Homawoo, Joris Noël et Antoine Hais.

L'objectif est de comparer plusieurs algorithmes pour classer des radiographies
thoraciques en **NORMAL** ou **PNEUMONIA**. Le projet couvre l'exploration des données,
le prétraitement, l'entraînement, l'évaluation, la recherche d'hyperparamètres et
la réduction de dimension par PCA. Il s'agit d'un prototype pédagogique, sans
validation clinique.

**Point d'entrée : [notebook final](notebooks/Zoidberg.ipynb).** Les sorties et
graphiques conservés sont des résultats historiques. La préparation de cette
publication n'a pas réexécuté l'intégralité des entraînements.

## Organisation

```text
Zoidberg2/
├── notebooks/
│   ├── Zoidberg.ipynb          # Notebook final intégré
│   ├── 01_exploration.ipynb   # Étape intermédiaire historique
│   └── 02_models.ipynb        # Étape intermédiaire historique
├── bootstrap/mnist/          # Exercices préparatoires, distincts du projet médical
├── requirements.txt          # Dépendances pour Python 3.11
└── README.md
```

Les dossiers `chest_xray/`, `data/`, `models/`, `exports/` et les environnements
virtuels restent locaux et sont ignorés par Git. Aucun dataset complet ni modèle
binaire n'est distribué. Les notebooks contiennent quelques figures enregistrées.

## Méthode

1. **Exploration** : distribution des classes, exemples et dimensions des images.
2. **Prétraitement** : niveaux de gris, redimensionnement à 64 × 64 pixels,
   aplatissement en 4 096 variables et normalisation dans `[0, 1]`.
3. **Modèles** : kNN, SVM à noyau RBF et Random Forest. SVM et Random Forest
   utilisent une pondération des classes.
4. **Évaluation** : jeu test fourni, validation croisée stratifiée en cinq
   partitions de train, et mesure séparée sur val puis test.
5. **Optimisation** : `GridSearchCV` sur train, avec la ROC-AUC comme critère.
6. **Analyse** : rapports de classification, matrices de confusion, courbes ROC
   et expériences PCA dans un `Pipeline` de validation croisée.
7. **Sauvegarde locale** : tableaux NumPy et modèles Joblib.

La section Train/Validation/Test mesure les scores à paramètres fixes ; elle ne
choisit pas les hyperparamètres sur val. Le tuning est effectué par GridSearchCV.

## Résultats enregistrés

Ces valeurs proviennent des sorties du notebook final récupéré localement ;
elles ne représentent pas une nouvelle campagne de mesures.

| Modèle | ROC-AUC CV sur train | ROC-AUC test, base | ROC-AUC test, optimisé |
|---|---:|---:|---:|
| kNN | 0,9675 | 0,8267 | 0,8772 |
| SVM | 0,9943 | 0,9284 | 0,9150 |
| Random Forest | 0,9861 | 0,9266 | 0,9302 |

Le SVM de base présente aussi une accuracy test d'environ **80 %** et un rappel
PNEUMONIA d'environ **98 %**, selon le rapport arrondi enregistré.
**Une ROC-AUC de 0,9943 ne signifie pas 99,43 % de prédictions correctes.**
La CV et le test fourni portent sur des partitions distinctes ; leurs scores
ne sont pas interchangeables. L'optimisation améliore ici kNN et Random Forest
sur test, mais dégrade le SVM.

## Installation et exécution

Prévoir Python **3.11**, Git, de l'espace disque pour les images et les fichiers
générés, ainsi que du temps pour les entraînements et la recherche par grille.
Les dépendances sont figées sur les versions présentes lors des contrôles de
publication, sans garantie de reproduire exactement les scores historiques.

Depuis un terminal PowerShell :

```powershell
git clone https://github.com/AntoineHais/Zoidberg2.git
cd Zoidberg2
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name zoidberg --display-name "Python (Zoidberg)"
```

### Données à fournir localement

Récupérer le dataset de radiographies utilisé pour le projet auprès de sa source
d'origine et respecter ses conditions d'utilisation. L'URL et la version exactes
ne sont pas consignées dans les sources locales : elles restent à documenter.
Les effectifs seuls ne suffisent pas à identifier une version du dataset.

Décompresser les données pour obtenir exactement cette structure, sans niveau
`chest_xray/chest_xray/` supplémentaire :

```text
chest_xray/
├── train/
│   ├── NORMAL/       # 1 341 images dans l'exécution historique
│   └── PNEUMONIA/    # 3 875 images
├── val/
│   ├── NORMAL/       # 8 images
│   └── PNEUMONIA/    # 8 images
└── test/
    ├── NORMAL/       # 234 images
    └── PNEUMONIA/    # 390 images
```

Le chargeur lit les fichiers dont le nom se termine par `.jpeg`. Les effectifs
historiques sont **5 216 / 16 / 624** pour train / val / test.

### Notebook final

Depuis la racine du dépôt, lancer Jupyter dans `notebooks/` : les chemins du
notebook sont relatifs à ce dossier.

```powershell
cd notebooks
..\.venv\Scripts\python.exe -m notebook Zoidberg.ipynb
```

Sélectionner le noyau **Python (Zoidberg)**, puis redémarrer le noyau et exécuter
les cellules dans l'ordre. Le notebook crée `../data/` pour sauvegarder et
recharger les tableaux, puis `../models/` pour les modèles. Les deux notebooks
intermédiaires ne sont pas des prérequis. Les cellules PCA et GridSearchCV peuvent
être coûteuses ; `n_jobs=-1` utilise les processeurs disponibles.

## Limites et suites possibles

- Les classes sont déséquilibrées et val ne contient que 16 images.
- La séparation par patient et les doublons entre partitions ne sont pas vérifiés.
- Le test est consulté dans plusieurs comparaisons ; il ne doit pas servir à
  régler les modèles puis être présenté comme une validation indépendante.
- Les hyperparamètres changent aussi dans les expériences PCA. La comparaison
  avec les modèles de base n'isole pas le seul effet de la PCA.
- Certains modèles stochastiques et la PCA n'ont pas de graine fixée. Les scores
  peuvent varier à la réexécution ; les versions historiques des bibliothèques
  n'ont pas été enregistrées.
- Il reste à réaliser des comparaisons contrôlées, une validation par patient et
  une évaluation externe. Une résolution supérieure ou un CNN sont des pistes à
  tester, sans amélioration garantie.

## Travaux préparatoires et consolidation

Les trois scripts de [bootstrap/mnist](bootstrap/mnist/) proviennent du dépôt
`AntoineHais/Zoidberg2.0`, commit `a0fd3bec560507eeeb7963fc9a1daed7f51b8e60`.
Le code est conservé pour retracer l'apprentissage de MNIST et KNN ; seuls les
espaces superflus en fin de ligne ont été retirés de `mnist.py`.
Ce code préparatoire ne participe pas au pipeline de radiographies.

**Zoidberg2 est le dépôt principal proposé.** La consolidation doit être validée
et la PR fusionnée avant d'envisager l'archivage de Zoidberg2.0. Le PDF local
non suivi `Zoidberg2.0_Guide.pdf` n'est pas publié ici et doit être conservé
séparément. Aucun dépôt n'a été supprimé ou archivé par cette préparation.
