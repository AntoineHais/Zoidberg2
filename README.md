# Zoidberg — Classification de radiographies pulmonaires

Projet académique de machine learning réalisé à Epitech par le groupe **LYO_5** :
Mélanie Duperret, Ryan Homawoo, Joris Noël et Antoine Hais.

L'objectif est de comparer plusieurs algorithmes pour classer des radiographies
thoraciques en **NORMAL** ou **PNEUMONIA**. Le projet couvre l'exploration des données,
le prétraitement, l'entraînement, l'évaluation, la recherche d'hyperparamètres et
la réduction de dimension par PCA. Il s'agit d'un prototype pédagogique, sans
validation clinique.

**Point d'entrée : [notebook final](notebooks/Zoidberg.ipynb).** Les contrôles du
dataset sont détaillés dans [le rapport de provenance](reports/DATASET.md).
Le protocole de validation distingue la reproduction des références historiques
de la nouvelle validation croisée regroupée.

## Organisation

```text
Zoidberg2/
├── notebooks/
│   ├── Zoidberg.ipynb          # Notebook final intégré
│   ├── 01_exploration.ipynb   # Étape intermédiaire historique
│   └── 02_models.ipynb        # Étape intermédiaire historique
├── bootstrap/mnist/          # Exercices préparatoires, distincts du projet médical
├── scripts/                  # Audit du dataset et exécution complète du notebook
├── tests/                    # Tests du regroupement et des contrôles de données
├── reports/                  # Provenance et résultats de validation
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
4. **Évaluation** : jeu test fourni, CV stratifiée par image comme référence,
   CV regroupée en cinq partitions de train et mesure séparée sur val puis test.
5. **Optimisation** : `GridSearchCV` sur les partitions groupées de train,
   avec la ROC-AUC comme critère.
6. **Analyse** : rapports de classification, matrices de confusion, courbes ROC
   et expériences PCA dans un `Pipeline`, avec les mêmes hyperparamètres et
   partitions groupées que la référence sans PCA.
7. **Sauvegarde locale** : tableaux NumPy et modèles Joblib.

La section Train/Validation/Test mesure les scores à paramètres fixes ; elle ne
choisit pas les hyperparamètres sur val. Le tuning est effectué par GridSearchCV.

## Validation et résultats réexécutés

Le notebook a été exécuté entièrement sur les données locales le 7 décembre 2026.
Les six modèles sauvegardés ont été rechargés et vérifiés. Les scripts MNIST
et les tests passent également. Voir le [rapport complet](reports/VALIDATION.md).

| Modèle | ROC-AUC CV par image | ROC-AUC CV regroupée | ROC-AUC test, base | ROC-AUC test, optimisé |
|---|---:|---:|---:|---:|
| kNN | 0.9675 | 0.9668 | 0.8267 | 0.8772 |
| SVM | 0.9943 | 0.9946 | 0.9284 | 0.9150 |
| Random Forest | 0.9866 | 0.9855 | 0.9366 | 0.9379 |


La CV regroupée limite les fuites observables à partir des noms et des doublons ;
elle ne certifie pas l'indépendance réelle des patients. Les hyperparamètres sont
choisis sur train uniquement. Les expériences PCA utilisent désormais les mêmes
modèles et partitions que leur référence sans PCA.

## Résultats historiques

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
Les dépendances sont figées sur l'environnement de validation. Les fichiers
sont lus dans un ordre trié et les graines des modèles sont fixées à 42.
Cela ne garantit pas de retrouver exactement les scores des anciennes exécutions
qui n'avaient pas toutes ces graines fixées.

Depuis un terminal PowerShell :

```powershell
git clone https://github.com/AntoineHais/Zoidberg2.git
cd Zoidberg2
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name zoidberg --display-name "Python (Zoidberg)"
```

### Données à fournir localement

Récupérer **Chest X-Ray Images (Pneumonia), version 2**, sur
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
La source primaire est [Kermany et al., Mendeley Data v2](https://data.mendeley.com/datasets/rscbjbr9sj/2),
sous licence CC BY 4.0. Les 5 856 noms et tailles locaux correspondent à
l'inventaire public Kaggle v2 ; l'identité binaire avec une nouvelle archive
distante n'a pas été vérifiée. Le [rapport dataset](reports/DATASET.md)
détaille cette preuve et les limites de provenance.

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
être coûteuses ; un seul travail est lancé à la fois par défaut pour limiter
la mémoire. Le chemin du dataset peut être configuré avec `ZOIDBERG_DATASET`.

L'exécution complète peut aussi être lancée depuis la racine :

```powershell
.\.venv\Scripts\python.exe scripts/run_notebook.py --dataset .\chest_xray --jobs 1 --threads 2
```

Le script utilise le même interpréteur Python pour le noyau Jupyter, sauvegarde
le notebook après chaque cellule et produit un journal d'exécution dans
`reports/execution.json`, ainsi que les mesures dans `reports/training-results.json`.
Il régénère les tableaux et modèles uniquement dans les dossiers locaux ignorés.

## Limites et suites possibles

- Les classes sont déséquilibrées et val ne contient que 16 images.
- L'audit détecte 32 copies surnuméraires, toutes à l'intérieur de train ou test,
  sans doublon exact entre partitions. Les groupes de la CV empêchent les noms
  apparentés et les vecteurs identiques de traverser ses partitions.
- Les noms de fichiers ne sont pas des identifiants patients certifiés. La
  séparation réelle des patients entre train et test demeure non vérifiable ;
  des doublons perceptuels peuvent aussi subsister.
- Le test est consulté dans plusieurs comparaisons ; il ne doit pas servir à
  régler les modèles puis être présenté comme une validation indépendante.
- La sélection de paramètres et les expériences PCA restent internes à train ;
  leurs meilleurs scores CV ne sont pas une estimation externe non biaisée.
- Les versions historiques des bibliothèques n'avaient pas été enregistrées.
- Il reste à étendre les comparaisons contrôlées, réaliser une validation par patient et
  une évaluation externe. Une résolution supérieure ou un CNN sont des pistes à
  tester, sans amélioration garantie.

## Travaux préparatoires et consolidation

Les trois scripts de [bootstrap/mnist](bootstrap/mnist/) proviennent du dépôt
`AntoineHais/Zoidberg2.0`, commit `a0fd3bec560507eeeb7963fc9a1daed7f51b8e60`.
Le code est conservé pour retracer l'apprentissage de MNIST et KNN ; seuls les
espaces superflus en fin de ligne ont été retirés de `mnist.py`.
Ce code préparatoire ne participe pas au pipeline de radiographies.

**Zoidberg2 rassemble le projet final et les travaux préparatoires.**
L'archivage de Zoidberg2.0 nécessite une validation et une autorisation distinctes. Le PDF local
non suivi `Zoidberg2.0_Guide.pdf` n'est pas publié ici et doit être conservé
séparément. Aucun dépôt n'a été supprimé ou archivé par cette préparation.
