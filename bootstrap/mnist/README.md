# Bootstrap MNIST / KNN

Reprise des trois scripts suivis dans `AntoineHais/Zoidberg2.0` au commit
`a0fd3bec560507eeeb7963fc9a1daed7f51b8e60` :

- `mnist.py` : chargement OpenML de MNIST, visualisation et statistiques.
- `knn.py` : entraînement et évaluation d'un KNN à trois voisins.
- `visualizations.py` : matrice de confusion et taux d'erreur par chiffre.

Ces exercices préparatoires sont indépendants du notebook médical final.
Seuls les espaces superflus en fin de ligne de `mnist.py` ont été retirés.
Le comportement est conservé, y compris les démonstrations exécutées lors de
l'import de `mnist.py` et le chargement supplémentaire dans les scripts clients.

Après l'installation des dépendances du README principal, depuis la racine :

```powershell
.\.venv\Scripts\python.exe bootstrap/mnist/mnist.py
.\.venv\Scripts\python.exe bootstrap/mnist/knn.py
.\.venv\Scripts\python.exe bootstrap/mnist/visualizations.py
```

Une connexion à OpenML est nécessaire au premier chargement. Les scripts
utilisent 60 000 images d'entraînement et 10 000 images de test, peuvent prendre
du temps et ouvrent des fenêtres Matplotlib.

Les trois scripts ont été exécutés intégralement lors de la validation de
publication, avec un backend graphique non interactif. Le KNN à trois voisins
obtient **97,05 % d'accuracy** sur les 10 000 images de test. Le cache OpenML
`mnist_784`, version 1 (ID 554), a été contrôlé par son empreinte MD5 avant
exécution ; aucun nouveau téléchargement du dataset n'a été nécessaire.
Voir le [rapport d'exécution](../../reports/bootstrap-validation.json).
