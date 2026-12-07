# Validation technique de la publication

Le notebook final a été exécuté intégralement sur les **5 856 radiographies
locales**, avec un noyau Python 3.11 neuf, sans réutiliser les anciens modèles.
Les 26 cellules de code ont terminé sans erreur. Durée de cette exécution :
**25.2 minutes**, avec 2 travaux de CV/recherche en parallèle
et deux threads numériques. Le parallélisme interne des estimateurs reste à un.
Les graines sont fixées à 42 et les chemins d'images sont triés.

Les cellules d'affichage 7, 49 et 47 ont ensuite été réexécutées pour corriger
la position des étiquettes, les axes de la courbe PCA et le libellé de la synthèse.
Les seuils de variance PCA ont été vérifiés identiques ; aucun modèle n'a changé.

## Résultats mesurés

| Modèle | ROC-AUC CV par image | ROC-AUC CV regroupée | ROC-AUC test, base | ROC-AUC test, optimisé |
|---|---:|---:|---:|---:|
| kNN | 0.9675 | 0.9668 | 0.8267 | 0.8772 |
| SVM | 0.9943 | 0.9946 | 0.9284 | 0.9150 |
| Random Forest | 0.9866 | 0.9855 | 0.9366 | 0.9379 |


Le SVM utilise son score de décision pendant la CV et les recherches ; la
calibration des probabilités est réservée aux modèles finaux. Le test automatisé
vérifie l'équivalence des scores de décision avec et sans cette calibration.
La CV complète reproduit aussi tous les scores affichés de la première
exécution avec calibration, à leur précision enregistrée de quatre décimales.
Le tuning utilise uniquement les cinq partitions groupées de train. La CV
par image est conservée à titre de comparaison ; des doublons exacts y
traversent les frontières. Les scores du test restent descriptifs, car ce
benchmark est consulté pour plusieurs modèles et n'est pas une validation externe.
Le classement sur test ne sert pas à sélectionner de nouveaux paramètres.

Les expériences PCA testent 50, 100 et 150 composantes avec les mêmes
hyperparamètres et partitions que leur référence sans PCA. La PCA complète
nécessite **238 composantes pour 95 %** de variance
et **843 pour 99 %**.

Les six modèles Joblib générés ont été rechargés et leurs ROC-AUC sur les
624 images de test correspondent aux valeurs du notebook à une tolérance de
10⁻¹². Une mesure complémentaire sur les **618 vecteurs de test uniques**
est conservée dans [model-reload-verification.json](model-reload-verification.json).

## Données, tests et installation

- 5 856 JPEG lisibles, sans image corrompue ; noms et tailles entièrement
  concordants avec l'inventaire Kaggle v2. Les anciens tableaux NumPy ont
  également été comparés au prétraitement des JPEG, avec correspondance complète.
- 32 copies surnuméraires, toutes à l'intérieur des partitions fournies ;
  aucun doublon exact entre train, val et test. Les cinq partitions de CV
  regroupée ne partagent aucun groupe conservateur ni vecteur identique.
- Cinq tests automatisés passent : variantes de noms, détection des
  chevauchements, fusion transitive des groupes, et sauvegarde/rechargement
  depuis une arborescence vide avec contrôle des formes, classes et valeurs,
  et équivalence du score ROC-AUC SVM avec et sans calibration.
- Les trois notebooks sont validés au format Jupyter et leurs cellules de code
  compilent. Les sources Python du projet sont vérifiées syntaxiquement.
- Les dépendances directes existent sur PyPI et leur résolution conjointe
  pour Python 3.11 sous Windows passe. Aucune installation dans un nouvel
  environnement n'a été effectuée pendant ce contrôle.
- Les trois scripts préparatoires MNIST ont terminé sur les 60 000 images
  d'entraînement et 10 000 de test. L'accuracy du KNN à trois voisins est
  **97.05 %**. Le cache OpenML `mnist_784`, version 1 (ID 554),
  a été vérifié avec l'empreinte MD5 publiée dans ses métadonnées locales.
  Les figures ont été calculées avec un backend non interactif.

## Limites conservées explicitement

Les groupes déduits des noms ne sont pas des identifiants patients certifiés.
170 numéros `personN` sont réutilisés entre partitions lorsqu'on ignore le type
bactérien/viral ; les fichiers seuls ne permettent pas de trancher leur identité.
L'indépendance réelle des patients entre train et test demeure non vérifiable.
Le filtrage visuel complémentaire signale cinq paires ressemblantes ; il ne
prouve ni n'exclut un chevauchement de patients.

Le téléchargement historique n'a pas été retracé et aucune nouvelle archive
complète distante n'a été comparée bit à bit. Les preuves de correspondance
portent sur l'inventaire, les tailles et les empreintes locales. La cohorte
est pédiatrique, la validation fournie comporte seulement 16 images et les
classes sont déséquilibrées. **La validation technique ne constitue pas une
validation clinique.**

## Fichiers de preuve

- [Dataset et sources](DATASET.md)
- [Audit local](dataset-audit.json) et [correspondance Kaggle](source-verification.json)
- [Frontières des partitions de CV](fold-integrity.json)
- [Recherche de ressemblances](near-duplicate-screen.json)
- [Journal d'exécution](execution.json) et [résultats numériques](training-results.json)
- [Rechargement des modèles](model-reload-verification.json)
- [Validation MNIST](bootstrap-validation.json)
- [Dépendances](dependency-validation.json)
- [Équivalence de la calibration en CV](calibration-equivalence.json)
- [Contrôles de publication](release-checks.json)

Les datasets, tableaux NumPy, modèles binaires et environnements restent locaux
et ignorés par Git. Les deux dossiers de travail d'origine sont préservés.
Cette publication n'archive et ne supprime aucun dépôt.
