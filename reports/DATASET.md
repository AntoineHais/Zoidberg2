# Dataset et contrôles de provenance

Contrôles effectués le 7 décembre 2026 sur les fichiers locaux, sans modifier
les radiographies ni les anciens tableaux ou modèles.

## Source identifiée et niveau de preuve

La référence est **Chest X-Ray Images (Pneumonia)**, publiée par Paul Mooney sur
[Kaggle, version 2](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia),
datée du 24 mars 2018. La description renvoie à la source primaire de Kermany,
Zhang et Goldbaum, [Mendeley Data, version 2, DOI 10.17632/rscbjbr9sj.2](https://data.mendeley.com/datasets/rscbjbr9sj/2).
La licence indiquée dans la description Kaggle et sur Mendeley est **CC BY 4.0**.
Le champ générique de licence de l'API Kaggle indique « Other (specified in description) ».

L'inventaire public Kaggle a été parcouru entièrement, en ignorant les fichiers
de métadonnées macOS et en ramenant les chemins des copies imbriquées à une
arborescence unique. Les **5 856 chemins et tailles des JPEG locaux correspondent
exactement** à cet inventaire, pour **1 236 482 806 octets**. Aucun JPEG attendu
ne manque et aucun JPEG supplémentaire n'est présent.

Cette correspondance établit une forte concordance avec la diffusion Kaggle v2.
Le lien de téléchargement utilisé à l'époque n'a pas été conservé. Aucune nouvelle
archive complète n'a été téléchargée pour comparer ses empreintes : l'identité
binaire avec l'archive distante n'est donc pas certifiée. Les empreintes SHA-256
locales ont été calculées et le condensat du manifeste est consigné dans
[dataset-audit.json](dataset-audit.json).

La source décrit une cohorte pédiatrique, âgée de un à cinq ans, provenant du
Guangzhou Women and Children's Medical Center. Les résultats ne doivent pas être
extrapolés à une population adulte ou à d'autres établissements.

## Intégrité et effectifs

| Partition | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| train | 1 341 | 3 875 | 5 216 |
| val | 8 | 8 | 16 |
| test | 234 | 390 | 624 |
| Total | 1 583 | 4 273 | 5 856 |

- Les 5 856 JPEG sont lisibles ; aucune image corrompue détectée.
- 5 573 images sont en mode niveaux de gris et 283 en RGB ; le chargeur les
  convertit toutes en niveaux de gris.
- Quatre fichiers `.DS_Store` locaux sont ignorés.
- Les tableaux locaux historiques ont les dimensions attendues, des valeurs
  finies dans `[0, 1]` et les bonnes classes. Chaque couple image/étiquette
  correspond exactement au prétraitement des JPEG, indépendamment de l'ordre.

## Doublons et séparation

Le contrôle compare les octets JPEG, les pixels décodés en niveaux de gris et
les vecteurs 64 × 64 utilisés par les modèles. Les trois contrôles trouvent
les mêmes **30 groupes de doublons**, soit **32 copies surnuméraires** :
26 dans train et 6 dans test. Aucun doublon exact ne traverse train, val et test.

Les partitions fournies sont conservées pour comparer les résultats au travail
historique. Les doublons ne sont pas supprimés silencieusement : ils peuvent
surpondérer certains exemples et doivent être pris en compte dans l'interprétation.
Les ressemblances perceptuelles et les réencodages non identiques ne sont pas
exclus par un contrôle d'identité exacte.

Un filtrage complémentaire des frontières train/val/test par deux empreintes
visuelles (dHash et pHash, distance au plus 4 bits pour chacune) signale
**cinq paires candidates entre train et test**. Les images ont été examinées
côte à côte : ce ne sont pas des copies identiques, et leurs cadrages et détails
diffèrent. Cette inspection ne permet pas de déduire l'identité des patients.
Les candidats restent documentés dans [near-duplicate-screen.json](near-duplicate-screen.json) ;
aucune image n'a été écartée sur ce seul critère de ressemblance.

Les noms permettent de construire des **groupes provisoires**, sans fournir
une table de correspondance avec de véritables patients. En distinguant les
numéros `personN` par type bactérien/viral, aucun groupe ne traverse les partitions.
En ignorant ce type, **170 numéros** apparaissent dans plusieurs partitions.
Cela peut refléter une réutilisation des numéros ; les fichiers seuls ne permettent
pas de conclure à l'identité ou à la différence des patients.

La CV supplémentaire regroupe de manière conservatrice les mêmes numéros
`personN`, les préfixes des images NORMAL et les vecteurs identiques. Les liens
sont fusionnés transitivement avant de créer cinq partitions stratifiées groupées.
Aucun groupe ni vecteur identique ne traverse ces cinq frontières. Ces groupes
servent aussi au réglage des hyperparamètres et aux expériences PCA contrôlées.
La CV par image reste visible comme référence historique potentiellement optimiste.

Le [contrôle des frontières de CV](fold-integrity.json) confirme 7 à 9 empreintes
de vecteurs identiques présentes des deux côtés de chaque partition de la CV
par image. Le contrôle groupé donne zéro chevauchement pour les cinq partitions.

**L'indépendance réelle des patients entre train et test demeure non vérifiable
sans métadonnées supplémentaires.** Le contrôle technique du dépôt n'est pas
une validation clinique ni une certification de généralisation à de nouveaux patients.

## Refaire les contrôles

Depuis la racine du dépôt, après installation des dépendances :

```powershell
.\.venv\Scripts\python.exe scripts/audit_dataset.py .\chest_xray --output .\data\audit
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/run_notebook.py --dataset .\chest_xray --jobs 1 --threads 2
```

Le contrôle d'audit écrit un manifeste détaillé et un rapport local. L'option
`--cached-data .\data` compare aussi des tableaux préexistants. Le notebook
repart des JPEG et régénère ses propres tableaux et modèles ; son exécution
écrit les résultats numériques dans `reports/training-results.json`.
Les données, modèles et fichiers de fonctionnement Jupyter restent ignorés par Git.

Référence bibliographique indiquée par Kaggle : Kermany et al.,
[Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010), Cell, 2018.
