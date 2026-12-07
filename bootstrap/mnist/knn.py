import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from mnist import MNIST

# Charger les données
mnist = MNIST()

# Normaliser les données (diviser par 255 pour avoir des valeurs entre 0 et 1)
X_train = mnist.X_train_flat / 255.0
X_test  = mnist.X_test_flat  / 255.0
y_train = mnist.y_train
y_test  = mnist.y_test

# Créer et entraîner le modèle
print("\nEntraînement du modèle KNN...")
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
print("Entraînement terminé !")

# Tester le modèle
print("\nTest du modèle...")
accuracy = knn.score(X_test, y_test)
print(f"Précision : {accuracy * 100:.2f}%")