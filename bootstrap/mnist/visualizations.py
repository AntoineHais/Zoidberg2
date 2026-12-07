import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from mnist import MNIST

# Charger et normaliser
mnist = MNIST()
X_train = mnist.X_train_flat / 255.0
X_test  = mnist.X_test_flat  / 255.0
y_train = mnist.y_train
y_test  = mnist.y_test

# Entraîner
print("Entraînement...")
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Prédictions
print("Prédictions...")
y_pred = knn.predict(X_test)

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title("Matrice de confusion KNN")
plt.show()

# Taux d'erreur par chiffre
print("\n--- Taux d'erreur par chiffre ---")
fig, ax = plt.subplots(figsize=(10, 5))
errors = []
for digit in range(10):
    mask = y_test == str(digit)
    total = np.sum(mask)
    correct = np.sum(y_pred[mask] == y_test[mask])
    error_rate = (1 - correct / total) * 100
    errors.append(error_rate)
    print(f"Chiffre {digit} : {error_rate:.2f}% d'erreur")

ax.bar(range(10), errors, color='salmon')
ax.set_xlabel("Chiffre")
ax.set_ylabel("Taux d'erreur (%)")
ax.set_title("Taux d'erreur par chiffre")
ax.set_xticks(range(10))
plt.tight_layout()
plt.show()