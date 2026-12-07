import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

class MNIST:
    def __init__(self):
        print("Chargement de MNIST...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False)

        X = mnist.data
        y = mnist.target

        self.X_train = X[:60000].reshape(60000, 28, 28)
        self.X_test  = X[60000:].reshape(10000, 28, 28)
        self.y_train = y[:60000]
        self.y_test  = y[60000:]
        self.X_train_flat = self.X_train.reshape(60000, 784)
        self.X_test_flat  = self.X_test.reshape(10000, 784)

        print("Chargement terminé !")
        print(f"X_train : {self.X_train.shape}")
        print(f"X_test  : {self.X_test.shape}")
        print(f"X_train_flat : {self.X_train_flat.shape}")
        print(f"X_test_flat  : {self.X_test_flat.shape}")

    def show_image(self, dataset, index):
        if dataset == "train":
            image = self.X_train[index]
            label = self.y_train[index]
        else:
            image = self.X_test[index]
            label = self.y_test[index]

        plt.imshow(image, cmap='gray')
        plt.title(f"Chiffre : {label}")
        plt.axis('off')
        plt.show()

    def show_stats(self):
        print("\n--- Distribution des chiffres ---")
        print(f"{'Chiffre':<10} {'Train':<10} {'Test':<10}")
        print("-" * 30)
        for digit in range(10):
            train_count = np.sum(self.y_train == str(digit))
            test_count  = np.sum(self.y_test  == str(digit))
            print(f"{digit:<10} {train_count:<10} {test_count:<10}")

    def show_mean_digits(self):
        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        fig.suptitle("Image moyenne de chaque chiffre")

        for digit in range(10):
            images = self.X_train[self.y_train == str(digit)]
            mean_image = np.mean(images, axis=0)

            ax = axes[digit // 5][digit % 5]
            ax.imshow(mean_image, cmap='gray')
            ax.set_title(f"Chiffre {digit}")
            ax.axis('off')

        plt.tight_layout()
        plt.show()

mnist = MNIST()
mnist.show_image("train", 1)
mnist.show_stats()
mnist.show_mean_digits()