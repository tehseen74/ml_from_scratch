import numpy as np
import matplotlib.pyplot as plt


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.eigenvalues = None
        self.full_eigenvalues = None  # Store total variance

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        covariance = (X_centered.T @ X_centered) / (X.shape[0] - 1)

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        indices = np.argsort(eigenvalues)[::-1]

        self.full_eigenvalues = eigenvalues[indices]  # Keep all eigenvalues
        eigenvectors = eigenvectors[:, indices]

        self.eigenvalues = self.full_eigenvalues[:self.n_components]
        self.components = eigenvectors[:, :self.n_components]

        return self

    def transform(self, X):
        X_centered = X - self.mean
        return X_centered @ self.components

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X):
        return X @ self.components.T + self.mean

    def explained_variance_ratio(self):
        # Divide selected variance by total variance across all dimensions
        return self.eigenvalues / np.sum(self.full_eigenvalues)


# Example execution
np.random.seed(42)

X = np.random.randn(200, 2)
X[:, 1] = 0.8 * X[:, 0] + 0.3 * X[:, 1]

pca = PCA(n_components=1)
X_reduced = pca.fit_transform(X)

print("Components:\n", pca.components)
print("\nExplained Variance Ratio:\n", pca.explained_variance_ratio())

X_reconstructed = pca.inverse_transform(X_reduced)

plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], alpha=0.6, label="Original")
plt.scatter(X_reconstructed[:, 0], X_reconstructed[:, 1], alpha=0.6, label="Reconstructed")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("PCA Projection")
plt.legend()
plt.show()