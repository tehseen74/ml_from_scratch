import numpy as np
import matplotlib.pyplot as plt


class FactorAnalysis:
    def __init__(self, n_factors, iterations=100):
        self.n_factors = n_factors
        self.iterations = iterations

    def fit(self, X):
        n_samples, n_features = X.shape

        self.mean = np.mean(X, axis=0)
        X = X - self.mean

        Lambda = np.random.randn(n_features, self.n_factors)
        psi = np.ones(n_features)

        for _ in range(self.iterations):

            psi_inv = 1 / psi

            M = np.eye(self.n_factors) + \
                Lambda.T @ (psi_inv[:, None] * Lambda)

            M_inv = np.linalg.inv(M)

            Ez = X @ (psi_inv[:, None] * Lambda) @ M_inv

            Ezz = (
                n_samples * M_inv +
                Ez.T @ Ez
            )

            Lambda = (
                X.T @ Ez
            ) @ np.linalg.inv(Ezz)

            error = X - Ez @ Lambda.T

            psi = np.mean(error ** 2, axis=0)

            psi = np.maximum(psi, 1e-6)

        self.Lambda = Lambda
        self.psi = psi

        return self

    def transform(self, X):
        X = X - self.mean

        psi_inv = 1 / self.psi

        M = np.eye(self.n_factors) + \
            self.Lambda.T @ (psi_inv[:, None] * self.Lambda)

        M_inv = np.linalg.inv(M)

        Z = X @ (psi_inv[:, None] * self.Lambda) @ M_inv

        return Z


np.random.seed(42)

n_samples = 1000

z = np.random.randn(n_samples, 2)

Lambda_true = np.array([
    [2.0, 0.5],
    [1.5, 1.0],
    [0.5, 2.0],
    [1.0, 1.5],
    [2.0, 1.0]
])

noise = 0.4 * np.random.randn(n_samples, 5)

X = z @ Lambda_true.T + noise


fa = FactorAnalysis(
    n_factors=2,
    iterations=100
)

Z = fa.fit(X).transform(X)

print("Learned factor loadings:")
print(fa.Lambda)

plt.figure(figsize=(8, 6))

plt.scatter(Z[:, 0], Z[:, 1], alpha=0.5)

plt.xlabel("Factor 1")
plt.ylabel("Factor 2")
plt.title("Latent Factors")

plt.show()