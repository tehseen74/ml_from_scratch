import numpy as np
import matplotlib.pyplot as plt


class ICA:
    def __init__(self, n_components, iterations=1000, learning_rate=0.01):
        self.n_components = n_components
        self.iterations = iterations
        self.learning_rate = learning_rate

    def center(self, X):
        self.mean = np.mean(X, axis=0)
        return X - self.mean

    def whiten(self, X):
        cov = np.cov(X, rowvar=False)

        values, vectors = np.linalg.eigh(cov)

        values = np.maximum(values, 1e-12)

        self.whitening = vectors @ np.diag(1 / np.sqrt(values)) @ vectors.T

        return X @ self.whitening

    def fit(self, X):
        X = self.center(X)
        X = self.whiten(X)

        n_samples, n_features = X.shape

        W = np.random.randn(self.n_components, n_features)
        W = W / np.linalg.norm(W, axis=1, keepdims=True)

        for _ in range(self.iterations):

            for i in range(self.n_components):

                w = W[i]

                y = X @ w

                g = np.tanh(y)
                g_prime = 1 - g ** 2

                w_new = np.mean(X * g[:, None], axis=0)
                w_new -= np.mean(g_prime) * w

                for j in range(i):
                    w_new -= np.dot(w_new, W[j]) * W[j]

                w_new /= np.linalg.norm(w_new)

                W[i] = w_new

        self.W = W
        self.components_ = X @ W.T

        return self

    def transform(self, X):
        X = X - self.mean
        X = X @ self.whitening
        return X @ self.W.T

    def fit_transform(self, X):
        self.fit(X)
        return self.components_


np.random.seed(42)

t = np.linspace(0, 8, 2000)

s1 = np.sin(2 * t)
s2 = np.sign(np.sin(3 * t))
s3 = 2 * (t / 8) % 1 - 1

S = np.column_stack((s1, s2, s3))

A = np.array([
    [1, 1, 0.5],
    [0.5, 2, 1],
    [1.5, 1, 2]
])

X = S @ A.T

ica = ICA(
    n_components=3,
    iterations=1000,
    learning_rate=0.01
)

S_recovered = ica.fit_transform(X)


fig, ax = plt.subplots(3, 3, figsize=(12, 8))

ax[0, 0].plot(t, S[:, 0])
ax[0, 0].set_title("Original Source 1")

ax[0, 1].plot(t, S[:, 1])
ax[0, 1].set_title("Original Source 2")

ax[0, 2].plot(t, S[:, 2])
ax[0, 2].set_title("Original Source 3")

ax[1, 0].plot(t, X[:, 0])
ax[1, 0].set_title("Mixed Signal 1")

ax[1, 1].plot(t, X[:, 1])
ax[1, 1].set_title("Mixed Signal 2")

ax[1, 2].plot(t, X[:, 2])
ax[1, 2].set_title("Mixed Signal 3")

ax[2, 0].plot(t, S_recovered[:, 0])
ax[2, 0].set_title("Recovered Component 1")

ax[2, 1].plot(t, S_recovered[:, 1])
ax[2, 1].set_title("Recovered Component 2")

ax[2, 2].plot(t, S_recovered[:, 2])
ax[2, 2].set_title("Recovered Component 3")

plt.tight_layout()
plt.show()