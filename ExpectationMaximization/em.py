import numpy as np
import matplotlib.pyplot as plt


class GaussianMixture:
    def __init__(self, k=2, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol

        self.mu = None
        self.sigma = None
        self.phi = None
        self.responsibilities = None

    def _initialize_parameters(self, X):
        # Pick initial means from the data
        indices = np.random.choice(len(X), self.k, replace=False)

        self.mu = X[indices].copy()

        # Start with the same variance for each Gaussian
        self.sigma = np.ones(self.k) * np.var(X)

        # Equal mixing coefficients
        self.phi = np.ones(self.k) / self.k

    def _gaussian(self, X, mean, variance):
        return (
            1 / np.sqrt(2 * np.pi * variance)
        ) * np.exp(
            -(X - mean) ** 2 / (2 * variance)
        )

    def _e_step(self, X):
        # Compute p(x | z = j) * p(z = j)
        probabilities = np.zeros((len(X), self.k))

        for j in range(self.k):
            probabilities[:, j] = (
                self.phi[j]
                * self._gaussian(X, self.mu[j], self.sigma[j])
            )

        # Normalize so that responsibilities
        # for each data point sum to 1
        total = np.sum(probabilities, axis=1, keepdims=True)

        responsibilities = probabilities / (total + 1e-12)

        return responsibilities

    def _m_step(self, X, responsibilities):
        # Effective number of points assigned to each Gaussian
        N = np.sum(responsibilities, axis=0)

        # Update mixing coefficients
        self.phi = N / len(X)

        # Update means
        self.mu = np.sum(
            responsibilities * X[:, np.newaxis],
            axis=0
        ) / N

        # Update variances
        for j in range(self.k):
            difference = X - self.mu[j]

            self.sigma[j] = np.sum(
                responsibilities[:, j] * difference ** 2
            ) / N[j]

    def _log_likelihood(self, X):
        probabilities = np.zeros((len(X), self.k))

        for j in range(self.k):
            probabilities[:, j] = (
                self.phi[j]
                * self._gaussian(X, self.mu[j], self.sigma[j])
            )

        likelihood = np.sum(probabilities, axis=1)

        return np.sum(np.log(likelihood + 1e-12))

    def fit(self, X):
        X = np.asarray(X).flatten()

        self._initialize_parameters(X)

        previous_likelihood = None

        for i in range(self.max_iters):

            #E-step
            self.responsibilities = self._e_step(X)
            #M-step
            self._m_step(X, self.responsibilities)

            # Check convergence using log-likelihood
            likelihood = self._log_likelihood(X)

            if previous_likelihood is not None:
                if abs(likelihood - previous_likelihood) < self.tol:
                    print(f"Converged after {i + 1} iterations")
                    break

            previous_likelihood = likelihood

        return self

    def predict(self, X):
        responsibilities = self._e_step(np.asarray(X).flatten())
        return np.argmax(responsibilities, axis=1)

    def predict_proba(self, X):
        return self._e_step(np.asarray(X).flatten())


# Example

np.random.seed(42)

# Create data from two Gaussian distributions
cluster1 = np.random.normal(loc=2, scale=0.7, size=150)
cluster2 = np.random.normal(loc=7, scale=1.0, size=150)

X = np.concatenate([cluster1, cluster2])


# Shuffle the data
np.random.shuffle(X)


# Train EM
model = GaussianMixture(k=2)

model.fit(X)


print("Means:")
print(model.mu)

print("\nVariances:")
print(model.sigma)

print("\nMixing coefficients:")
print(model.phi)

# Visualize the result

plt.figure(figsize=(9, 5))

plt.hist(
    X,
    bins=30,
    density=True,
    alpha=0.6
)

x = np.linspace(X.min(), X.max(), 500)

for j in range(model.k):

    density = (
        model.phi[j]
        * model._gaussian(
            x,
            model.mu[j],
            model.sigma[j]
        )
    )

    plt.plot(
        x,
        density,
        linewidth=2,
        label=f"Gaussian {j + 1}"
    )

plt.xlabel("x")
plt.ylabel("Density")
plt.title("Gaussian Mixture Model using EM")
plt.legend()
plt.show()