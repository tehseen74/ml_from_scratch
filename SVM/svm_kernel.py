import numpy as np

# Training data
X = np.array([
    [1, 1],
    [2, 1],
    [1, 2],
    [4, 4],
    [5, 4],
    [4, 5]
])

#SVM labels
y = np.array([-1, -1, -1, 1, 1, 1])

# Gaussian kernel parameter
sigma = 1.0


def gaussian_kernel(x, z, sigma):
    distance = np.sum((x - z) ** 2)
    return np.exp(-distance / (2 * sigma ** 2))

# Build kernel matrix
m = len(y)
K = np.zeros((m, m))

for i in range(m):
    for j in range(m):
        K[i, j] = gaussian_kernel(X[i], X[j], sigma)


def dual_objective(alpha):
    term1 = np.sum(alpha)

    term2 = 0.5 * np.sum(
        alpha[:, None]
        * alpha[None, :]
        * y[:, None]
        * y[None, :]
        * K
    )

    return term1 - term2


# Search for alpha values
best_alpha = None
best_value = -np.inf

values = np.arange(0, 2.1, 0.1)

for a1 in values:
    for a2 in values:
        for a3 in values:
            for a4 in values:
                for a5 in values:
                    for a6 in values:

                        alpha = np.array([
                            a1, a2, a3,
                            a4, a5, a6
                        ])

                        # Constraint:
                        # sum(alpha_i * y_i) = 0
                        if not np.isclose(
                            np.sum(alpha * y), 0
                        ):
                            continue

                        value = dual_objective(alpha)

                        if value > best_value:
                            best_value = value
                            best_alpha = alpha.copy()


print("Best alpha:")
print(best_alpha)

print("\nDual objective:")
print(best_value)


# Support vectors
support_vectors = best_alpha > 1e-6

print("\nSupport vectors:")
print(X[support_vectors])


# Prediction using the kernel
def predict(x_query):
    score = 0

    for i in range(m):
        if best_alpha[i] > 1e-6:
            score += (
                best_alpha[i]
                * y[i]
                * gaussian_kernel(X[i], x_query, sigma)
            )

    return 1 if score >= 0 else -1

# Test point
x_query = np.array([3, 3])

prediction = predict(x_query)

print("\nQuery point:", x_query)
print("Prediction:", prediction)