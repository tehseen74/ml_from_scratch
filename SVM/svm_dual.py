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

#SVM labels must be -1 and +1
y = np.array([-1, -1, -1, 1, 1, 1])

#Number of training examples
m = len(y)

# Compute the Gram matrix
K = X @ X.T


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


# Recover w from alpha
w = np.sum(
    best_alpha[:, None] * y[:, None] * X,
    axis=0
)

print("\nRecovered w:")
print(w)


# Find support vectors
support_vectors = best_alpha > 1e-6

print("\nSupport vectors:")
print(X[support_vectors])