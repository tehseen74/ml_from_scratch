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

# SVM labels
y = np.array([-1, -1, -1, 1, 1, 1])

def objective(w):
    return 0.5 * np.sum(w ** 2)

def constraints_satisfied(w, b):
    margins = y * (X @ w + b)
    return np.all(margins >= 1)


# Search range
values = np.arange(-5, 5.1, 0.1)

best_w = None
best_b = None
best_cost = np.inf

for w1 in values:
    for w2 in values:
        w = np.array([w1, w2])

        # For a fixed w, find a b that satisfies all constraints
        for b in values:

            if constraints_satisfied(w, b):

                cost = objective(w)

                if cost < best_cost:
                    best_cost = cost
                    best_w = w.copy()
                    best_b = b


print("Best w:", best_w)
print("Best b:", best_b)
print("Objective:", best_cost)

# Predictions
scores = X @ best_w + best_b
predictions = np.where(scores >= 0, 1, -1)

print("\nPredictions:")
print(predictions)

print("Accuracy:", np.mean(predictions == y))