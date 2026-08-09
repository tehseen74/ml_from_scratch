import numpy as np
X = np.array([
    [1, 1, 0],
    [1, 0, 1],
    [1, 1, 1],
    [0, 0, 1],
    [0, 1, 0],
    [0, 0, 0]
])

y = np.array([1, 1, 1, 0, 0, 0])

#number of training examples
m =len(y)

#Number of features
n = X.shape[1]

#prior probability P(y)
phi =np.mean(y)

#Laplace smoothing parameter
alpha = 1

# P(x_j = 1 | y = 1)
phi1 = (np.sum(X[y == 1], axis=0) + alpha) / (
    np.sum(y == 1) + 2 * alpha
)

# P(x_j = 1 | y = 0)
phi0 = (np.sum(X[y == 0], axis=0) + alpha) / (
    np.sum(y == 0) + 2 * alpha
)

# Query point
x_query = np.array([1, 0, 1])

# Calculate log P(x | y=1)
log_likelihood_1 = np.sum(
    x_query * np.log(phi1) +
    (1 - x_query) * np.log(1 - phi1)
)

# Calculate log P(x | y=0)
log_likelihood_0 = np.sum(
    x_query * np.log(phi0) +
    (1 - x_query) * np.log(1 - phi0)
)

#Add log prior
log_score_1 = log_likelihood_1 + np.log(phi)
log_score_0 = log_likelihood_0 + np.log(1 - phi)

# Prediction
prediction = 1 if log_score_1 > log_score_0 else 0

print("P(y=1):", phi)
print("P(x_j=1 | y=1):", phi1)
print("P(x_j=1 | y=0):", phi0)

print("\nPrediction:", prediction)