import numpy as np

# Each row = one training example
# Columns = feature counts
# free, offer, meeting
X = np.array([
    [2, 1, 0],
    [1, 2, 0],
    [3, 1, 1],
    [0, 0, 3],
    [0, 1, 2],
    [0, 0, 1]
])

# Class labels
y = np.array([1, 1, 1, 0, 0, 0])

# Number of features
n = X.shape[1]

# Prior probability P(y=1)
phi = np.mean(y)

# Laplace smoothing
alpha = 1

# Total feature counts for each class
count_class_1 = np.sum(X[y == 1])
count_class_0 = np.sum(X[y == 0])

# Count of each feature within each class
feature_count_1 = np.sum(X[y == 1], axis=0)
feature_count_0 = np.sum(X[y == 0], axis=0)

# P(feature | y=1)
phi1 = (feature_count_1 + alpha) / (
    count_class_1 + alpha * n
)

# P(feature | y=0)
phi0 = (feature_count_0 + alpha) / (
    count_class_0 + alpha * n
)

# New example
# free=2, offer=1, meeting=0
x_query = np.array([2, 1, 0])

# Log likelihoods
log_likelihood_1 = np.sum(
    x_query * np.log(phi1)
)

log_likelihood_0 = np.sum(
    x_query * np.log(phi0)
)

# Add log priors
log_score_1 = log_likelihood_1 + np.log(phi)
log_score_0 = log_likelihood_0 + np.log(1 - phi)

# Prediction
prediction = 1 if log_score_1 > log_score_0 else 0

print("P(y=1):", phi)
print("P(feature | y=1):", phi1)
print("P(feature | y=0):", phi0)
print("Prediction:", prediction)