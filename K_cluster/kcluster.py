import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol

        self.centroids = None
        self.labels = None

    def _initialize_centroids(self, X):
        # Randomly choose k points as the initial centroids
        indices = np.random.choice(len(X), self.k, replace=False)
        return X[indices].copy()

    def _assign_clusters(self, X):
        # Compute squared Euclidean distance from every point
        # to every centroid
        distances = np.sum(
            (X[:, np.newaxis] - self.centroids) ** 2,
            axis=2
        )

        # Assign each point to the closest centroid
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels):
        new_centroids = np.zeros((self.k, X.shape[1]))

        for j in range(self.k):
            points = X[labels == j]

            if len(points) > 0:
                new_centroids[j] = np.mean(points, axis=0)
            else:
                # If a cluster gets no points, keep its old centroid
                new_centroids[j] = self.centroids[j]

        return new_centroids

    def _compute_cost(self, X, labels):
        # K-means objective:
        # sum of squared distances between points
        # and their assigned centroids
        cost = 0

        for j in range(self.k):
            points = X[labels == j]

            if len(points) > 0:
                cost += np.sum((points - self.centroids[j]) ** 2)

        return cost

    def fit(self, X):
        self.centroids = self._initialize_centroids(X)

        for i in range(self.max_iters):

            # Step 1: Assign each point to its closest centroid
            labels = self._assign_clusters(X)

            # Step 2: Move each centroid to the mean
            # of the points assigned to it
            new_centroids = self._update_centroids(X, labels)

            # Check how much the centroids changed
            change = np.linalg.norm(new_centroids - self.centroids)

            self.centroids = new_centroids
            self.labels = labels

            if change < self.tol:
                print(f"Converged after {i + 1} iterations")
                break

        return self

    def predict(self, X):
        return self._assign_clusters(X)

    def fit_predict(self, X):
        self.fit(X)
        return self.labels


# Example

np.random.seed(42)

# Create some sample data
cluster1 = np.random.randn(50, 2) + [2, 2]
cluster2 = np.random.randn(50, 2) + [7, 6]
cluster3 = np.random.randn(50, 2) + [3, 8]

X = np.vstack([cluster1, cluster2, cluster3])


# Train K-Means
kmeans = KMeans(k=3)

labels = kmeans.fit_predict(X)


# --------------------------------------------------
# Visualize the clusters
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for j in range(kmeans.k):
    points = X[labels == j]
    plt.scatter(points[:, 0], points[:, 1], label=f"Cluster {j + 1}")

plt.scatter(
    kmeans.centroids[:, 0],
    kmeans.centroids[:, 1],
    marker="X",
    s=200,
    label="Centroids"
)
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("K-Means Clustering")
plt.legend()
plt.show()