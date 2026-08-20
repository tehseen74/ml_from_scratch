import numpy as np
import matplotlib.pyplot as plt

class Node:
    def __init__(self, feature=None, threshold=None,
                 left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def _entropy(self, y):
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return -np.sum(probabilities * np.log2(probabilities))

    def _information_gain(self, y, left_y, right_y):
        parent_entropy = self._entropy(y)
        left_weight = len(left_y) / len(y)
        right_weight = len(right_y) / len(y)

        child_entropy = (
            left_weight * self._entropy(left_y)
            + right_weight * self._entropy(right_y)
        )
        return parent_entropy - child_entropy

    def _best_split(self, X, y):
        best_gain = -1
        best_feature = None
        best_threshold = None

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                if not left_mask.any() or not right_mask.any():
                    continue

                left_y = y[left_mask]
                right_y = y[right_mask]

                gain = self._information_gain(y, left_y, right_y)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _most_common(self, y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _build_tree(self, X, y, depth):
        if len(np.unique(y)) == 1:
            return Node(value=y[0])

        if depth >= self.max_depth:
            return Node(value=self._most_common(y))

        if len(y) < self.min_samples_split:
            return Node(value=self._most_common(y))

        feature, threshold, gain = self._best_split(X, y)

        if feature is None or gain <= 0:
            return Node(value=self._most_common(y))

        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return Node(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right
        )

    def fit(self, X, y):
        self.root = self._build_tree(X, y, 0)

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)

        return self._predict_one(x, node.right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def score(self, X, y):
        return np.mean(self.predict(X) == y)

    
    # VISUALIZATION
    def plot_visuals(self, X, y):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
        plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

        # 1. Plot Decision Boundary
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                             np.linspace(y_min, y_max, 200))
        
        Z = self.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        ax1.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
        ax1.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', s=80)
        ax1.set_title("Decision Boundary (NumPy)", fontsize=12, fontweight='bold', pad=15)
        ax1.set_xlabel("Feature 0")
        ax1.set_ylabel("Feature 1")

        # 2. Plot Tree Structure
        def _draw_node(node, x, y, dx, dy, ax):
            if node.value is not None:
                ax.text(x, y, f"Class: {node.value}", ha='center', va='center',
                        bbox=dict(boxstyle="round,pad=0.5", fc="lightgreen", ec="black", lw=1.5),
                        fontsize=10, fontweight='bold')
                return

            ax.text(x, y, f"X[{node.feature}] <= {node.threshold}", ha='center', va='center',
                    bbox=dict(boxstyle="round,pad=0.5", fc="skyblue", ec="black", lw=1.5),
                    fontsize=10, fontweight='bold')

            # Left Child
            ax.annotate("", xy=(x - dx, y - dy), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
            ax.text(x - dx / 2, y - dy / 2, "True", ha='right', va='bottom', fontsize=9, color="green", fontweight='bold')
            _draw_node(node.left, x - dx, y - dy, dx / 2, dy, ax)

            # Right Child
            ax.annotate("", xy=(x + dx, y - dy), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
            ax.text(x + dx / 2, y - dy / 2, "False", ha='left', va='bottom', fontsize=9, color="red", fontweight='bold')
            _draw_node(node.right, x + dx, y - dy, dx / 2, dy, ax)

        ax2.set_axis_off()
        ax2.set_title("Decision Tree Architecture", fontsize=12, fontweight='bold', pad=15)
        _draw_node(self.root, x=0.5, y=0.85, dx=0.22, dy=0.25, ax=ax2)

        # Explicit horizontal spacing and top margin control
        plt.subplots_adjust(wspace=0.35, top=0.85)
        plt.show()


# Example Dataset
X = np.array([
    [1, 1], [1, 2], [2, 1], [2, 2],
    [3, 3], [3, 4], [4, 3], [4, 4]
])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Train and Plot
tree = DecisionTree(max_depth=3)
tree.fit(X, y)
tree.plot_visuals(X, y)