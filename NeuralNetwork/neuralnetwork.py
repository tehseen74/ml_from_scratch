import numpy as np
import matplotlib.pyplot as plt


class NeuralNetwork:
    def __init__(self, layers, learning_rate=0.1, iterations=5000):
        self.layers = layers
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = []
        self.biases = []

        for i in range(len(layers) - 1):
            w = np.random.randn(layers[i], layers[i + 1])
            w *= np.sqrt(2 / layers[i])

            b = np.zeros((1, layers[i + 1]))

            self.weights.append(w)
            self.biases.append(b)

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        activations = [X]
        zs = []

        a = X

        for i in range(len(self.weights) - 1):
            z = a @ self.weights[i] + self.biases[i]
            a = self.sigmoid(z)

            zs.append(z)
            activations.append(a)

        z = a @ self.weights[-1] + self.biases[-1]
        a = self.softmax(z)

        zs.append(z)
        activations.append(a)

        return activations, zs

    def loss(self, y, output):
        m = y.shape[0]

        output = np.clip(output, 1e-15, 1 - 1e-15)

        return -np.sum(y * np.log(output)) / m

    def backward(self, X, y, activations, zs):
        m = X.shape[0]

        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)

        delta = activations[-1] - y

        dW[-1] = activations[-2].T @ delta / m
        db[-1] = np.sum(delta, axis=0, keepdims=True) / m

        for i in range(len(self.weights) - 2, -1, -1):

            a = activations[i + 1]

            delta = (
                delta @ self.weights[i + 1].T
            ) * a * (1 - a)

            dW[i] = activations[i].T @ delta / m
            db[i] = np.sum(delta, axis=0, keepdims=True) / m

        return dW, db

    def fit(self, X, y):
        self.loss_history = []

        for i in range(self.iterations):

            activations, zs = self.forward(X)

            output = activations[-1]

            loss = self.loss(y, output)

            dW, db = self.backward(
                X, y, activations, zs
            )

            for j in range(len(self.weights)):
                self.weights[j] -= self.learning_rate * dW[j]
                self.biases[j] -= self.learning_rate * db[j]

            self.loss_history.append(loss)

            if i % 500 == 0:
                print("iteration:", i, "loss:", loss)

    def predict_proba(self, X):
        activations, _ = self.forward(X)
        return activations[-1]

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1)


np.random.seed(42)

n = 400

X = np.random.randn(n, 2)

y = (
    (X[:, 0] ** 2 + X[:, 1] ** 2) < 1.5
).astype(int)

Y = np.zeros((n, 2))
Y[np.arange(n), y] = 1


nn = NeuralNetwork(
    layers=[2, 8, 8, 2],
    learning_rate=0.1,
    iterations=5000
)

nn.fit(X, Y)

predictions = nn.predict(X)

accuracy = np.mean(predictions == y)

print("Accuracy:", accuracy)


plt.figure(figsize=(8, 5))

plt.plot(nn.loss_history)

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Training Loss")

plt.show()


plt.figure(figsize=(7, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=predictions
)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Neural Network Predictions")

plt.show()