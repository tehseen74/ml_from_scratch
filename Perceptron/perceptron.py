import numpy as np

#training data
#Each row =one example
X = np.array([
    [1, 1],
    [2, 1],
    [1, 2],
    [4, 4],
    [5, 4],
    [4, 5]
])

#Labels
y = np.array([0, 0, 0, 1, 1, 1])

# Add bias term
X = np.c_[np.ones(X.shape[0]), X]

# Initialize parameters
theta = np.zeros(X.shape[1])
alpha = 0.1
iterations = 100

def predict(X, theta):
    z = X @ theta
    return (z >= 0).astype(int)

def perceptron(X, y, theta, alpha, iterations):

    for iteration in range(iterations):

        errors = 0

        for i in range(len(y)):

            prediction = predict(X[i], theta)

            if prediction != y[i]:
                theta += alpha * (y[i] - prediction) * X[i]
                errors += 1

        print(f"Iteration {iteration} | Errors = {errors}")

        if errors == 0:
            break

    return theta


theta = perceptron(X, y, theta, alpha, iterations)

predictions = predict(X, theta)
accuracy = np.mean(predictions == y)

print("\nTheta:")
print(theta)

print("Predictions:")
print(predictions)

print("Accuracy:", accuracy)