import pandas as pd
import numpy as np

#Load data
df= pd.read_csv('logistic_data.csv')
x= df[['x1','x2']].to_numpy()
# Mean of each feature
mu = np.mean(x, axis=0)
#Standard deviation of each feature
sigma = np.std(x, axis=0)
# Scale features
x = (x-mu)/ sigma
y= df['y'].to_numpy()
x = np.c_[np.ones(len(x)), x]
theta= np.zeros(x.shape[1])
alpha= 0.01
iterations=1000

def sigmoid(z):
    return 1 / (1 + np.exp(-z))
    
def compute_cost(x, y, theta):
    m = len(y)
    h = sigmoid(x @ theta)
    h = np.clip(h, 1e-15, 1-1e-15)
    cost = -(1/m) * np.sum(
        y*np.log(h) + (1-y)*np.log(1-h)
    )
    return cost

def gradient_descent(x, y, theta, alpha, iterations):
    m = len(y)
    for i in range(iterations):
        h = sigmoid(x @ theta)
        gradient = (1/m) * x.T @ (h - y)
        theta = theta - alpha * gradient

        if i % 100 == 0:
            print(
                f"Iteration {i} | Cost = {compute_cost(x, y, theta)}"
            )

    return theta

theta = gradient_descent(x,y,theta,alpha,iterations)
probabilities = sigmoid(x @ theta)
predictions = (probabilities >= 0.5).astype(int)
accuracy = np.mean(predictions == y)
print("\nTheta:")
print(theta)
print("Accuracy:", accuracy)