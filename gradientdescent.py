import pandas as pd
import numpy as np

df= pd.read_csv('housing_data.csv')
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
alpha = 0.001
iterations = 1000

def h(x,theta):        #hypothesis
    return x @ theta

def compute_cost(x, y, theta):
    predictions = h(x, theta)
    cost = 0.5 * np.sum((predictions - y) ** 2)
    return cost

for i in range(iterations):

    #Predictions
    predictions =h(x, theta)

    #Error
    error=y- predictions

    #Gradient
    gradient= x.T @ error

    #Update theta
    theta= theta + alpha * gradient

    if i % 100 == 0:
        print(f"Iteration {i} | Cost = {compute_cost(x, y, theta)}")

print("\nTheta:")
theta0_unscaled = theta[0] - np.sum(theta[1:] * mu / sigma)
theta_rest_unscaled = theta[1:] /sigma
print(theta)

