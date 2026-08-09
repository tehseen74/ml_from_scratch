import pandas as pd
import numpy as np

#Load data
df= pd.read_csv('logistic_data.csv')
x= df[['x1','x2']].to_numpy()
y= df['y'].to_numpy()
m = x.shape[0]
n = x.shape[1]
phi = np.mean(y)
mu0 = np.mean(x[y == 0], axis=0)
mu1 = np.mean(x[y == 1], axis=0)

sigma = np.zeros((n, n))

for i in range(m):
    if y[i] == 0:
        diff = x[i] - mu0
    else:
        diff = x[i] - mu1
    sigma += np.outer(diff, diff)
sigma /= m

sigma_inv = np.linalg.inv(sigma)

#Query point
x_query = np.array([0.5, -1.2])

# Difference from each class mean
diff0 = x_query - mu0
diff1 = x_query - mu1

#Mahalanobis distance squared
distance0 = diff0.T @ sigma_inv @ diff0
distance1 = diff1.T @ sigma_inv @ diff1

#Class scores
score0 = (1 - phi) * np.exp(-0.5 * distance0)
score1 = phi * np.exp(-0.5 * distance1)

#prediction
prediction = 1 if score1 > score0 else 0

print("Phi:", phi)
print("Mu0:", mu0)
print("Mu1:", mu1)
print("Covariance Matrix:")
print(sigma)
print("Prediction:", prediction)