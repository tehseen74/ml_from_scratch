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

xtx=x.T @ x
xtx_inv= np.linalg.inv(xtx)
xty= x.T @ y
theta= xtx_inv @ xty
theta0_unscaled = theta[0] - np.sum(theta[1:] * mu / sigma)
theta_rest_unscaled = theta[1:] /sigma
print("\nTheta:")
print(theta)