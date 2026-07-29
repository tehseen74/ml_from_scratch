import pandas as pd
import numpy as np
from pathlib import Path

# Load the dataset from the same folder as this script
csv_path = Path(__file__).with_name("housing_data.csv")
df = pd.read_csv(csv_path)

x = df[['x1', 'x2']].to_numpy()

# Mean of each feature
mu = np.mean(x, axis=0)
# Standard deviation of each feature
sigma = np.std(x, axis=0)

# Scale features
x = (x - mu) / sigma
y = df['y'].to_numpy()
x = np.c_[np.ones(len(x)), x]

x_query = np.array([0.5, -1.2])
tau = 0.5
distances = np.sum((x[:, 1:] - x_query) ** 2, axis=1)
weights = np.exp(-distances / (2 * tau**2))
W = np.diag(weights)

xtx = x.T @ W @ x
xty = x.T @ W @ y
theta = np.linalg.solve(xtx, xty)

x_query_with_bias = np.insert(x_query, 0, 1)
prediction = x_query_with_bias @ theta

print("Prediction:", prediction)
