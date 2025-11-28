import numpy as np
import pandas as pd

X = pd.read_csv('customers.csv').drop(columns=["Region"])
mean = X.mean()
std = X.std()
X_centered = (X - mean) / std
m = len(X_centered)
cov_matrix = (X_centered.T @ X_centered) / (m - 1)
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
cum_var = np.cumsum(explained_variance_ratio)
k = np.argmax(cum_var >= 0.95) + 1
print("Best k =", k)
X_reduced = X_centered @ eigenvectors[:, :k]
print("Reduced data shape:", X_reduced.shape)

'''add code to store mean , std and eigenvectors in json file for future use ; each one in single line'''
import json
pca_params = {
    "mean": mean.tolist(),
    "std": std.tolist(),
    "eigenvectors": eigenvectors[:, :k].tolist()
}
with open('pca_params.json', 'w') as f:
    json.dump(pca_params, f, indent=4)
    