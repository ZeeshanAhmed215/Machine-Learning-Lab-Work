import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
X = iris.data  # Features
y = iris.target  # True labels (species)
feature_names = iris.feature_names

print("Data shape:", X.shape)
print("Feature names:", feature_names)
print("Target classes:", iris.target_names)

from sklearn.preprocessing import StandardScaler

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

from scipy.cluster.hierarchy import dendrogram, linkage

# Compute the linkage matrix using Ward's method
linked = linkage(X_scaled, method='ward')

# Plot the dendrogram
plt.figure(figsize=(10, 6))
dendrogram(linked, orientation='top', distance_sort='descending')
plt.title("Hierarchical Clustering Dendrogram (Iris Dataset)")
plt.xlabel("Sample Index")
plt.ylabel("Euclidean Distance (Ward)")
plt.show()


from sklearn.cluster import AgglomerativeClustering

# Apply Agglomerative Clustering
agg_cluster = AgglomerativeClustering(
    n_clusters=3, metric="euclidean", linkage="ward"
)
cluster_labels = agg_cluster.fit_predict(X_scaled)

print("Cluster labels generated for each sample:", cluster_labels[:10])


plt.figure(figsize=(8, 6))
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=cluster_labels,
    cmap="viridis",
    edgecolor="k",
    s=50,
)
plt.title("Agglomerative Clustering Results (First Two Features)")
plt.xlabel(f"Scaled {feature_names[0]}")
plt.ylabel(f"Scaled {feature_names[1]}")
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

from sklearn.metrics import adjusted_rand_score

# Calculate Adjusted Rand Index
ari = adjusted_rand_score(y, cluster_labels)
print(f"Adjusted Rand Index (ARI): {ari:.4f}")

