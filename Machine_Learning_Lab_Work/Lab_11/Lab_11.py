import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

# Task 1: Load and Explore Data
iris = load_iris()
X = iris.data
y_true = iris.target
feature_names = iris.feature_names

df = pd.DataFrame(X, columns=feature_names)
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())
print("\nSummary statistics:\n", df.describe())

# Task 2: Data Preprocessing (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Task 3: Create Dendrogram
linked = linkage(X_scaled, method='ward')

plt.figure(figsize=(12, 6))
dendrogram(
    linked,
    orientation='top',
    distance_sort='descending',
    show_leaf_counts=True
)
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)')
plt.xlabel('Sample Index')
plt.ylabel('Euclidean Distance')
plt.tight_layout()
plt.show()

# Task 4: Apply Agglomerative Clustering
agg_clustering = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
y_pred = agg_clustering.fit_predict(X_scaled)

# Task 5: Visualize Clusters (using the first two features)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=y_pred,
    cmap='viridis',
    edgecolors='k',
    s=70
)
plt.title('Agglomerative Clustering on Iris Dataset (First Two Standardized Features)')
plt.xlabel(f'{feature_names[0]} (standardized)')
plt.ylabel(f'{feature_names[1]} (standardized)')
plt.colorbar(scatter, label='Cluster Label')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Task 6: Evaluation (Adjusted Rand Index)
ari_score = adjusted_rand_score(y_true, y_pred)
print(f"\nAdjusted Rand Index (ARI): {ari_score:.4f}")