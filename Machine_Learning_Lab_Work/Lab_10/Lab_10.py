import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load your customer segmentation dataset
df = pd.read_csv(r"E:/Online Courses/ML_Lab_Work/Machine_Learning_Lab_Work/Lab_10/Customer.csv")
# Display first five records
print(df.head())

# Dataset information
print("\nDataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())



# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Normalize features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Normalized Data:")
print(X_scaled[:5])



from sklearn.cluster import KMeans

wcss = []

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title("Elbow Method for Customer Segmentation")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")

plt.grid()
plt.show()



# Create KMeans model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

# Fit model and predict clusters
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to original dataset
df['Cluster'] = clusters

# Display results
print(df.head(10))

# Count customers in each cluster
print("\nCustomers in Each Cluster:")
print(df['Cluster'].value_counts().sort_index())


plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='viridis',
    s=100
)

plt.title("Mall Customer Segmentation Using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")

plt.legend(title="Customer Cluster")

plt.grid()
plt.show()


from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score

# Silhouette Score
sil_score = silhouette_score(
    X_scaled,
    clusters
)

# Davies-Bouldin Score
db_score = davies_bouldin_score(
    X_scaled,
    clusters
)

print("Silhouette Score:", sil_score)

print("Davies-Bouldin Score:", db_score)

# Calculate average values for each cluster
cluster_analysis = df.groupby('Cluster')[
    ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
].mean()

print(cluster_analysis.round(2))

