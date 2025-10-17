# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# 2️⃣ Load the Iris dataset
iris = load_iris()
X = iris.data  # features: sepal length, sepal width, petal length, petal width
y = iris.target  # actual species (0 = setosa, 1 = versicolor, 2 = virginica)

# 3️⃣ Scale the features (important for clustering)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4️⃣ Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_pred = kmeans.fit_predict(X_scaled)

# 5️⃣ Visualize the Clusters
plt.figure(figsize=(8,6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_pred, cmap='rainbow', s=50)
plt.title("K-Means Clusters on Iris Dataset")
plt.xlabel("Sepal Length (scaled)")
plt.ylabel("Sepal Width (scaled)")
plt.show()

# 6️⃣ Compare Predicted Clusters vs Actual Labels
# (Since K-Means is unsupervised, the cluster numbers may not match actual labels directly)
print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred))

print("\nClassification Report:")
print(classification_report(y, y_pred))

# 7️⃣ Visualize Actual vs Predicted Side by Side
fig, ax = plt.subplots(1, 2, figsize=(14,6))

# Actual labels
ax[0].scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='rainbow', s=50)
ax[0].set_title("Actual Species Labels")

# K-Means Predicted
ax[1].scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_pred, cmap='rainbow', s=50)
ax[1].set_title("K-Means Predicted Clusters")

plt.show()
