# Student: Gleb Matyushev
# Student ID: 12552707
# Group: Whales (Gleb Matyushev, Arshia Najmaei, Husein Aliyev, and Mykyta Kulakov)
# Dataset: Wine Quality (Red Wine)
# Algorithm: K-means Clustering

# K-means is an unsupervised learning algorithm.
# It groups wines according to similarities in their physicochemical measurements.
# The quality score is not used to train the model, but is used later
# to help interpret the resulting clusters.


# ---------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------

# Look for the CSV in the data folder
data_path = Path.cwd() / "data" / "winequality-red.csv"

if not data_path.is_file():
    raise FileNotFoundError(f"Dataset not found: {data_path}")

# The original CSV uses semicolons as separators
df = pd.read_csv(data_path, sep=";")

print("\nDataset shape (rows, columns):", df.shape)

print("\nFirst 5 rows:")
print(df.head().to_string(index=False))

print("\nDataset information:")
df.info()


# ---------------------------------------------------------
# 3. Data inspection and preprocessing setup
# ---------------------------------------------------------

# quality is the sensory score assigned by wine tasters
# We keep it separately because it must not be used for clustering
X = df.drop(columns="quality")
y_quality = df["quality"]

print("\nNumber of wine samples:", len(df))
print("Number of clustering features:", X.shape[1])

print("\nMissing values in each feature:")
print(X.isna().sum().rename("Missing Values").to_string())

print("\nDuplicate rows:", df.duplicated().sum())

# Show basic statistics for the numerical measurements
print("\nDescriptive statistics of the input features:")
print(X.describe().round(2).to_string())

print("\nWine quality distribution:")
quality_distribution = y_quality.value_counts().sort_index()

quality_summary = pd.DataFrame(
    {
        "Quality Score": quality_distribution.index,
        "Number of Wines": quality_distribution.values,
        "Percentage": (quality_distribution.values / len(df) * 100).round(2),
    }
)

print(quality_summary.to_string(index=False))

# Check whether the input data contains missing or infinite values
if X.isna().any().any():
    raise ValueError("The dataset contains missing values.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("The dataset contains infinite values.")

# K-means uses Euclidean distance.
# Features with large numerical ranges could dominate this distance.
# StandardScaler will give every feature a comparable scale later.
scaler = StandardScaler()


# ---------------------------------------------------------
# 4. Exploratory data analysis
# ---------------------------------------------------------

# Wine quality distribution

plt.figure(figsize=(9, 5))

sns.countplot(data=df, x="quality", color="steelblue")

plt.title("Distribution of Red Wine Quality Scores")
plt.xlabel("Wine Quality Score")
plt.ylabel("Number of Wine Samples")
plt.tight_layout()
plt.show()


# Distributions of the physicochemical measurements

# Each histogram shows the frequency of different measurement values
hist_axes = X.hist(figsize=(15, 11), bins=25, edgecolor="black")

for ax, feature in zip(hist_axes.flat, X.columns):
    ax.set_title(f"Distribution of {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Number of Wine Samples")

plt.suptitle("Distributions of Red Wine Physicochemical Features", fontsize=15, y=1.02)

plt.tight_layout()
plt.show()


# Correlations between physicochemical features

correlation_matrix = X.corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    cbar_kws={"label": "Pearson Correlation"},
)

plt.title("Correlation Between Wine Physicochemical Features")
plt.xlabel("Physicochemical Feature")
plt.ylabel("Physicochemical Feature")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# Alcohol and volatile acidity in relation to wine quality

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="alcohol",
    y="volatile acidity",
    hue="quality",
    palette="viridis",
    alpha=0.7,
)

plt.title("Alcohol vs Volatile Acidity by Wine Quality")
plt.xlabel("Alcohol (% by Volume)")
plt.ylabel("Volatile Acidity")
plt.legend(title="Wine Quality Score")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 5. Train/test split and scaling
# ---------------------------------------------------------

# Split the input features and quality scores together
# Quality is retained only for later cluster interpretation
# 80% is used for training and 20% for testing
X_train, X_test, y_quality_train, y_quality_test = train_test_split(
    X, y_quality, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Fit the scaler only on training data
# This prevents information from the test set influencing preprocessing
X_train_scaled = scaler.fit_transform(X_train)

# Use the same scaling parameters to transform test data
X_test_scaled = scaler.transform(X_test)

print("\nScaled training data shape:", X_train_scaled.shape)
print("Scaled testing data shape:", X_test_scaled.shape)

print("\nTraining feature means after scaling:")
print(pd.Series(X_train_scaled.mean(axis=0), index=X.columns).round(3).to_string())

print("\nTraining feature standard deviations after scaling:")
print(pd.Series(X_train_scaled.std(axis=0), index=X.columns).round(3).to_string())


# ---------------------------------------------------------
# 6. K-means implementation from scratch
# ---------------------------------------------------------


class KMeans:
    # k is the number of clusters
    # max_iters limits the number of update iterations
    # tol determines when centroid movement is small enough to stop
    # random_state makes centroid initialization reproducible

    def __init__(self, k=3, max_iters=300, tol=1e-4, random_state=42):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iters_ = 0

    # Train the clustering model on the supplied data
    def fit(self, X):

        X = self._validate(X)

        if self.k < 2 or self.k > len(X):
            raise ValueError("k must be between 2 and the number of samples.")

        rng = np.random.default_rng(self.random_state)

        # Start with better initial centroids using K-means++
        self.centroids_ = self._init_centroids(X, rng)

        # Repeat assignment and centroid updates until convergence
        for i in range(1, self.max_iters + 1):
            labels = self._assign(X)

            new_centroids = self._update(X, labels)

            # Measure the total movement of all centroids
            shift = np.linalg.norm(new_centroids - self.centroids_)

            self.centroids_ = new_centroids
            self.n_iters_ = i

            # Stop when centroid movement is smaller than the tolerance
            if shift < self.tol:
                break

        # Assign all samples again using the final centroids
        self.labels_ = self._assign(X)

        # Calculate the final within-cluster sum of squared distances
        self.inertia_ = self._compute_inertia(X, self.labels_)

        return self

    # Assign new samples to the nearest learned centroid
    def predict(self, X):

        if self.centroids_ is None:
            raise RuntimeError("Call fit() before predict().")

        X = self._validate(X)

        return self._assign(X)

    # K-means++ initialization
    def _init_centroids(self, X, rng):

        n_samples = X.shape[0]

        # Select the first centroid randomly
        first = rng.integers(n_samples)
        centroids = [X[first]]

        # Keep the squared distance to the nearest selected centroid
        closest_distances = np.sum((X - centroids[0]) ** 2, axis=1)

        # Choose the remaining centroids with probability
        # proportional to their squared distance from existing centroids
        for _ in range(1, self.k):
            total_distance = closest_distances.sum()

            if total_distance == 0:
                chosen = rng.integers(n_samples)
            else:
                probabilities = closest_distances / total_distance
                chosen = rng.choice(n_samples, p=probabilities)

            centroids.append(X[chosen])

            new_distances = np.sum((X - X[chosen]) ** 2, axis=1)

            # Keep the distance to the closest selected centroid
            closest_distances = np.minimum(closest_distances, new_distances)

        return np.array(centroids)

    # Assign every sample to its nearest centroid
    def _assign(self, X):

        # Broadcasting calculates distances between every sample
        # and every centroid without an explicit loop over samples
        distances = np.sum((X[:, None, :] - self.centroids_[None, :, :]) ** 2, axis=2)

        # Return the index of the closest centroid
        return np.argmin(distances, axis=1)

    # Recalculate centroids using the mean of their assigned samples
    def _update(self, X, labels):

        # Calculate the sum of feature values in each cluster
        sums = np.zeros_like(self.centroids_)

        np.add.at(sums, labels, X)

        # Count how many samples belong to each cluster
        counts = np.bincount(labels, minlength=self.k)

        # Avoid division by zero for empty clusters
        new_centroids = self.centroids_.copy()

        non_empty = counts > 0

        new_centroids[non_empty] = sums[non_empty] / counts[non_empty, None]

        # If a cluster is empty, retain its previous centroid
        return new_centroids

    # Calculate inertia for the final clustering
    def _compute_inertia(self, X, labels):

        assigned_centroids = self.centroids_[labels]

        squared_distances = np.sum((X - assigned_centroids) ** 2, axis=1)

        return float(np.sum(squared_distances))

    # Check that the input is a valid numerical matrix
    @staticmethod
    def _validate(X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Expected a two-dimensional array.")

        if not np.isfinite(X).all():
            raise ValueError("Input contains missing or infinite values.")

        return X


# ---------------------------------------------------------
# 7. Searching for the best number of clusters
# ---------------------------------------------------------

# Test several values of K using training data only
# K=1 is excluded because silhouette score requires at least 2 clusters
k_values = range(2, 11)

inertia_values = []
silhouette_values = []
models = []

print("\nSearching for the best number of clusters:")

for k in k_values:
    # Train a separate K-means model for each value of K
    model = KMeans(k=k, max_iters=300, tol=1e-4, random_state=42)

    model.fit(X_train_scaled)

    # Inertia measures the sum of squared distances to cluster centroids
    inertia_values.append(model.inertia_)

    # Silhouette score measures how well samples fit their clusters
    silhouette = silhouette_score(X_train_scaled, model.labels_)

    silhouette_values.append(silhouette)
    models.append(model)

    print(
        f"K={k}: "
        f"Inertia={model.inertia_:.2f}, "
        f"Silhouette={silhouette:.4f}, "
        f"Iterations={model.n_iters_}"
    )


# Put the search results into a table
search_results = pd.DataFrame(
    {
        "Number of Clusters (K)": list(k_values),
        "Inertia": inertia_values,
        "Silhouette Score": silhouette_values,
    }
)

print("\nK-means model selection results:")
print(search_results.round(4).to_string(index=False))


# Select K with the highest silhouette score
best_index = int(np.argmax(silhouette_values))
best_k = list(k_values)[best_index]
best_model = models[best_index]

print("\nSelected number of clusters:", best_k)
print(
    "Best training silhouette score:",
    round(best_model_silhouette := silhouette_values[best_index], 4),
)


# Inertia plot - Elbow method

plt.figure(figsize=(9, 5))

plt.plot(list(k_values), inertia_values, marker="o", linewidth=2)

plt.title("K-means Elbow Method - Training Data")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squared Distances (Inertia)")
plt.xticks(list(k_values))
plt.tight_layout()
plt.show()


# Silhouette score plot

plt.figure(figsize=(9, 5))

plt.plot(list(k_values), silhouette_values, marker="o", linewidth=2)

plt.axvline(best_k, linestyle="--", label=f"Selected K = {best_k}")

plt.title("Silhouette Score for Different Numbers of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Average Silhouette Score")
plt.xticks(list(k_values))
plt.legend(title="Model Selection")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 8. Predictions and cluster analysis
# ---------------------------------------------------------

# Use the selected model to assign test samples to clusters
# The model was trained only on the training data
test_labels = best_model.predict(X_test_scaled)

# Create a table containing the actual quality and predicted cluster
cluster_predictions = pd.DataFrame(
    {
        "Actual Wine Quality": y_quality_test.to_numpy(),
        "Predicted Cluster": test_labels,
    },
    index=X_test.index,
)

print("\nFirst 10 test predictions:")
print(cluster_predictions.head(10).to_string())

# Count the number of test wines in each cluster
cluster_counts = cluster_predictions["Predicted Cluster"].value_counts().sort_index()

cluster_distribution = pd.DataFrame(
    {
        "Cluster": cluster_counts.index,
        "Number of Wines": cluster_counts.values,
        "Percentage": (cluster_counts.values / len(X_test) * 100).round(2),
    }
)

print("\nTest cluster distribution:")
print(cluster_distribution.to_string(index=False))


# Add the cluster assignments to the test measurements
test_analysis = X_test.copy()
test_analysis["Cluster"] = test_labels
test_analysis["Quality"] = y_quality_test.to_numpy()

# Calculate the average feature values and quality score in each cluster
cluster_summary = test_analysis.groupby("Cluster").mean()

print("\nAverage measurements and quality score by cluster:")
print(cluster_summary.round(2).to_string())


# Visualize clusters using alcohol and volatile acidity

# The clustering model uses all 11 features.
# These two features are selected only to display the clusters in 2D.
alcohol_index = list(X.columns).index("alcohol")
acidity_index = list(X.columns).index("volatile acidity")

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_test_scaled[:, alcohol_index],
    X_test_scaled[:, acidity_index],
    c=test_labels,
    cmap="viridis",
    alpha=0.65,
)

# Show the corresponding centroid positions
plt.scatter(
    best_model.centroids_[:, alcohol_index],
    best_model.centroids_[:, acidity_index],
    marker="X",
    s=220,
    color="red",
    edgecolor="black",
    label="Cluster Centroids",
)

plt.title("K-means Clusters - Test Wine Samples")
plt.xlabel("Standardized Alcohol Measurement")
plt.ylabel("Standardized Volatile Acidity")
plt.legend(title="Cluster Information")

colorbar = plt.colorbar(scatter)
colorbar.set_label("Assigned Cluster")

plt.tight_layout()
plt.show()


# Compare average wine quality across the clusters

quality_by_cluster = test_analysis.groupby("Cluster")["Quality"].mean().reset_index()

plt.figure(figsize=(9, 5))

sns.barplot(data=quality_by_cluster, x="Cluster", y="Quality", color="steelblue")

plt.title("Average Wine Quality Within Each Test Cluster")
plt.xlabel("K-means Cluster")
plt.ylabel("Average Wine Quality Score")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 9. Evaluation and summary
# ---------------------------------------------------------

# Evaluate the cluster assignments on the unseen test samples
# Silhouette score considers both within-cluster cohesion
# and separation from the other clusters
test_silhouette = silhouette_score(X_test_scaled, test_labels)

# Calculate test inertia using the centroids learned from training data
test_centroids = best_model.centroids_[test_labels]

test_inertia = np.sum((X_test_scaled - test_centroids) ** 2)

evaluation = pd.DataFrame(
    {
        "Evaluation Metric": [
            "Training Inertia",
            "Training Silhouette Score",
            "Test Inertia",
            "Test Silhouette Score",
        ],
        "Value": [
            best_model.inertia_,
            best_model_silhouette,
            test_inertia,
            test_silhouette,
        ],
    }
)

print("\nFinal clustering evaluation:")
print(evaluation.round(4).to_string(index=False))


# Plot final evaluation metrics

evaluation_plot = pd.DataFrame(
    {
        "Dataset": ["Training", "Testing"],
        "Silhouette Score": [best_model_silhouette, test_silhouette],
    }
)

plt.figure(figsize=(8, 5))

sns.barplot(data=evaluation_plot, x="Dataset", y="Silhouette Score", color="steelblue")

plt.title("K-means Clustering Performance")
plt.xlabel("Dataset")
plt.ylabel("Average Silhouette Score")
plt.ylim(-1, 1)

for i, score in enumerate(evaluation_plot["Silhouette Score"]):
    plt.text(i, score + 0.025, f"{score:.3f}", ha="center")

plt.tight_layout()
plt.show()


# Final summary

print("\nFinal Summary:")
print("Dataset: Wine Quality (Red Wine)")
print("Number of input features:", X.shape[1])
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Selected number of clusters:", best_k)
print("Number of iterations:", best_model.n_iters_)
print("Training silhouette score:", round(best_model_silhouette, 4))
print("Test silhouette score:", round(test_silhouette, 4))
print("Test inertia:", round(test_inertia, 2))

print("\nAverage wine quality by cluster:")
print(quality_by_cluster.round(2).to_string(index=False))
