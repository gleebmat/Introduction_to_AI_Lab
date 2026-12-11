# Student: Gleb Matyushev
# Student ID: 12552707
# Group: Whales (Gleb Matyushev, Arshia Najmaei, Husein Aliyev, and Mykyta Kulakov)
# Dataset: HTRU2 (Pulsar Candidates)
# Algorithm: Multilayer Perceptron (MLP), implemented in PyTorch

# Every candidate signal is described by 8 statistics of its pulse profile
# and its DM-SNR curve. The task is to decide whether it is a real pulsar (1)
# or radio frequency interference / noise (0).
# Only about 9% of the candidates are pulsars, so I used F1-score of the
# pulsar class to select the model. Accuracy alone would be misleading:
# a model that always predicts "noise" already reaches about 91%.


# ---------------------------------------------------------
# Setup: Imports
# ---------------------------------------------------------

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

sns.set_theme(style="whitegrid")

# Fix the random seeds so every run gives the same results
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Use a GPU if one is available, otherwise the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)


# ---------------------------------------------------------
# 4.1 Load Dataset
# ---------------------------------------------------------

# Look for the dataset in the current folder or its project subfolder
data_path = Path.cwd() / "data" / "HTRU_2.csv"

if not data_path.is_file():
    data_path = Path.cwd() / "04_HTRU2_Pulsar_MLP" / "data" / "HTRU_2.csv"

if not data_path.is_file():
    raise FileNotFoundError(f"Dataset not found: {data_path}")

# The CSV has no header, so we assign the column names from the dataset description
column_names = [
    "Profile Mean",
    "Profile Std",
    "Profile Kurtosis",
    "Profile Skewness",
    "DM-SNR Mean",
    "DM-SNR Std",
    "DM-SNR Kurtosis",
    "DM-SNR Skewness",
    "Class",
]

df = pd.read_csv(data_path, header=None, names=column_names)

print("\nDataset shape (rows, columns):", df.shape)

print("\nFirst 5 rows:")
print(df.head().to_string(index=False))


# ---------------------------------------------------------
# 4.2 Preprocessing
# ---------------------------------------------------------

# X contains the 8 input features
# y contains the correct labels: 0 = noise / RFI, 1 = pulsar
X = df.drop(columns="Class")
y = df["Class"]

print("\nDataset information:")
print("Candidates:", len(df))
print("Input features:", X.shape[1])
print("Missing values:", X.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("The dataset contains missing or infinite values.")

# Count candidates in both classes
class_distribution = y.value_counts().sort_index()

class_summary = pd.DataFrame(
    {
        "Class": ["Noise / RFI (0)", "Pulsar (1)"],
        "Candidates": class_distribution.values,
        "Percentage": (class_distribution.values / len(df) * 100).round(2),
    }
)

print("\nClass distribution:")
print(class_summary.to_string(index=False))

print("\nDescriptive statistics of the input features:")
print(X.describe().round(2).to_string())

# The features have very different ranges (e.g. Profile Mean ~ 100,
# Profile Skewness ~ 0 to 70). Neural networks train much better when
# all inputs have a similar scale, so StandardScaler is applied later,
# after the split, using training data only.
scaler = StandardScaler()


# ---------------------------------------------------------
# 4.3 Exploratory Data Plots
# ---------------------------------------------------------

# Class distribution

plt.figure(figsize=(8, 5))

sns.countplot(x=y.map({0: "Noise / RFI", 1: "Pulsar"}), color="steelblue")

plt.title("Distribution of Pulsar Candidates")
plt.xlabel("Candidate Class")
plt.ylabel("Number of Candidates")
plt.tight_layout()
plt.show()


# Feature distributions for both classes

fig, axes = plt.subplots(2, 4, figsize=(18, 8))

for ax, feature in zip(axes.flat, X.columns):
    sns.histplot(
        data=df,
        x=feature,
        hue=df["Class"].map({0: "Noise / RFI", 1: "Pulsar"}),
        bins=40,
        stat="density",
        common_norm=False,
        element="step",
        ax=ax,
    )
    ax.set_title(f"Distribution of {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")
    ax.get_legend().set_title("Class")

plt.suptitle("Feature Distributions of Pulsars and Noise", fontsize=15, y=1.02)
plt.tight_layout()
plt.show()


# Correlations between the features

plt.figure(figsize=(10, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    cbar_kws={"label": "Pearson Correlation"},
)

plt.title("Correlation Between HTRU2 Features and Class")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# The two most informative profile features

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Profile Kurtosis",
    y="Profile Mean",
    hue=df["Class"].map({0: "Noise / RFI", 1: "Pulsar"}),
    alpha=0.4,
    s=12,
)

plt.title("Profile Kurtosis vs Profile Mean")
plt.xlabel("Excess Kurtosis of the Integrated Profile")
plt.ylabel("Mean of the Integrated Profile")
plt.legend(title="Class")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 4.4 Dataset Splitting
# ---------------------------------------------------------

# 80% training, 20% testing. stratify keeps the 91/9 class ratio in both parts.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

# A further 20% of the training data is held out as a validation set.
# It is used to choose the hyperparameters and for early stopping,
# so the test set stays completely unseen until the final evaluation.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=SEED
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# Fit the scaler only on training data, then apply it to all three sets
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nTraining feature means after scaling:")
print(pd.Series(X_train_scaled.mean(axis=0), index=X.columns).round(3).to_string())


# Convert the data to PyTorch tensors
def to_tensors(features, labels):
    features = torch.tensor(np.asarray(features), dtype=torch.float32)
    labels = torch.tensor(np.asarray(labels), dtype=torch.float32).unsqueeze(1)
    return features, labels


X_train_t, y_train_t = to_tensors(X_train_scaled, y_train)
X_val_t, y_val_t = to_tensors(X_val_scaled, y_val)
X_test_t, y_test_t = to_tensors(X_test_scaled, y_test)


# ---------------------------------------------------------
# 4.5 Model Training: MLP Definition
# ---------------------------------------------------------


class MLP(nn.Module):
    # hidden_sizes is a list with the number of neurons in each hidden layer.
    # Each hidden layer is: Linear -> ReLU -> Dropout.
    # The output layer has 1 neuron that returns a logit (a raw score);
    # the sigmoid turns it into the probability of being a pulsar.

    def __init__(self, n_inputs, hidden_sizes, dropout=0.2):
        super().__init__()

        layers = []
        previous_size = n_inputs

        for size in hidden_sizes:
            layers.append(nn.Linear(previous_size, size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            previous_size = size

        layers.append(nn.Linear(previous_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Return predicted pulsar probabilities for a tensor of samples
@torch.no_grad()
def predict_proba(model, features):
    model.eval()
    logits = model(features.to(device))
    return torch.sigmoid(logits).cpu().numpy().ravel()


# Train one MLP and keep the weights from the epoch with the best validation F1
def train_mlp(hidden_sizes, learning_rate, max_epochs=100, patience=10, batch_size=128):
    torch.manual_seed(SEED)

    model = MLP(X_train_t.shape[1], hidden_sizes).to(device)

    # Pulsars are rare, so their errors get a larger weight in the loss.
    # pos_weight = (number of negatives) / (number of positives) ~ 10
    pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()], dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1 = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        # Training: forward pass, loss, backpropagation, weight update
        model.train()
        running_loss = 0.0

        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            loss = loss_function(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(batch_X)

        train_loss = running_loss / len(loader.dataset)

        # Validation: measure loss and F1 on data the model did not train on
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t.to(device))
            val_loss = loss_function(val_logits, y_val_t.to(device)).item()

        val_pred = (torch.sigmoid(val_logits).cpu().numpy().ravel() >= 0.5).astype(int)
        val_f1 = f1_score(y_val, val_pred)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        # Early stopping: remember the best weights and stop
        # when validation F1 has not improved for `patience` epochs
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)

    return model, history, best_f1, best_epoch


# ---------------------------------------------------------
# 4.5 Model Training: Hyperparameter Search
# ---------------------------------------------------------

# Compare several network shapes and learning rates.
# Each configuration is trained on the training set and judged on the validation set.
hidden_layer_options = [[16], [32, 16], [64, 32], [64, 32, 16]]
learning_rate_options = [0.001, 0.005]

search_rows = []
trained = {}

print("\nSearching for the best MLP configuration:")

for hidden_sizes in hidden_layer_options:
    for learning_rate in learning_rate_options:
        model, history, val_f1, best_epoch = train_mlp(hidden_sizes, learning_rate)

        name = f"{hidden_sizes} lr={learning_rate}"
        trained[name] = (model, history, best_epoch)

        search_rows.append(
            {
                "Hidden Layers": str(hidden_sizes),
                "Learning Rate": learning_rate,
                "Best Epoch": best_epoch,
                "Epochs Run": len(history["val_f1"]),
                "Validation F1": val_f1,
            }
        )

        print(f"{name:<24} best epoch={best_epoch:>3}  validation F1={val_f1:.4f}")

search_results = pd.DataFrame(search_rows).sort_values("Validation F1", ascending=False)

print("\nMLP model selection results:")
print(search_results.round(4).to_string(index=False))

best_row = search_results.iloc[0]
best_name = f"{best_row['Hidden Layers']} lr={best_row['Learning Rate']}"
best_model, best_history, best_epoch = trained[best_name]

print("\nSelected configuration:", best_name)
print("Number of trainable parameters:", sum(p.numel() for p in best_model.parameters()))
print(best_model)


# Validation F1 of all configurations

plt.figure(figsize=(10, 5))

sns.barplot(
    data=search_results,
    x="Hidden Layers",
    y="Validation F1",
    hue="Learning Rate",
    palette="Blues",
)

plt.title("MLP Hyperparameter Search - Validation F1 (Pulsar Class)")
plt.xlabel("Hidden Layer Sizes")
plt.ylabel("Validation F1-score")
plt.ylim(0.7, 0.95)
plt.legend(title="Learning Rate")
plt.tight_layout()
plt.show()


# Learning curves of the selected model

epochs = range(1, len(best_history["train_loss"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs, best_history["train_loss"], label="Training Loss")
axes[0].plot(epochs, best_history["val_loss"], label="Validation Loss")
axes[0].axvline(best_epoch, linestyle="--", color="gray", label=f"Best Epoch = {best_epoch}")
axes[0].set_title("Weighted Binary Cross-Entropy Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(epochs, best_history["val_f1"], color="green", label="Validation F1")
axes[1].axvline(best_epoch, linestyle="--", color="gray", label=f"Best Epoch = {best_epoch}")
axes[1].set_title("Validation F1-score (Pulsar Class)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("F1-score")
axes[1].legend()

plt.suptitle(f"Learning Curves of the Selected MLP {best_name}", fontsize=14)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 4.6 Prediction
# ---------------------------------------------------------

# The selected model has never seen the test samples
test_probabilities = predict_proba(best_model, X_test_t)
y_pred = (test_probabilities >= 0.5).astype(int)

prediction_table = pd.DataFrame(
    {
        "Actual Class": y_test.to_numpy(),
        "Predicted Class": y_pred,
        "Pulsar Probability": test_probabilities.round(4),
    },
    index=X_test.index,
)

print("\nFirst 10 test predictions:")
print(prediction_table.head(10).to_string())

# Majority-class baseline: always predicts "noise"
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_scaled, y_train)
baseline_pred = baseline.predict(X_test_scaled)


# ---------------------------------------------------------
# 4.7 Results & Evaluation
# ---------------------------------------------------------


def evaluate(name, y_true, predictions):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions),
        "F1-score": f1_score(y_true, predictions),
    }


evaluation = pd.DataFrame(
    [
        evaluate("Majority Baseline", y_test, baseline_pred),
        evaluate("MLP", y_test, y_pred),
    ]
)

test_auc = roc_auc_score(y_test, test_probabilities)

print("\nTest set evaluation (pulsar = positive class):")
print(evaluation.round(4).to_string(index=False))
print("\nMLP ROC AUC:", round(test_auc, 4))

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Noise / RFI", "Pulsar"], digits=4))


# Confusion matrix

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Noise / RFI", "Pulsar"],
    cmap="Blues",
    values_format="d",
    ax=ax,
)

ax.set_title("MLP Confusion Matrix - Test Set")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
plt.grid(False)
plt.tight_layout()
plt.show()


# ROC curve

fig, ax = plt.subplots(figsize=(7, 6))

RocCurveDisplay.from_predictions(y_test, test_probabilities, name="MLP", ax=ax)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")

ax.set_title("ROC Curve - Test Set")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.legend()
plt.tight_layout()
plt.show()


# Compare the MLP with the baseline

evaluation_long = evaluation.melt(id_vars="Model", var_name="Metric", value_name="Score")

plt.figure(figsize=(10, 5))

sns.barplot(data=evaluation_long, x="Metric", y="Score", hue="Model", palette="Blues")

plt.title("MLP vs Majority-Class Baseline - Test Set")
plt.xlabel("Evaluation Metric")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.legend(title="Model")
plt.tight_layout()
plt.show()


# Final summary

mlp_scores = evaluation.set_index("Model").loc["MLP"]

print("\nFinal Summary:")
print("Dataset: HTRU2 Pulsar Candidates")
print("Number of input features:", X.shape[1])
print("Training / validation / testing samples:", len(X_train), "/", len(X_val), "/", len(X_test))
print("Selected architecture (hidden layers):", best_row["Hidden Layers"])
print("Selected learning rate:", best_row["Learning Rate"])
print("Best epoch:", best_epoch)
print("Test accuracy:", round(mlp_scores["Accuracy"], 4))
print("Test precision:", round(mlp_scores["Precision"], 4))
print("Test recall:", round(mlp_scores["Recall"], 4))
print("Test F1-score:", round(mlp_scores["F1-score"], 4))
print("Test ROC AUC:", round(test_auc, 4))
