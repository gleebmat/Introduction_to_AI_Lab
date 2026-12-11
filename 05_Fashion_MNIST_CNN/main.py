# Student: Gleb Matyushev
# Student ID: 12552707
# Group: Whales (Gleb Matyushev, Arshia Najmaei, Husein Aliyev, and Mykyta Kulakov)
# Dataset: Fashion-MNIST
# Algorithm: Convolutional Neural Network (CNN), implemented in PyTorch

# Fashion-MNIST contains 70,000 grayscale 28x28 images of 10 clothing types.
# A CNN learns small filters (edges, textures, shapes) that slide over the image,
# so it uses the 2D structure of the picture instead of treating every pixel
# as an independent feature. The classes are perfectly balanced,
# so accuracy is a fair main metric here; macro F1 is reported as well.


# ---------------------------------------------------------
# Setup: Imports
# ---------------------------------------------------------

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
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

# The data is stored in the data folder.
# torchvision downloads it automatically the first time if it is missing.
data_dir = Path.cwd() / "data"

if not (data_dir / "FashionMNIST").is_dir() and (Path.cwd() / "05_Fashion_MNIST_CNN").is_dir():
    data_dir = Path.cwd() / "05_Fashion_MNIST_CNN" / "data"

train_source = datasets.FashionMNIST(root=data_dir, train=True, download=True)
test_source = datasets.FashionMNIST(root=data_dir, train=False, download=True)

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Images are uint8 tensors with shape (N, 28, 28) and values 0-255
X_train_full = train_source.data.numpy()
y_train_full = train_source.targets.numpy()
X_test = test_source.data.numpy()
y_test = test_source.targets.numpy()

print("\nTraining images:", X_train_full.shape)
print("Testing images:", X_test.shape)
print("Pixel data type:", X_train_full.dtype)
print("Pixel value range:", X_train_full.min(), "-", X_train_full.max())


# ---------------------------------------------------------
# 4.2 Preprocessing
# ---------------------------------------------------------

class_counts = pd.Series(y_train_full).value_counts().sort_index()

class_summary = pd.DataFrame(
    {
        "Label": class_counts.index,
        "Class": class_names,
        "Training Images": class_counts.values,
        "Test Images": pd.Series(y_test).value_counts().sort_index().values,
    }
)

print("\nClass distribution:")
print(class_summary.to_string(index=False))

print("\nMissing or invalid values:", int(np.isnan(X_train_full.astype(float)).sum()))

# Preprocessing:
# 1) scale pixels from 0-255 to 0-1
# 2) standardize with the mean and standard deviation of the training images
# 3) add a channel dimension: (N, 28, 28) -> (N, 1, 28, 28), as Conv2d expects
pixel_mean = (X_train_full / 255.0).mean()
pixel_std = (X_train_full / 255.0).std()

print("\nTraining pixel mean (0-1 scale):", round(pixel_mean, 4))
print("Training pixel std (0-1 scale):", round(pixel_std, 4))


def preprocess(images):
    images = images.astype(np.float32) / 255.0
    images = (images - pixel_mean) / pixel_std
    return torch.tensor(images, dtype=torch.float32).unsqueeze(1)


# ---------------------------------------------------------
# 4.3 Exploratory Data Plots
# ---------------------------------------------------------

# Example images of every class

fig, axes = plt.subplots(10, 8, figsize=(10, 13))

for label in range(10):
    examples = np.where(y_train_full == label)[0][:8]
    for col, index in enumerate(examples):
        ax = axes[label, col]
        ax.imshow(X_train_full[index], cmap="gray_r")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(class_names[label], rotation=0, ha="right", va="center", fontsize=10)

plt.suptitle("Example Fashion-MNIST Training Images", fontsize=15)
plt.tight_layout()
plt.show()


# Class distribution

plt.figure(figsize=(10, 5))

sns.barplot(data=class_summary, x="Class", y="Training Images", color="steelblue")

plt.title("Number of Training Images per Clothing Class")
plt.xlabel("Clothing Class")
plt.ylabel("Number of Training Images")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()


# Average image of each class

fig, axes = plt.subplots(2, 5, figsize=(13, 6))

for label, ax in enumerate(axes.flat):
    ax.imshow(X_train_full[y_train_full == label].mean(axis=0), cmap="magma")
    ax.set_title(class_names[label])
    ax.axis("off")

plt.suptitle("Average Image of Each Class (brighter = more often ink)", fontsize=14)
plt.tight_layout()
plt.show()


# Pixel intensity distribution

plt.figure(figsize=(9, 5))

plt.hist(X_train_full[:5000].ravel(), bins=50, color="steelblue", edgecolor="black")

plt.yscale("log")
plt.title("Pixel Intensity Distribution (5,000 Training Images)")
plt.xlabel("Pixel Intensity (0 = background, 255 = full ink)")
plt.ylabel("Number of Pixels (log scale)")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 4.4 Dataset Splitting
# ---------------------------------------------------------

# The official split already gives 60,000 training and 10,000 test images.
# 10% of the training images are held out as a validation set
# to monitor training and choose the best epoch.
# The test set is used only once, for the final evaluation.
train_idx, val_idx = train_test_split(
    np.arange(len(y_train_full)), test_size=0.1, stratify=y_train_full, random_state=SEED
)

X_train_t = preprocess(X_train_full[train_idx])
y_train_t = torch.tensor(y_train_full[train_idx], dtype=torch.long)
X_val_t = preprocess(X_train_full[val_idx])
y_val_t = torch.tensor(y_train_full[val_idx], dtype=torch.long)
X_test_t = preprocess(X_test)
y_test_t = torch.tensor(y_test, dtype=torch.long)

print("\nTraining samples:", len(X_train_t))
print("Validation samples:", len(X_val_t))
print("Testing samples:", len(X_test_t))
print("Input tensor shape:", tuple(X_train_t.shape))

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=128,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=512)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=512)


# ---------------------------------------------------------
# 4.5 Model Training: CNN Definition
# ---------------------------------------------------------


class FashionCNN(nn.Module):
    # Two convolutional blocks extract image features:
    #   Conv(3x3) -> BatchNorm -> ReLU -> Conv(3x3) -> BatchNorm -> ReLU -> MaxPool(2x2) -> Dropout
    # Image size: 28x28 -> 14x14 after block 1 -> 7x7 after block 2.
    # The classifier then flattens the 64 feature maps of size 7x7
    # and maps them to 10 class scores (logits).

    def __init__(self, n_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1 input channel -> 32 feature maps
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            # Block 2: 32 -> 64 feature maps
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = FashionCNN().to(device)

print("\nCNN architecture:")
print(model)
print("Number of trainable parameters:", sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------
# 4.5 Model Training: Training Loop
# ---------------------------------------------------------

EPOCHS = 12

# CrossEntropyLoss combines softmax and negative log-likelihood for multi-class tasks
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Halve the learning rate every 4 epochs for finer steps near the end
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)


# Run the model on a data loader and return loss, true labels and predictions
@torch.no_grad()
def run_evaluation(loader):
    model.eval()
    total_loss = 0.0
    all_labels, all_predictions = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_function(logits, labels).item() * len(images)
        all_labels.append(labels.cpu())
        all_predictions.append(logits.argmax(dim=1).cpu())

    return (
        total_loss / len(loader.dataset),
        torch.cat(all_labels).numpy(),
        torch.cat(all_predictions).numpy(),
    )


history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0
best_state = None
best_epoch = 0

print("\nTraining the CNN:")
start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss, correct = 0.0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Forward pass, loss, backpropagation, weight update
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(images)
        correct += (logits.argmax(dim=1) == labels).sum().item()

    scheduler.step()

    train_loss = running_loss / len(train_loader.dataset)
    train_acc = correct / len(train_loader.dataset)

    val_loss, val_labels, val_predictions = run_evaluation(val_loader)
    val_acc = accuracy_score(val_labels, val_predictions)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    # Keep the weights of the epoch with the best validation accuracy
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    print(
        f"Epoch {epoch:>2}/{EPOCHS}: "
        f"train loss={train_loss:.4f}, train acc={train_acc:.4f}, "
        f"val loss={val_loss:.4f}, val acc={val_acc:.4f}"
    )

print(f"\nTraining time: {time.time() - start_time:.1f} seconds")
print("Best epoch:", best_epoch)
print("Best validation accuracy:", round(best_val_acc, 4))

model.load_state_dict(best_state)


# Learning curves

epochs = range(1, EPOCHS + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs, history["train_loss"], marker="o", label="Training Loss")
axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation Loss")
axes[0].axvline(best_epoch, linestyle="--", color="gray", label=f"Best Epoch = {best_epoch}")
axes[0].set_title("Cross-Entropy Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].set_xticks(list(epochs))
axes[0].legend()

axes[1].plot(epochs, history["train_acc"], marker="o", label="Training Accuracy")
axes[1].plot(epochs, history["val_acc"], marker="o", label="Validation Accuracy")
axes[1].axvline(best_epoch, linestyle="--", color="gray", label=f"Best Epoch = {best_epoch}")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_xticks(list(epochs))
axes[1].legend()

plt.suptitle("CNN Learning Curves", fontsize=14)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 4.6 Prediction
# ---------------------------------------------------------

test_loss, y_true, y_pred = run_evaluation(test_loader)

prediction_table = pd.DataFrame(
    {
        "Actual Class": [class_names[i] for i in y_true[:10]],
        "Predicted Class": [class_names[i] for i in y_pred[:10]],
    }
)

print("\nFirst 10 test predictions:")
print(prediction_table.to_string())


# Example test predictions (green = correct, red = wrong)

fig, axes = plt.subplots(3, 8, figsize=(16, 7))

for ax, index in zip(axes.flat, range(24)):
    ax.imshow(X_test[index], cmap="gray_r")
    correct = y_pred[index] == y_true[index]
    ax.set_title(
        f"Pred: {class_names[y_pred[index]]}\nTrue: {class_names[y_true[index]]}",
        color="green" if correct else "red",
        fontsize=9,
    )
    ax.axis("off")

plt.suptitle("CNN Predictions on Test Images", fontsize=14)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 4.7 Results & Evaluation
# ---------------------------------------------------------

test_accuracy = accuracy_score(y_true, y_pred)
test_macro_f1 = f1_score(y_true, y_pred, average="macro")

print("\nTest loss:", round(test_loss, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Test macro F1-score:", round(test_macro_f1, 4))

print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


# Confusion matrix

fig, ax = plt.subplots(figsize=(11, 9))

ConfusionMatrixDisplay.from_predictions(
    y_true,
    y_pred,
    display_labels=class_names,
    cmap="Blues",
    values_format="d",
    xticks_rotation=45,
    ax=ax,
)

ax.set_title("CNN Confusion Matrix - Test Set")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
plt.grid(False)
plt.tight_layout()
plt.show()


# Accuracy for each class

per_class = pd.DataFrame(
    {
        "Class": class_names,
        "Accuracy": [
            accuracy_score(y_true[y_true == label], y_pred[y_true == label]) for label in range(10)
        ],
    }
).sort_values("Accuracy")

print("\nTest accuracy per class:")
print(per_class.round(4).to_string(index=False))

plt.figure(figsize=(10, 5))

sns.barplot(data=per_class, x="Accuracy", y="Class", color="steelblue")

plt.axvline(test_accuracy, linestyle="--", color="red", label=f"Overall = {test_accuracy:.3f}")
plt.title("CNN Test Accuracy per Clothing Class")
plt.xlabel("Accuracy")
plt.ylabel("Clothing Class")
plt.xlim(0.5, 1.0)
plt.legend()
plt.tight_layout()
plt.show()


# Most frequent confusions between classes

confusions = pd.crosstab(
    pd.Series(y_true, name="Actual"), pd.Series(y_pred, name="Predicted")
).stack()
confusions = confusions[
    confusions.index.get_level_values(0) != confusions.index.get_level_values(1)
]
top_confusions = confusions.sort_values(ascending=False).head(5)

print("\nMost frequent mistakes (actual -> predicted):")
for (actual, predicted), count in top_confusions.items():
    print(f"{class_names[actual]:>12} -> {class_names[predicted]:<12} {count} images")


# Final summary

print("\nFinal Summary:")
print("Dataset: Fashion-MNIST")
print("Image size: 28 x 28 grayscale, 10 classes")
print("Training / validation / testing images:", len(X_train_t), "/", len(X_val_t), "/", len(X_test_t))
print("Trainable parameters:", sum(p.numel() for p in model.parameters()))
print("Epochs trained:", EPOCHS, "(best epoch:", str(best_epoch) + ")")
print("Best validation accuracy:", round(best_val_acc, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Test macro F1-score:", round(test_macro_f1, 4))
print("Hardest class:", per_class.iloc[0]["Class"], f"({per_class.iloc[0]['Accuracy']:.3f})")
print("Easiest class:", per_class.iloc[-1]["Class"], f"({per_class.iloc[-1]['Accuracy']:.3f})")
