# Student: Gleb Matyushev
# Student ID: 12552707
# Group: Whales (Gleb Matyushev, Arshia Najmaei, Husein Aliyev, and Mykyta Kulakov)
# Dataset: Fashion-MNIST
# Algorithm: CNN

# I used accuracy as the main metric because all 10 clothing classes
# have the same number of images. I also report the macro F1-score
# and the accuracy of each class to see which clothes get confused.

# I compared two network sizes and two learning rates,
# and used a validation set to choose the best CNN and training epoch.


# ---------------------------------------------------------
# 1. Imports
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
# 2. Load dataset
# ---------------------------------------------------------

# Look for the dataset in the current folder or its project subfolder
# torchvision downloads it automatically if it is missing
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
# 3. Data inspection and preprocessing setup
# ---------------------------------------------------------

# Count images in every class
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

# Check that every image has a label and that no image is completely empty
if len(X_train_full) != len(y_train_full) or len(X_test) != len(y_test):
    raise ValueError("The number of images and labels does not match.")

print("\nEmpty training images:", int((X_train_full.max(axis=(1, 2)) == 0).sum()))
print("Empty test images:", int((X_test.max(axis=(1, 2)) == 0).sum()))


# Neural networks train better when the inputs are small and centered.
# Pixels are scaled from 0-255 to 0-1 and then standardized.
# The mean and standard deviation are calculated later,
# after the split, using training images only.
# Conv2d also expects a channel dimension: (N, 28, 28) -> (N, 1, 28, 28)
def preprocess(images, mean, std):
    scaled = (images.astype(np.float32) / 255.0 - mean) / std
    return torch.tensor(scaled, dtype=torch.float32).unsqueeze(1)


# ---------------------------------------------------------
# 4. Exploratory data analysis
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

plt.suptitle("Average Training Image of Each Class", fontsize=14)
plt.tight_layout()
plt.show()


# Pixel intensity distribution

plt.figure(figsize=(9, 5))

plt.hist(X_train_full[:5000].ravel(), bins=50, color="steelblue", edgecolor="black")

plt.yscale("log")
plt.title("Pixel Intensity Distribution (5,000 Training Images)")
plt.xlabel("Pixel Intensity (0 = Background, 255 = Brightest)")
plt.ylabel("Number of Pixels (log scale)")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 5. Train/validation/test split and scaling
# ---------------------------------------------------------

# The dataset already comes with 60,000 training and 10,000 test images.
# 10% of the training images are held out as a validation set.
# It is used to choose the hyperparameters and the best epoch,
# so the test set stays completely unseen until the final evaluation.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.1, stratify=y_train_full, random_state=SEED
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# Calculate the scaling parameters only on training images,
# then apply them to all three sets
pixel_mean = float((X_train / 255.0).mean())
pixel_std = float((X_train / 255.0).std())

print("\nTraining pixel mean (0-1 scale):", round(pixel_mean, 4))
print("Training pixel standard deviation (0-1 scale):", round(pixel_std, 4))

X_train_t = preprocess(X_train, pixel_mean, pixel_std)
X_val_t = preprocess(X_val, pixel_mean, pixel_std)
X_test_t = preprocess(X_test, pixel_mean, pixel_std)

y_train_t = torch.tensor(y_train, dtype=torch.long)
y_val_t = torch.tensor(y_val, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)

print("Input tensor shape:", tuple(X_train_t.shape))

# Validation and test images are loaded in larger batches without shuffling
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=500)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=500)


# ---------------------------------------------------------
# 6. CNN model definition
# ---------------------------------------------------------


class FashionCNN(nn.Module):
    # filters contains the number of feature maps in the two convolutional blocks.
    # Each block is: (Conv 3x3 -> BatchNorm -> ReLU) x 2 -> MaxPool 2x2 -> Dropout.
    # MaxPool halves the image size: 28x28 -> 14x14 -> 7x7.
    # The classifier flattens the last feature maps and returns
    # 10 logits (raw scores), one for every clothing class.

    def __init__(self, filters, n_classes=10):
        super().__init__()

        layers = []
        in_channels = 1

        for out_channels in filters:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
            ]
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# CrossEntropyLoss combines softmax and negative log-likelihood
loss_function = nn.CrossEntropyLoss()


# Return the average loss and the class probabilities for all images in a loader
@torch.no_grad()
def evaluate_model(model, loader):
    model.eval()
    total_loss = 0.0
    probabilities = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_function(logits, labels).item() * len(images)
        probabilities.append(torch.softmax(logits, dim=1).cpu())

    return total_loss / len(loader.dataset), torch.cat(probabilities).numpy()


# Train one CNN and keep the weights from the epoch with the best validation accuracy
def train_cnn(filters, learning_rate, images, labels, epochs, batch_size=128, verbose=False):
    torch.manual_seed(SEED)

    model = FashionCNN(filters).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Slowly reduce the learning rate to almost zero for finer steps near the end
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_correct = 0

        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            # Forward pass, loss, backpropagation, weight update
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = loss_function(logits, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(batch_X)
            n_correct += (logits.argmax(dim=1) == batch_y).sum().item()

        scheduler.step()

        # Validation: measure loss and accuracy on images the model did not train on
        val_loss, val_probabilities = evaluate_model(model, val_loader)
        val_acc = accuracy_score(y_val, val_probabilities.argmax(axis=1))

        history["train_loss"].append(running_loss / len(loader.dataset))
        history["train_acc"].append(n_correct / len(loader.dataset))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose:
            print(
                f"Epoch {epoch:>2}/{epochs}: "
                f"train loss={history['train_loss'][-1]:.4f}, "
                f"train acc={history['train_acc'][-1]:.4f}, "
                f"val loss={val_loss:.4f}, val acc={val_acc:.4f}"
            )

    model.load_state_dict(best_state)

    return model, history, best_acc, best_epoch


# ---------------------------------------------------------
# 7. CNN training and hyperparameter search
# ---------------------------------------------------------

# Compare two network sizes and two learning rates.
# To save time, the search uses a smaller stratified part of the training images
# and only a few epochs. Every configuration is judged on the validation set.
filter_options = [(16, 32), (32, 64)]
learning_rate_options = [0.001, 0.003]

SEARCH_SAMPLES = 12000
SEARCH_EPOCHS = 5
FINAL_EPOCHS = 12

search_idx, _ = train_test_split(
    np.arange(len(y_train)), train_size=SEARCH_SAMPLES, stratify=y_train, random_state=SEED
)

search_rows = []

print("\nSearching for the best CNN configuration:")

for filters in filter_options:
    for learning_rate in learning_rate_options:
        candidate, _, val_acc, _ = train_cnn(
            filters, learning_rate, X_train_t[search_idx], y_train_t[search_idx], SEARCH_EPOCHS
        )

        search_rows.append(
            {
                "Filters": str(filters),
                "Learning Rate": learning_rate,
                "Parameters": sum(p.numel() for p in candidate.parameters()),
                "Validation Accuracy": val_acc,
            }
        )

        print(f"filters={filters}, lr={learning_rate}: validation accuracy={val_acc:.4f}")

search_results = pd.DataFrame(search_rows)

print("\nCNN model selection results:")
print(
    search_results.sort_values("Validation Accuracy", ascending=False)
    .round(4)
    .to_string(index=False)
)

# Select the configuration with the highest validation accuracy
best_index = int(search_results["Validation Accuracy"].idxmax())
best_filters, best_learning_rate = [
    (filters, rate) for filters in filter_options for rate in learning_rate_options
][best_index]

print("\nSelected filters:", best_filters)
print("Selected learning rate:", best_learning_rate)


# Validation accuracy of all configurations

plt.figure(figsize=(9, 5))

ax = sns.barplot(
    data=search_results,
    x="Filters",
    y="Validation Accuracy",
    hue="Learning Rate",
    palette=["lightsteelblue", "steelblue"],
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.title("CNN Hyperparameter Search - Validation Accuracy")
plt.xlabel("Number of Filters (Block 1, Block 2)")
plt.ylabel("Validation Accuracy")
plt.ylim(0, 1.05)
plt.legend(title="Learning Rate", loc="lower right")
plt.tight_layout()
plt.show()


# Train the selected CNN on all training images

print("\nTraining the selected CNN on all training images:")
start_time = time.time()

best_model, history, best_val_acc, best_epoch = train_cnn(
    best_filters, best_learning_rate, X_train_t, y_train_t, FINAL_EPOCHS, verbose=True
)

n_parameters = sum(p.numel() for p in best_model.parameters())

print(f"\nTraining time: {(time.time() - start_time) / 60:.1f} minutes")
print("Best epoch:", best_epoch)
print("Best validation accuracy:", round(best_val_acc, 4))
print("Number of trainable parameters:", n_parameters)
print(best_model)


# Learning curves

# Training accuracy is measured with dropout switched on,
# so it can be lower than validation accuracy.

epochs = range(1, FINAL_EPOCHS + 1)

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

plt.suptitle("Learning Curves of the Selected CNN", fontsize=14)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 8. Predictions on the test set
# ---------------------------------------------------------

# The selected model has never seen the test images.
# The predicted class is the one with the highest probability.
test_loss, test_probabilities = evaluate_model(best_model, test_loader)
y_pred = test_probabilities.argmax(axis=1)
confidence = test_probabilities.max(axis=1)

prediction_table = pd.DataFrame(
    {
        "Actual Class": [class_names[i] for i in y_test[:10]],
        "Predicted Class": [class_names[i] for i in y_pred[:10]],
        "Probability": confidence[:10].round(4),
    }
)

print("\nFirst 10 test predictions:")
print(prediction_table.to_string())


# Show test images with their predicted and actual class
def plot_predictions(indices, title):
    fig, axes = plt.subplots(2, 6, figsize=(15, 6.5))

    for ax, index in zip(axes.flat, indices):
        is_correct = y_pred[index] == y_test[index]
        ax.imshow(X_test[index], cmap="gray_r")
        ax.set_title(
            f"Predicted: {class_names[y_pred[index]]} ({confidence[index]:.0%})\n"
            f"Actual: {class_names[y_test[index]]}",
            color="green" if is_correct else "red",
            fontsize=10,
        )
        ax.axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


# First test images (green = correct, red = wrong)
plot_predictions(range(12), "CNN Predictions for the First 12 Test Images")

# Mistakes with the highest predicted probability
wrong_idx = np.where(y_pred != y_test)[0]
most_confident_mistakes = wrong_idx[np.argsort(-confidence[wrong_idx])][:12]

plot_predictions(most_confident_mistakes, "Most Confident Mistakes of the CNN on the Test Set")


# ---------------------------------------------------------
# 9. Evaluation and summary
# ---------------------------------------------------------

test_accuracy = accuracy_score(y_test, y_pred)
test_macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\nTest set evaluation:")
print("Test loss:", round(test_loss, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Test macro F1-score:", round(test_macro_f1, 4))

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=class_names, digits=4))


# Confusion matrix

fig, ax = plt.subplots(figsize=(11, 9))

ConfusionMatrixDisplay.from_predictions(
    y_test,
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
ax.grid(False)
plt.tight_layout()
plt.show()


# Accuracy for each class

per_class = pd.DataFrame(
    {
        "Class": class_names,
        "Accuracy": [
            accuracy_score(y_test[y_test == label], y_pred[y_test == label]) for label in range(10)
        ],
    }
).sort_values("Accuracy")

print("\nTest accuracy per class:")
print(per_class.round(4).to_string(index=False))

plt.figure(figsize=(10, 5))

ax = sns.barplot(data=per_class, x="Accuracy", y="Class", color="steelblue")
ax.bar_label(ax.containers[0], fmt="%.3f", label_type="center", color="white")

plt.axvline(test_accuracy, linestyle="--", color="red")
plt.title(f"CNN Test Accuracy per Clothing Class (Red Line: Overall = {test_accuracy:.3f})")
plt.xlabel("Accuracy")
plt.ylabel("Clothing Class")
plt.xlim(0, 1.0)
plt.tight_layout()
plt.show()


# Most frequent confusions between classes

confusions = pd.crosstab(
    pd.Series(y_test, name="Actual"), pd.Series(y_pred, name="Predicted")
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
print("Training / validation / testing images:", len(X_train), "/", len(X_val), "/", len(X_test))
print("Selected filters:", best_filters)
print("Selected learning rate:", best_learning_rate)
print("Trainable parameters:", n_parameters)
print("Best epoch:", best_epoch, "of", FINAL_EPOCHS)
print("Best validation accuracy:", round(best_val_acc, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Test macro F1-score:", round(test_macro_f1, 4))
print("Hardest class:", per_class.iloc[0]["Class"], f"({per_class.iloc[0]['Accuracy']:.3f})")
print("Easiest class:", per_class.iloc[-1]["Class"], f"({per_class.iloc[-1]['Accuracy']:.3f})")
