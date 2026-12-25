# Introduction to AI – Lab

My lab assignments for the *Introduction to AI* course (AAU Klagenfurt, 26W). Each lab takes a classic dataset through a
full workflow: data inspection, exploratory plots, preprocessing, a train/test split, model training,
prediction on held-out test data and evaluation with plots. Every lab uses a different dataset.

For the imbalanced datasets, models are selected by **F1-score on the minority class** rather than accuracy,
and compared against a majority-class baseline.

| Lab | Course day | Dataset | Algorithm | Task |
|---|---|---|---|---|
| [01 German Credit KNN](./01_German_Credit_KNN/) | Day 2 | [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (1,000 applicants) | k-Nearest Neighbors | Classify applicants as good or bad credit risk |
| [02 Pima Diabetes Decision Tree](./02_Pima_Diabetes_Decision_Tree/) | Day 3 | [Pima Indians Diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (768 patients) | Decision Tree | Predict whether a patient has diabetes |
| [03 Wine Quality K-means](./03_Wine_Quality_KMeans/) | Day 4 | [Wine Quality – red](https://archive.ics.uci.edu/dataset/186/wine+quality) (1,599 wines) | K-means (from scratch) | Cluster wines by their physicochemical properties |
| [04 HTRU2 Pulsar MLP](./04_HTRU2_Pulsar_MLP/) | Day 5 | [HTRU2](https://archive.ics.uci.edu/dataset/372/htru2) (17,898 candidates) | Multilayer Perceptron (PyTorch) | Separate real pulsars from radio noise |
| [05 Fashion-MNIST CNN](./05_Fashion_MNIST_CNN/) | Day 6 | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (70,000 images) | Convolutional Neural Network (PyTorch) | Classify 10 types of clothing |

## 01 – German Credit with KNN

- One-hot encoding for categorical features, standard scaling for numerical ones (KNN is distance-based)
- Grid search over the number of neighbors (3–31), uniform vs. distance weighting, Manhattan vs. Euclidean distance
- Evaluation: confusion matrix, precision, recall and F1 for the "bad credit" class

## 02 – Pima Diabetes with a Decision Tree

- Biologically impossible zeros (glucose, blood pressure, BMI, ...) are treated as missing and imputed with the training median
- No scaling, since trees split on thresholds
- Grid search over split criterion (gini/entropy), maximum depth and minimum samples per leaf
- Evaluation: confusion matrix, recall/precision/F1 for diabetes, feature importances and a plot of the top of the tree

## 03 – Wine Quality with K-means

- K-means implemented from scratch in NumPy, with K-means++ initialization
- Standard scaling fitted on the training split only; the quality score is kept out of clustering and used only for interpretation
- Number of clusters chosen with the elbow method and the silhouette score
- Evaluation: silhouette score and inertia on train and test data, cluster profiles and average quality per cluster

## 04 – HTRU2 Pulsars with an MLP

- Standard scaling; train / validation / test split, stratified to keep the 91 / 9 class ratio
- Class imbalance handled with a weighted loss (`BCEWithLogitsLoss` with `pos_weight`)
- Search over hidden layer sizes and learning rates, with early stopping on validation F1
- Evaluation: confusion matrix, ROC curve, precision/recall/F1 for pulsars versus a majority-class baseline

## 05 – Fashion-MNIST with a CNN

- Pixels scaled to 0–1 and standardized with training images only; 10% of the training images held out for validation
- Two convolutional blocks (Conv–BatchNorm–ReLU ×2, max pooling, dropout) followed by a small fully connected classifier
- Search over the number of filters and the learning rate, judged on the validation images
- Adam with a cosine learning-rate schedule; the weights from the epoch with the best validation accuracy are kept
- Evaluation: test accuracy and macro F1, confusion matrix, per-class accuracy and the most confident mistakes
- The dataset is downloaded automatically by `torchvision` into `05_Fashion_MNIST_CNN/data/` on the first run

## Run

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). Run each lab from inside its own folder:

```bash
uv sync
cd 04_HTRU2_Pulsar_MLP
uv run python main.py
```

Each lab is also available as a Jupyter notebook (`main.ipynb`) in its folder, with its outputs saved.
