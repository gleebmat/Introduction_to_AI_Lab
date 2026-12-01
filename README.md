# Introduction to AI – Lab

My lab assignments for the *Introduction to AI* course. Each lab takes a classic dataset through a full
scikit-learn workflow: data inspection, exploratory analysis, preprocessing inside a `Pipeline`,
hyperparameter search with `GridSearchCV` and stratified 5-fold cross-validation, and evaluation on a held-out test set.

Both datasets are imbalanced, so models are selected by **F1-score on the minority class** rather than accuracy,
and compared against a majority-class baseline.

| Lab | Dataset | Algorithm | Task |
|---|---|---|---|
| [01 German Credit KNN](./01_German_Credit_KNN/) | [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (1000 applicants) | k-Nearest Neighbors | Classify applicants as good or bad credit risk |
| [02 Pima Diabetes Decision Tree](./02_Pima_Diabetes_Decision_Tree/) | [Pima Indians Diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (768 patients) | Decision Tree | Predict whether a patient has diabetes |

## 01 – German Credit with KNN

- One-hot encoding for categorical features, standard scaling for numerical ones (KNN is distance-based)
- Grid search over the number of neighbors (3–31), uniform vs. distance weighting, Manhattan vs. Euclidean distance
- Evaluation: confusion matrix, precision, recall and F1 for the "bad credit" class

## 02 – Pima Diabetes with a Decision Tree

- Biologically impossible zeros (glucose, blood pressure, BMI, ...) are treated as missing and imputed with the training median
- No scaling, since trees split on thresholds
- Grid search over split criterion (gini/entropy), maximum depth and minimum samples per leaf
- Evaluation: confusion matrix, recall/precision/F1 for diabetes, feature importances and a plot of the top of the tree

## Run

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
uv run python 01_German_Credit_KNN/main.py
uv run python 02_Pima_Diabetes_Decision_Tree/main.py
```

Each lab is also available as a Jupyter notebook (`main.ipynb`) in its folder.
