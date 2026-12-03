# Labwork 3 - Classification I

K-Nearest Neighbours (KNN) and Support Vector Machines (SVM) on two labelled datasets.

| Dataset | Classes | Source |
|---|---|---|
| Breast Cancer Wisconsin (Diagnostic): 569 tumours, 30 features | 2 (malignant, benign) | [UCI 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |
| Wine: 178 wines, 13 chemical features | 3 grape cultivars | [UCI 109](https://archive.ics.uci.edu/dataset/109/wine) |

## What the code does

**Part 1, KNN:** baseline test error, effect of k (1 to 30), standardisation and min-max scaling,
PCA and SVD before KNN, choosing k with 5-fold and 10-fold cross-validation, and leave-one-out cross-validation.

**Part 2, SVM:** data visualisation and a linear-separability check, linear / polynomial / RBF / sigmoid kernels,
the polynomial kernel with and without the constant term used in the lecture slides (`coef0 = 0` and `coef0 = 1`),
a grid search over C and gamma, test-set evaluation (confusion matrix, precision, recall, F1, ROC and AUC),
and One-vs-One versus One-vs-Rest on the 3-class Wine data.

## Files

| File | Content |
|---|---|
| `TD3_Classification.py` | all the code |
| `data/` | both datasets as CSV |
| `figures/` | all figures used in the report |
| `results/`, `results_log.txt` | the numbers from the last run |

## How to run

```bash
python -m venv .venv
```

Activate it (Windows PowerShell: `.\.venv\Scripts\Activate.ps1`, macOS / Linux: `source .venv/bin/activate`), then:

```bash
pip install -r requirements.txt
```

```bash
python TD3_Classification.py
```

The script takes about 5 minutes, mostly for leave-one-out cross-validation. A fixed random seed (42)
is used, so the results are the same on every run.
