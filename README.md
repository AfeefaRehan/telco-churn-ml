# Telco Customer Churn — Supervised Machine Learning

An end-to-end supervised learning project on the **Telco Customer Churn** dataset (7,043 customers, 21 features). One cleaned dataset drives **two tasks** in a single workflow — **classification** and **regression** — each comparing two algorithms.

> Built and explained line-by-line in Python as part of a Machine Learning course.

---

## Problem

A telecom company wants to understand its customers. Using the same dataset, this project answers two questions:

| Task | Question | Target | Type |
|------|----------|--------|------|
| **Classification** | Will this customer leave? | `Churn` (Yes / No) | Categorical |
| **Regression** | What is their monthly charge? | `MonthlyCharges` | Continuous number |

---

## Workflow

1. **Load** the data (pandas)
2. **Clean** — drop `customerID`; fix 11 blank `TotalCharges` values (brand-new customers, `tenure = 0`) → 0
3. **Encode** — one-hot encode text columns into 0/1 features
4. **Split** — 80% train (5,634) / 20% test (1,409); test set stays unseen
5. **Scale** — `StandardScaler` puts all features on one range (important for KNN)
6. **Train & Evaluate** — two models per task, scored on the unseen test set

---

## Results

### Classification — Predicting Churn

| Metric | Logistic Regression | KNN (k=5) |
|--------|:-------------------:|:---------:|
| Accuracy | **0.807** | 0.747 |
| Precision | **0.658** | 0.525 |
| Recall | **0.567** | 0.500 |
| F1-Score | **0.609** | 0.512 |
| ROC-AUC | **0.842** | 0.772 |

**Winner: Logistic Regression** — better on every metric. After one-hot encoding there are ~30 features, and KNN's distance-based approach weakens in high dimensions (the *curse of dimensionality*), while Logistic Regression handles many features gracefully.

![ROC Curves](classification_roc.png)

### Regression — Predicting Monthly Charges

| Metric | Linear Regression | KNN Regressor |
|--------|:-----------------:|:-------------:|
| MAE | **0.79** | 3.46 |
| RMSE | **1.05** | 5.41 |
| R² | **0.999** | 0.968 |

**Winner: Linear Regression** — average error under $1 and R² ≈ 0.999. Monthly charges are essentially the sum of per-service fees, a genuinely linear relationship that Linear Regression models almost perfectly.

![Predicted vs Actual](regression_pred_vs_actual.png)

---

## Key Takeaway

On this dataset the **simpler linear models beat KNN in both tasks** — because the underlying patterns are linear, and KNN struggles once there are many features. The right model depends on the *shape of the data*, not on complexity.

---

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib`

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib
python main.py
```

The script prints both comparison tables and saves the two charts.

## Dataset

[Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it in the same folder as `main.py`.

---

*Author: Afeefa Rehan*
