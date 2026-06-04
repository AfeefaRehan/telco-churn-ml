# Import the pandas library, which lets us work with data tables (like Excel in code)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve




# Read our CSV file into a "DataFrame" called df (think of df as the whole table)
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Print the size of the table: (number of rows, number of columns)
print("Shape:", df.shape)

# Print the first 5 rows so we can see what the data looks like
print(df.head())

# 1) customerID is just a unique label (like a name tag). It has no pattern
#    that helps prediction, so we remove it.
df = df.drop(columns=["customerID"])

# 2) TotalCharges loaded as text because 11 rows are blank. Those 11 are
#    brand-new customers (tenure = 0) who were never billed.
#    - pd.to_numeric converts the column to numbers
#    - errors="coerce" turns any blank/bad value into NaN (missing)
#    - fillna(0) replaces those NaN with 0 (a never-billed customer paid 0)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Check our work: count missing values across the whole table. Should be 0.
print("Missing values left:", df.isna().sum().sum())


# ---------- CLASSIFICATION SETUP: predict Churn (Yes/No) ----------

# y = the TARGET (the answer we want to predict). Models need numbers,
#     so we convert "Yes" -> 1 and "No" -> 0.
y = (df["Churn"] == "Yes").astype(int)

# X = the FEATURES (all the inputs the model learns from = everything except Churn)
X = df.drop(columns=["Churn"])

# Models can't read words like "Female" or "Month-to-month". get_dummies turns
# each text column into 0/1 number columns (called one-hot encoding).
# drop_first=True avoids redundant columns (if not Male, it's Female - one is enough).
X = pd.get_dummies(X, drop_first=True)

print("Feature columns after encoding:", X.shape[1])

# ---------- SPLIT + SCALE ----------

# Split data: 80% to TRAIN (learn from), 20% to TEST (check on unseen data).
# stratify=y keeps the same Yes/No ratio in both halves (good for imbalanced data).
# random_state=42 makes the split the same every run (reproducible).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
# ---- Dekho: train aur test data mein kitne rows gaye ----
print("\nTotal rows:    ", len(X))
print("Train rows (80%):", len(X_train))
print("Test rows (20%): ", len(X_test))

# Train aur test ke customers alag-alag files mein save kar do, taake khol kar dekh sakein
X_train_df = pd.DataFrame(X_train, columns=X.columns)
X_test_df  = pd.DataFrame(X_test,  columns=X.columns)
X_train_df.to_csv("train_data.csv", index=False)
X_test_df.to_csv("test_data.csv", index=False)
print("Saved: train_data.csv aur test_data.csv (folder mein dekho)")
# Scaling: put every column on the same range (mean 0, std 1).
# This matters a lot for KNN (distance-based) and helps Logistic Regression too.
# We FIT on training data only, then APPLY to both -> test set stays "unseen".
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------- MODEL 1: LOGISTIC REGRESSION ----------

# Create the model. max_iter=1000 just gives it enough steps to settle.
logreg = LogisticRegression(max_iter=1000)

# Train it on the training data (this is where it "learns").
logreg.fit(X_train, y_train)

# Predict churn on the unseen test data.
logreg_pred = logreg.predict(X_test)

# Print the 5 metrics for this model.
print("\n--- Logistic Regression ---")
print("Accuracy: ", accuracy_score(y_test, logreg_pred))
print("Precision:", precision_score(y_test, logreg_pred))
print("Recall:   ", recall_score(y_test, logreg_pred))
print("F1-Score: ", f1_score(y_test, logreg_pred))
print("ROC-AUC:  ", roc_auc_score(y_test, logreg.predict_proba(X_test)[:, 1]))


# ---------- MODEL 2: K-NEAREST NEIGHBORS (KNN) ----------

# KNN predicts by looking at the 5 most similar customers (n_neighbors=5)
# and taking a majority vote of their churn labels.
knn = KNeighborsClassifier(n_neighbors=5)

# Train and predict (same pattern as before).
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# Print the same 5 metrics so we can compare directly with Logistic Regression.
print("\n--- KNN (k=5) ---")
print("Accuracy: ", accuracy_score(y_test, knn_pred))
print("Precision:", precision_score(y_test, knn_pred))
print("Recall:   ", recall_score(y_test, knn_pred))
print("F1-Score: ", f1_score(y_test, knn_pred))
print("ROC-AUC:  ", roc_auc_score(y_test, knn.predict_proba(X_test)[:, 1]))

# ============ REGRESSION TASK: predict MonthlyCharges (a number) ============

import numpy as np  # needed for the square root (RMSE)

# New target: MonthlyCharges (a continuous number, e.g. 70.70).
y_reg = df["MonthlyCharges"]

# New features: everything EXCEPT MonthlyCharges.
# We also drop TotalCharges, because TotalCharges = MonthlyCharges x tenure,
# so keeping it would let the model "cheat" (this is called data leakage).
X_reg = df.drop(columns=["MonthlyCharges", "TotalCharges"])
X_reg = pd.get_dummies(X_reg, drop_first=True)  # encode text columns again

# Split + scale (same idea as before; no stratify since target is a number).
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.20, random_state=42)

scaler_r = StandardScaler()
Xr_train = scaler_r.fit_transform(Xr_train)
Xr_test = scaler_r.transform(Xr_test)
# ---------- REGRESSION MODEL 1: LINEAR REGRESSION ----------

# Linear Regression fits a straight-line equation: it learns a weight for each
# feature and adds them up to predict the number.
linreg = LinearRegression()
linreg.fit(Xr_train, yr_train)
linreg_pred = linreg.predict(Xr_test)

print("\n--- Linear Regression ---")
print("MAE: ", mean_absolute_error(yr_test, linreg_pred))
print("MSE: ", mean_squared_error(yr_test, linreg_pred))
print("RMSE:", np.sqrt(mean_squared_error(yr_test, linreg_pred)))
print("R2:  ", r2_score(yr_test, linreg_pred))

# ---------- REGRESSION MODEL 2: KNN REGRESSOR ----------

# Same KNN idea, but instead of voting on a class, it AVERAGES the
# MonthlyCharges of the 5 most similar customers.
knn_reg = KNeighborsRegressor(n_neighbors=5)
knn_reg.fit(Xr_train, yr_train)
knn_reg_pred = knn_reg.predict(Xr_test)

print("\n--- KNN Regressor (k=5) ---")
print("MAE: ", mean_absolute_error(yr_test, knn_reg_pred))
print("MSE: ", mean_squared_error(yr_test, knn_reg_pred))
print("RMSE:", np.sqrt(mean_squared_error(yr_test, knn_reg_pred)))
print("R2:  ", r2_score(yr_test, knn_reg_pred))
# ============ GRAPH 1: ROC CURVES (classification) ============
# ROC curve dikhata hai model churners ko kitna achha rank karta hai.
# Curve jitna upar (top-left corner ke paas) = utna behtar model.

# Dono models ki "churn probability" nikaalo
logreg_proba = logreg.predict_proba(X_test)[:, 1]
knn_proba = knn.predict_proba(X_test)[:, 1]

# roc_curve har threshold par false-positive-rate aur true-positive-rate deta hai
fpr_lr, tpr_lr, _ = roc_curve(y_test, logreg_proba)
fpr_knn, tpr_knn, _ = roc_curve(y_test, knn_proba)

plt.figure(figsize=(6, 5))
plt.plot(fpr_lr, tpr_lr, label="Logistic Regression")
plt.plot(fpr_knn, tpr_knn, label="KNN (k=5)")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")  # diagonal = blind guessing
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Churn Classification")
plt.legend()
plt.tight_layout()
plt.savefig("classification_roc.png", dpi=120)  # file save for slides
plt.show()  # screen par window khol do


# ============ GRAPH 2: PREDICTED vs ACTUAL (regression) ============
# Har point: actual charge (x) vs model ka prediction (y).
# Points jitne red diagonal line ke paas = predictions utne sahi.

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# Left: Linear Regression
axes[0].scatter(yr_test, linreg_pred, alpha=0.3, s=10)
axes[0].plot([yr_test.min(), yr_test.max()],
             [yr_test.min(), yr_test.max()], "r--")  # perfect-prediction line
axes[0].set_xlabel("Actual MonthlyCharges")
axes[0].set_ylabel("Predicted MonthlyCharges")
axes[0].set_title("Linear Regression")

# Right: KNN Regressor
axes[1].scatter(yr_test, knn_reg_pred, alpha=0.3, s=10)
axes[1].plot([yr_test.min(), yr_test.max()],
             [yr_test.min(), yr_test.max()], "r--")
axes[1].set_xlabel("Actual MonthlyCharges")
axes[1].set_ylabel("Predicted MonthlyCharges")
axes[1].set_title("KNN Regressor (k=5)")

fig.suptitle("Predicted vs Actual - MonthlyCharges Regression")
plt.tight_layout()
plt.savefig("regression_pred_vs_actual.png", dpi=120)
plt.show()