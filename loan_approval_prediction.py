"""
=====================================================================================
Project P6: Loan Approval Prediction
AIML Internship Project | DMV CoreTech Pvt. Limited
=====================================================================================
An end-to-end Machine Learning classification pipeline that predicts whether a
loan application will be Approved or Rejected, based on applicant demographic,
financial, and credit-related attributes.

Pipeline stages:
    1. Synthetic dataset generation
    2. Exploratory Data Analysis (EDA)
    3. Data preprocessing (encoding, scaling, train-test split)
    4. Model training - 6 classification algorithms
    5. Hyperparameter tuning using GridSearchCV
    6. Model evaluation and comparison
    7. Visualization of results (9 charts)
    8. Export of final results and best model
=====================================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

import os
import json

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHART_DIR = os.path.join(BASE_DIR, "charts")
MODEL_DIR = os.path.join(BASE_DIR, "models")
for d in (DATA_DIR, CHART_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

# Consistent finance-themed color palette for all charts
PALETTE = ["#1E2761", "#0D9488", "#F59E0B", "#B85042", "#5EEAD4", "#64748B"]
sns.set_style("whitegrid")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#334155"

# =====================================================================================
# STAGE 1: SYNTHETIC DATASET GENERATION
# =====================================================================================
print("=" * 90)
print("STAGE 1: Generating synthetic Loan Approval dataset")
print("=" * 90)

N = 650  # number of records

gender = np.random.choice(["Male", "Female"], size=N, p=[0.58, 0.42])
married = np.random.choice(["Yes", "No"], size=N, p=[0.65, 0.35])
dependents = np.random.choice(["0", "1", "2", "3+"], size=N, p=[0.55, 0.20, 0.15, 0.10])
education = np.random.choice(["Graduate", "Not Graduate"], size=N, p=[0.72, 0.28])
self_employed = np.random.choice(["Yes", "No"], size=N, p=[0.18, 0.82])
property_area = np.random.choice(["Urban", "Semiurban", "Rural"], size=N, p=[0.38, 0.35, 0.27])

applicant_income = np.random.gamma(shape=5.5, scale=1100, size=N).round(0) + 1500
coapplicant_income = np.where(
    married == "Yes",
    np.random.gamma(shape=3.0, scale=700, size=N).round(0),
    0
)
loan_amount = (applicant_income + coapplicant_income) * np.random.uniform(2.5, 7.5, size=N)
loan_amount = loan_amount.round(-2)
loan_amount = np.clip(loan_amount, 15000, 700000)
loan_amount_term = np.random.choice([120, 180, 240, 300, 360], size=N, p=[0.08, 0.12, 0.15, 0.15, 0.50])

credit_history = np.random.choice([1, 0], size=N, p=[0.78, 0.22])
cibil_score = np.where(
    credit_history == 1,
    np.random.normal(750, 55, size=N),
    np.random.normal(560, 70, size=N)
).round(0)
cibil_score = np.clip(cibil_score, 300, 900)

existing_emi = np.random.gamma(shape=2.0, scale=1800, size=N).round(0)

# ---- Construct a latent "approval score" that realistically drives the target ----
income_total = applicant_income + coapplicant_income
monthly_installment = loan_amount / loan_amount_term
debt_to_income = monthly_installment / (income_total + 1)
emi_ratio = existing_emi / (income_total + 1)

latent_score = (
    -1.7
    + 2.6 * credit_history
    + 0.0032 * (cibil_score - 600)
    - 25.0 * debt_to_income
    - 4.5 * emi_ratio
    + 0.35 * (education == "Graduate").astype(int)
    + 0.20 * (property_area == "Semiurban").astype(int)
    - 0.15 * (self_employed == "Yes").astype(int)
    + 0.00015 * income_total
    + np.random.normal(0, 0.9, size=N)   # noise
)

approval_prob = 1 / (1 + np.exp(-latent_score))
loan_status = np.where(approval_prob > 0.5, "Y", "N")

df = pd.DataFrame({
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income.astype(int),
    "CoapplicantIncome": coapplicant_income.astype(int),
    "LoanAmount": loan_amount.astype(int),
    "Loan_Amount_Term": loan_amount_term,
    "Credit_History": credit_history,
    "Cibil_Score": cibil_score.astype(int),
    "Existing_EMI": existing_emi.astype(int),
    "Property_Area": property_area,
    "Loan_Status": loan_status
})

# Inject a small amount of realistic missing data, then impute (common in real datasets)
for col, frac in [("Self_Employed", 0.03), ("LoanAmount", 0.02), ("Credit_History", 0.02)]:
    idx = df.sample(frac=frac, random_state=RANDOM_STATE).index
    df.loc[idx, col] = np.nan

# Simple, defensible imputation
df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

df.to_csv(os.path.join(DATA_DIR, "loan_approval_dataset.csv"), index=False)
print(f"Dataset generated: {df.shape[0]} records, {df.shape[1]} columns")
print(f"Target distribution:\n{df['Loan_Status'].value_counts()}")
print(f"Saved to: {os.path.join(DATA_DIR, 'loan_approval_dataset.csv')}\n")

# =====================================================================================
# STAGE 2: EXPLORATORY DATA ANALYSIS
# =====================================================================================
print("=" * 90)
print("STAGE 2: Exploratory Data Analysis")
print("=" * 90)

print(df.describe(include="all").T)
print("\nMissing values:\n", df.isnull().sum())

# --- Chart 1: Target class distribution ---
plt.figure(figsize=(6, 5))
counts = df["Loan_Status"].value_counts()
bars = plt.bar(["Approved", "Rejected"], [counts.get("Y", 0), counts.get("N", 0)],
                color=[PALETTE[1], PALETTE[3]])
for b in bars:
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, str(int(b.get_height())),
              ha="center", fontweight="bold")
plt.title("Loan Status Distribution", fontsize=14, fontweight="bold")
plt.ylabel("Number of Applicants")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "01_target_distribution.png"), dpi=150)
plt.close()

# --- Chart 2: Income distribution by loan status ---
plt.figure(figsize=(7, 5))
sns.kdeplot(data=df, x="ApplicantIncome", hue="Loan_Status", fill=True,
            palette=[PALETTE[3], PALETTE[1]], alpha=0.5)
plt.title("Applicant Income Distribution by Loan Status", fontsize=14, fontweight="bold")
plt.xlabel("Applicant Income")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "02_income_distribution.png"), dpi=150)
plt.close()

# --- Chart 3: Credit history vs approval ---
plt.figure(figsize=(6, 5))
ct = pd.crosstab(df["Credit_History"], df["Loan_Status"], normalize="index") * 100
ct.plot(kind="bar", color=[PALETTE[3], PALETTE[1]], ax=plt.gca())
plt.title("Approval Rate by Credit History", fontsize=14, fontweight="bold")
plt.xlabel("Credit History (1 = Good, 0 = Poor)")
plt.ylabel("Percentage")
plt.xticks(rotation=0)
plt.legend(["Rejected", "Approved"])
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "03_credit_history_vs_approval.png"), dpi=150)
plt.close()

# --- Chart 4: Correlation heatmap (numeric features) ---
plt.figure(figsize=(8, 6))
numeric_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                 "Loan_Amount_Term", "Credit_History", "Cibil_Score", "Existing_EMI"]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap of Numeric Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "04_correlation_heatmap.png"), dpi=150)
plt.close()

# --- Chart 5: Property area vs approval ---
plt.figure(figsize=(6.5, 5))
ct2 = pd.crosstab(df["Property_Area"], df["Loan_Status"], normalize="index") * 100
ct2.plot(kind="bar", color=[PALETTE[3], PALETTE[1]], ax=plt.gca())
plt.title("Approval Rate by Property Area", fontsize=14, fontweight="bold")
plt.ylabel("Percentage")
plt.xticks(rotation=0)
plt.legend(["Rejected", "Approved"])
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "05_property_area_vs_approval.png"), dpi=150)
plt.close()

print("EDA charts 1-5 saved.\n")

# =====================================================================================
# STAGE 3: DATA PREPROCESSING
# =====================================================================================
print("=" * 90)
print("STAGE 3: Data Preprocessing")
print("=" * 90)

model_df = df.copy()
model_df["Dependents"] = model_df["Dependents"].replace({"3+": "3"}).astype(int)

label_encoders = {}
categorical_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
for col in categorical_cols:
    le = LabelEncoder()
    model_df[col] = le.fit_transform(model_df[col])
    label_encoders[col] = le

model_df["Loan_Status"] = model_df["Loan_Status"].map({"Y": 1, "N": 0})

X = model_df.drop("Loan_Status", axis=1)
y = model_df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} records | Test set: {X_test.shape[0]} records")
print(f"Features used ({X.shape[1]}): {list(X.columns)}\n")

# =====================================================================================
# STAGE 4 & 5: MODEL TRAINING WITH GRIDSEARCHCV HYPERPARAMETER TUNING
# =====================================================================================
print("=" * 90)
print("STAGE 4 & 5: Model Training + GridSearchCV Hyperparameter Tuning")
print("=" * 90)

model_configs = {
    "Logistic Regression": {
        "model": LogisticRegression(random_state=RANDOM_STATE, max_iter=2000),
        "params": {"C": [0.01, 0.1, 1, 10], "solver": ["liblinear", "lbfgs"]},
        "scaled": True
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "params": {"max_depth": [3, 5, 7, 10, None], "min_samples_split": [2, 5, 10]},
        "scaled": False
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=RANDOM_STATE),
        "params": {"n_estimators": [100, 200], "max_depth": [5, 10, None], "min_samples_split": [2, 5]},
        "scaled": False
    },
    "K-Nearest Neighbors": {
        "model": KNeighborsClassifier(),
        "params": {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"]},
        "scaled": True
    },
    "Support Vector Machine": {
        "model": SVC(probability=True, random_state=RANDOM_STATE),
        "params": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"], "gamma": ["scale", "auto"]},
        "scaled": True
    },
    "Naive Bayes": {
        "model": GaussianNB(),
        "params": {"var_smoothing": [1e-9, 1e-8, 1e-7]},
        "scaled": True
    },
}

results = {}
fitted_models = {}
best_estimators = {}

for name, cfg in model_configs.items():
    print(f"\nTraining: {name} ...")
    Xtr = X_train_scaled if cfg["scaled"] else X_train.values
    Xte = X_test_scaled if cfg["scaled"] else X_test.values

    grid = GridSearchCV(cfg["model"], cfg["params"], cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(Xtr, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(Xte)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cv_score = cross_val_score(best_model, Xtr, y_train, cv=5, scoring="accuracy").mean()

    results[name] = {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "CV_Accuracy": round(cv_score, 4),
        "Best_Params": grid.best_params_
    }
    fitted_models[name] = y_pred
    best_estimators[name] = best_model

    print(f"  Best Params: {grid.best_params_}")
    print(f"  Test Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values("Accuracy", ascending=False)
print("\n" + "=" * 90)
print("MODEL COMPARISON SUMMARY (sorted by Accuracy)")
print("=" * 90)
print(results_df[["Accuracy", "Precision", "Recall", "F1-Score", "CV_Accuracy"]])

results_df.to_csv(os.path.join(DATA_DIR, "model_comparison_results.csv"))

best_model_name = results_df.index[0]
best_model_obj = best_estimators[best_model_name]
print(f"\nBest performing model: {best_model_name} (Accuracy = {results_df.loc[best_model_name, 'Accuracy']})\n")

# =====================================================================================
# STAGE 6: VISUALIZATION OF RESULTS
# =====================================================================================
print("=" * 90)
print("STAGE 6: Generating result visualizations")
print("=" * 90)

# --- Chart 6: Model accuracy comparison ---
plt.figure(figsize=(9, 5.5))
sorted_models = results_df.index.tolist()
accs = results_df["Accuracy"].values
bars = plt.barh(sorted_models[::-1], accs[::-1], color=PALETTE * 2)
for bar, val in zip(bars, accs[::-1]):
    plt.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontweight="bold")
plt.title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
plt.xlabel("Test Accuracy")
plt.xlim(0, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "06_model_accuracy_comparison.png"), dpi=150)
plt.close()

# --- Chart 7: Precision / Recall / F1 grouped bar chart ---
plt.figure(figsize=(10, 6))
x = np.arange(len(results_df))
width = 0.25
plt.bar(x - width, results_df["Precision"], width, label="Precision", color=PALETTE[0])
plt.bar(x, results_df["Recall"], width, label="Recall", color=PALETTE[1])
plt.bar(x + width, results_df["F1-Score"], width, label="F1-Score", color=PALETTE[2])
plt.xticks(x, results_df.index, rotation=30, ha="right")
plt.title("Precision, Recall, and F1-Score by Model", fontsize=14, fontweight="bold")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "07_precision_recall_f1.png"), dpi=150)
plt.close()

# --- Chart 8: Confusion matrix of best model ---
plt.figure(figsize=(5.5, 5))
cm = confusion_matrix(y_test, fitted_models[best_model_name])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"])
plt.title(f"Confusion Matrix - {best_model_name}", fontsize=13, fontweight="bold")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "08_confusion_matrix_best_model.png"), dpi=150)
plt.close()

# --- Chart 9: ROC curves for all models ---
plt.figure(figsize=(7.5, 6))
for i, (name, model) in enumerate(best_estimators.items()):
    cfg = model_configs[name]
    Xte = X_test_scaled if cfg["scaled"] else X_test.values
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(Xte)[:, 1]
    else:
        y_score = model.decision_function(Xte)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})", color=PALETTE[i % len(PALETTE)], linewidth=2)

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
plt.title("ROC Curves - All Models", fontsize=14, fontweight="bold")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "09_roc_curves.png"), dpi=150)
plt.close()

print("Result charts 6-9 saved.\n")

# --- Feature importance (from Random Forest, saved as bonus reference chart) ---
if "Random Forest" in best_estimators:
    rf = best_estimators["Random Forest"]
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(8, 5.5))
    plt.barh(importances.index[::-1], importances.values[::-1], color=PALETTE[0])
    plt.title("Feature Importance (Random Forest)", fontsize=14, fontweight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "10_feature_importance.png"), dpi=150)
    plt.close()
    print("Bonus chart: feature importance saved.")
    print("\nTop predictors:\n", importances.head(5))

# =====================================================================================
# STAGE 7: FINAL SUMMARY EXPORT
# =====================================================================================
summary = {
    "dataset_size": int(df.shape[0]),
    "num_features": int(X.shape[1]),
    "train_size": int(X_train.shape[0]),
    "test_size": int(X_test.shape[0]),
    "best_model": best_model_name,
    "best_accuracy": float(results_df.loc[best_model_name, "Accuracy"]),
    "results": {k: {kk: (vv if not isinstance(vv, dict) else vv) for kk, vv in v.items()} for k, v in results.items()}
}
with open(os.path.join(DATA_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)

print("=" * 90)
print("PIPELINE COMPLETE")
print(f"Best Model: {best_model_name} | Accuracy: {summary['best_accuracy']:.4f}")
print(f"All outputs saved under: {BASE_DIR}")
print("=" * 90)
