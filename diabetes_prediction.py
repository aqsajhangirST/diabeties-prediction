# Diabetes Prediction with Model Comparison
# Pima Indians Diabetes Dataset — binary classification pipeline

# ── Step 1: Import Libraries ──────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, RocCurveDisplay,
)

# ── Step 2: Load and Explore the Data ────────────────────────────────────────
url = (
    "https://raw.githubusercontent.com/jbrownlee/"
    "Datasets/master/pima-indians-diabetes.data.csv"
)
cols = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome",
]

df = pd.read_csv(url, header=None, names=cols)

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nSummary statistics:")
print(df.describe().round(2))
print("\nClass distribution:")
print(df["Outcome"].value_counts())

# ── Step 3: Data Preprocessing ───────────────────────────────────────────────
# Zeros in these columns are physiologically impossible → treat as missing
zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

df[zero_invalid] = df[zero_invalid].replace(0, np.nan)
df[zero_invalid] = df[zero_invalid].fillna(df[zero_invalid].median())

print("\nMissing values after imputation:")
print(df.isnull().sum())

# ── Step 4: Feature / Target Split and Train-Test Split ──────────────────────
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── Step 5: Feature Scaling ───────────────────────────────────────────────────
# Fit on training data only to prevent leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ── Step 6: Train Multiple Models ─────────────────────────────────────────────
models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors":    KNeighborsClassifier(),
    "Support Vector Machine": SVC(probability=True),
    "Decision Tree":          DecisionTreeClassifier(random_state=42),
    "Random Forest":          RandomForestClassifier(random_state=42),
}

results = []
trained_models = {}

print("\n" + "=" * 60)
print("BASELINE MODEL RESULTS")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    trained_models[name] = model
    results.append({
        "Model":     name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1":        f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC":   roc_auc_score(y_test, y_proba),
    })

results_df = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
print(results_df.round(3).to_string(index=False))

# ── Step 7: Hyperparameter Tuning (Random Forest) ────────────────────────────
print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING — Random Forest (GridSearchCV, 5-fold)")
print("=" * 60)

param_grid = {
    "n_estimators":      [100, 200, 300],
    "max_depth":         [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1,
)
grid.fit(X_train, y_train)

print(f"Best params : {grid.best_params_}")
print(f"Best CV F1  : {grid.best_score_:.3f}")

best_model = grid.best_estimator_

# ── Step 8: Final Evaluation ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL EVALUATION — Tuned Random Forest on Test Set")
print("=" * 60)

y_pred_best = best_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=["Non-diabetic", "Diabetic"]))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)

# ── Step 9: Visualise Results ─────────────────────────────────────────────────
# 9a — Grouped bar chart: key metrics for all models
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_df = results_df.set_index("Model")[["Accuracy", "F1", "ROC_AUC"]]
plot_df.plot(kind="bar", ax=axes[0], rot=20, colormap="Set2")
axes[0].set_ylabel("Score")
axes[0].set_title("Model Performance Comparison")
axes[0].set_ylim(0, 1)
axes[0].legend(loc="lower right")
axes[0].grid(axis="y", alpha=0.3)

# 9b — ROC curve for the best (tuned) model
RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=axes[1])
axes[1].set_title("ROC Curve — Tuned Random Forest")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
print("\nChart saved to model_comparison.png")
plt.show()

print("\nDone.")
