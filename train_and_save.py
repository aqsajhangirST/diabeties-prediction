"""
Run once to train the best model and save all artefacts the API needs.
  python train_and_save.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

Path("model").mkdir(exist_ok=True)

# ── Data ─────────────────────────────────────────────────────────────────────
url = (
    "https://raw.githubusercontent.com/jbrownlee/"
    "Datasets/master/pima-indians-diabetes.data.csv"
)
cols = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome",
]
df = pd.read_csv(url, header=None, names=cols)
print(f"Loaded {len(df)} rows")

zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[zero_cols] = df[zero_cols].replace(0, np.nan)
df[zero_cols] = df[zero_cols].fillna(df[zero_cols].median())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)

# ── Baseline models ───────────────────────────────────────────────────────────
models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors":    KNeighborsClassifier(),
    "Support Vector Machine": SVC(probability=True),
    "Decision Tree":          DecisionTreeClassifier(random_state=42),
    "Random Forest":          RandomForestClassifier(random_state=42),
}

results = []
for name, m in models.items():
    m.fit(Xtr, y_train)
    yp  = m.predict(Xte)
    ypr = m.predict_proba(Xte)[:, 1]
    results.append({
        "model":     name,
        "accuracy":  round(float(accuracy_score(y_test, yp)),  3),
        "precision": round(float(precision_score(y_test, yp, zero_division=0)), 3),
        "recall":    round(float(recall_score(y_test, yp, zero_division=0)),    3),
        "f1":        round(float(f1_score(y_test, yp, zero_division=0)),        3),
        "roc_auc":   round(float(roc_auc_score(y_test, ypr)), 3),
    })
    print(f"  {name}: F1={results[-1]['f1']}  AUC={results[-1]['roc_auc']}")

# ── Tune Random Forest ────────────────────────────────────────────────────────
print("\nRunning GridSearchCV …")
param_grid = {
    "n_estimators":      [100, 200, 300],
    "max_depth":         [None, 5, 10],
    "min_samples_split": [2, 5],
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=1,
)
grid.fit(Xtr, y_train)
best = grid.best_estimator_
print(f"Best params: {grid.best_params_}  CV F1: {grid.best_score_:.3f}")

# ── ROC curve for best model ──────────────────────────────────────────────────
ypr_best = best.predict_proba(Xte)[:, 1]
fpr, tpr, _ = roc_curve(y_test, ypr_best)
auc = round(float(roc_auc_score(y_test, ypr_best)), 3)

# Downsample ROC to ~200 points so the JSON stays small
step = max(1, len(fpr) // 200)
roc_fpr = [round(v, 4) for v in fpr[::step].tolist()]
roc_tpr = [round(v, 4) for v in tpr[::step].tolist()]

# ── Feature importances ───────────────────────────────────────────────────────
importances = [
    {"feature": c, "importance": round(float(v), 4)}
    for c, v in zip(cols[:-1], best.feature_importances_)
]
importances.sort(key=lambda x: x["importance"], reverse=True)

# ── Save ─────────────────────────────────────────────────────────────────────
joblib.dump(best,   "model/best_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

payload = {
    "results": results,
    "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr, "auc": auc},
    "best_params": {str(k): str(v) for k, v in grid.best_params_.items()},
    "importances": importances,
    "dataset_stats": {
        "total":        int(len(df)),
        "diabetic":     int(df["Outcome"].sum()),
        "non_diabetic": int((df["Outcome"] == 0).sum()),
        "features":     8,
        "accuracy_top": max(r["accuracy"] for r in results),
        "auc_top":      auc,
    },
}
with open("model/results.json", "w") as f:
    json.dump(payload, f, indent=2)

print("\nSaved: model/best_model.pkl  model/scaler.pkl  model/results.json")
