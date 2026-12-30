import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, r2_score, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix)

FEATURES = ["study_hours", "attendance", "previous_score", "sleep_hours",
            "mobile_hours", "assignments_done", "extra_activities"]

df = pd.read_csv("students.csv")
X = df[FEATURES]

# ================= PART 1: REGRESSION (predict the score) =================
y = df["final_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Baseline (always predict the average)": None,
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

print("REGRESSION: predicting final_score")
print(f"{'Model':<40}{'MAE':>8}{'R2':>8}{'CV R2':>8}")
results, fitted = {}, {}
for name, m in models.items():
    if m is None:
        pred = np.full(len(y_test), y_train.mean())
        cv = float("nan")
    else:
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        cv = cross_val_score(m, X, y, cv=5, scoring="r2").mean()
        fitted[name] = m
    mae, r2 = mean_absolute_error(y_test, pred), r2_score(y_test, pred)
    results[name] = {"mae": round(mae, 2), "r2": round(r2, 3)}
    print(f"{name:<40}{mae:>8.2f}{r2:>8.3f}{cv:>8.3f}")

best_name = max(fitted, key=lambda n: results[n]["r2"])
best = fitted[best_name]
print(f"\nBest regressor: {best_name}")

# Predicted vs actual chart
plt.figure(figsize=(6, 6))
plt.scatter(y_test, best.predict(X_test), alpha=0.5)
plt.plot([0, 100], [0, 100], "r--")
plt.xlabel("Actual score"); plt.ylabel("Predicted score")
plt.title(f"{best_name}: predicted vs actual")
plt.tight_layout(); plt.savefig("predicted_vs_actual.png", dpi=150); plt.close()

# ================= PART 2: CLASSIFICATION (pass / fail) =================
yc = df["passed"]
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X, yc, test_size=0.2, random_state=42, stratify=yc)

baseline_acc = max(yc_test.mean(), 1 - yc_test.mean())
print(f"\nCLASSIFICATION: pass / fail  (always guessing the majority = {baseline_acc * 100:.1f}% accuracy)")
print(f"{'Model':<24}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}   (class 'fail' = 0)")

clfs = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
}
clf_results, clf_fitted = {}, {}
for name, c in clfs.items():
    c.fit(Xc_train, yc_train)
    p = c.predict(Xc_test)
    # Score the FAIL class (0), because catching at-risk students is the point
    acc = accuracy_score(yc_test, p)
    pr = precision_score(yc_test, p, pos_label=0, zero_division=0)
    rc = recall_score(yc_test, p, pos_label=0, zero_division=0)
    f1 = f1_score(yc_test, p, pos_label=0, zero_division=0)
    clf_results[name] = {"accuracy": round(acc, 3), "fail_precision": round(pr, 3),
                         "fail_recall": round(rc, 3), "fail_f1": round(f1, 3)}
    clf_fitted[name] = c
    print(f"{name:<24}{acc:>8.3f}{pr:>8.2f}{rc:>8.2f}{f1:>8.2f}")
    print("   confusion matrix [[TN FP] [FN TP]] with 0=fail:\n  ", confusion_matrix(yc_test, p).tolist())

best_clf_name = max(clf_fitted, key=lambda n: clf_results[n]["fail_f1"])
print(f"\nBest classifier (by F1 on the fail class): {best_clf_name}")

# ================= SAVE =================
joblib.dump(best, "model.joblib")
joblib.dump(clf_fitted[best_clf_name], "classifier.joblib")
with open("metrics.json", "w") as f:
    json.dump({"regression_best": best_name, "regression": results,
               "classification_best": best_clf_name, "classification": clf_results,
               "majority_baseline_accuracy": round(baseline_acc, 3)}, f, indent=2)
print("\nSaved: model.joblib, classifier.joblib, metrics.json, predicted_vs_actual.png")