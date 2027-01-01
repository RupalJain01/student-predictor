import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

FEATURES = ["study_hours", "attendance", "previous_score", "sleep_hours",
            "mobile_hours", "assignments_done", "extra_activities"]

df = pd.read_csv("students.csv")
X, y = df[FEATURES], df["final_score"]
model = joblib.load("model.joblib")
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ================= 1. PERMUTATION IMPORTANCE (works everywhere) =================
# Shuffle one column at a time. If the score gets much worse, that factor mattered.
perm = permutation_importance(model, X_test, y_test, n_repeats=30,
                              random_state=42, scoring="r2")
imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values()

print("PERMUTATION IMPORTANCE (drop in R2 when the factor is shuffled)")
print(imp.sort_values(ascending=False).round(3))

plt.figure(figsize=(7, 4.5))
plt.barh(imp.index, imp.values, xerr=perm.importances_std[imp.index.map(FEATURES.index)],
         color="#8b5cf6")
plt.xlabel("Drop in R2 when shuffled (higher = more important)")
plt.title("Which factors matter most?")
plt.tight_layout()
plt.savefig("importance.png", dpi=150)
plt.close()

# ================= 2. COEFFICIENTS (what 1 unit of each factor is worth) =================
coef = pd.Series(model.coef_, index=FEATURES)
print("\nPOINTS GAINED PER 1 UNIT INCREASE (linear model coefficients)")
print(coef.round(2).sort_values(ascending=False))

# ================= 3. SHAP (if installed) =================
try:
    import shap
    explainer = shap.LinearExplainer(model, X)
    sv = explainer(X)

    plt.figure()
    shap.plots.beeswarm(sv, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Explain one student: the one with the lowest predicted score
    i = int(np.argmin(model.predict(X)))
    plt.figure()
    shap.plots.waterfall(sv[i], show=False)
    plt.tight_layout()
    plt.savefig("shap_one_student.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\nSHAP worked. Saved shap_summary.png and shap_one_student.png")
    print("Student explained (lowest predicted score):")
    print(X.iloc[i].to_string())
    print("Predicted:", round(float(model.predict(X.iloc[[i]])[0]), 1))
except Exception as e:
    print("\nSHAP not available here, so we use permutation importance only.")
    print("Reason:", type(e).__name__)

# ================= 4. SAVE for the dashboard =================
with open("importance.json", "w") as f:
    json.dump({"permutation_r2_drop": imp.round(4).to_dict(),
               "points_per_unit": coef.round(3).to_dict()}, f, indent=2)
print("\nSaved importance.png and importance.json")