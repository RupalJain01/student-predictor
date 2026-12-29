import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600

df = pd.DataFrame({
    "study_hours":      rng.uniform(0, 8, n).round(1),
    "attendance":       rng.uniform(40, 100, n).round(0),
    "previous_score":   rng.normal(60, 15, n).clip(20, 100).round(0),
    "sleep_hours":      rng.uniform(4, 9, n).round(1),
    "mobile_hours":     rng.uniform(0, 8, n).round(1),
    "assignments_done": rng.uniform(30, 100, n).round(0),
    "extra_activities": rng.integers(0, 2, n),
})

score = (
    10
    + 0.55 * df["previous_score"]
    + 3.0 * df["study_hours"]
    + 0.15 * df["attendance"]
    + 0.10 * df["assignments_done"]
    + 1.0 * (df["sleep_hours"] - 6).clip(upper=2)
    - 1.5 * df["mobile_hours"]
    + 1.5 * df["extra_activities"]
    + rng.normal(0, 4, n)
)
df["final_score"] = score.clip(0, 100).round(1)
df["passed"] = (df["final_score"] >= 40).astype(int)

df.to_csv("students.csv", index=False)
print(df.head())
print("Rows:", len(df), "| Pass rate:", round(df["passed"].mean() * 100, 1), "%")