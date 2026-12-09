from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load breast cancer dataset and split 80/20
bc = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    bc.data, bc.target, test_size=0.20, random_state=42, stratify=bc.target
)

# 2. Train binary LogisticRegression pipeline
model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
)
model.fit(X_train, y_train)

# 3. Compute positive predictions (class 1) for thresholds 0.1 to 0.9
pos_probs = model.predict_proba(X_test)[:, 1]
thresholds = np.round(np.arange(0.1, 1.0, 0.1), 1)
pos_counts = [int(np.sum(pos_probs >= t)) for t in thresholds]

df_thresh = pd.DataFrame(
    {"Threshold": thresholds, "Positive_Predictions": pos_counts}
)
print("Positive predictions across thresholds (0.1 to 0.9):")
print(df_thresh.to_string(index=False))

# 4. Plot and save chart in the same week2 folder
out_path = Path(__file__).resolve().parent / "thresholds_01_to_09.png"

plt.figure(figsize=(8, 4.5))
plt.plot(
    thresholds,
    pos_counts,
    marker="o",
    linewidth=2,
    label="Positive predictions (class 1)",
)
plt.axvline(0.5, linestyle="--", linewidth=1, label="Default (0.5)")
plt.axvline(0.3, linestyle=":", linewidth=1.2, label="Threshold 0.3")

for t, c in zip(thresholds, pos_counts):
  plt.annotate(
      str(c),
      (t, c),
      textcoords="offset points",
      xytext=(0, 8),
      ha="center",
      fontsize=9,
  )

plt.title(
    "Positive Predictions vs. Decision Threshold (Breast Cancer Test Set)"
)
plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")
plt.xticks(thresholds)
plt.ylim(0, len(y_test) + 12)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig(out_path, dpi=150)
plt.show()
print(f"\nPlot saved to: {out_path}")