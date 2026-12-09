import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load built-in breast_cancer dataset and print shape & class balance
data = load_breast_cancer()
X, y = data.data, data.target

print("Shape:", X.shape, "| Target shape:", y.shape)
unique, counts = np.unique(y, return_counts=True)
for cls, cnt in zip(unique, counts):
  print(f"Class {cls} ({data.target_names[cls]}): {cnt} ({cnt / len(y) * 100:.2f}%)")

# 2. Split into train 60% / validation 20% / test 20% using train_test_split twice (random_state=42)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

depths = [1, 3, 5, 10, None]
rows = []
for d in depths:
  clf = DecisionTreeClassifier(max_depth=d, random_state=42)
  clf.fit(X_train, y_train)
  rows.append({
      "Depth": str(d),
      "Train accuracy": round(accuracy_score(y_train, clf.predict(X_train)), 4),
      "Validation accuracy": round(
          accuracy_score(y_val, clf.predict(X_val)), 4
      ),
  })

df = pd.DataFrame(rows)
print("\nDepth | Train accuracy | Validation accuracy:")
print(df.to_string(index=False))

x_pos = np.arange(len(depths))
x_lbl = [str(d) for d in depths]
tr_acc = df["Train accuracy"].values
va_acc = df["Validation accuracy"].values

plt.figure(figsize=(8, 5))
plt.plot(x_pos, tr_acc, marker="o", linewidth=2, label="Train Accuracy")
plt.plot(
    x_pos, va_acc, marker="s", linewidth=2, label="Validation Accuracy"
)
plt.annotate(
    "Overfitting widens\n(max_depth=5)",
    xy=(2, va_acc[2]),
    xytext=(1.2, va_acc[2] - 0.06),
    arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
    fontsize=9,
    color="red",
    fontweight="bold",
)
plt.xticks(x_pos, x_lbl)
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Depth vs Train & Validation Accuracy")
plt.ylim(0.85, 1.03)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(
    "week1-assessment/data/week2/depth_vs_accuracy.png", dpi=150
)
plt.show()

print("\nWhy a separate test set is needed:")
print(
    "1. Validation data guides hyperparameter tuning like max_depth, so model"
    " choice can indirectly adapt to it."
)
print(
    "2. A separate test set stays untouched until final evaluation, giving an"
    " unbiased score on unseen data."
)
print(
    "3. It prevents overestimating accuracy before deployment and confirms"
    " real-world generalization."
)