from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load wine dataset and split 80/20 (stratified) — same data split as Task 1
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Single Decision Tree baseline for comparison
single_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
single_tree_test_acc = accuracy_score(y_test, single_tree.predict(X_test))

# 3. Train RandomForestClassifier(n_estimators=200, oob_score=True)
rf_model = RandomForestClassifier(
    n_estimators=200, oob_score=True, random_state=42
)
rf_model.fit(X_train, y_train)

rf_oob_score = rf_model.oob_score_
rf_test_acc = accuracy_score(y_test, rf_model.predict(X_test))

print("=== Model Comparison ===")
print(
    f"Single tree test accuracy: {single_tree_test_acc:.4f} | "
    f"Random forest test accuracy: {rf_test_acc:.4f} | "
    f"OOB score: {rf_oob_score:.4f}"
)

# 4. Try n_estimators of 10, 50, 100, 300 and plot accuracy
n_values = [10, 50, 100, 300]
acc_rows = []
for n in n_values:
    clf_n = RandomForestClassifier(n_estimators=n, random_state=42).fit(
        X_train, y_train
    )
    acc_rows.append({
        "n_estimators": n,
        "train_acc": round(accuracy_score(y_train, clf_n.predict(X_train)), 4),
        "test_acc": round(accuracy_score(y_test, clf_n.predict(X_test)), 4),
    })

acc_df = pd.DataFrame(acc_rows)
print("\n=== Accuracy Across n_estimators ===")
print(acc_df.to_string(index=False))

out_dir = Path(__file__).resolve().parent
n_est_plot_path = out_dir / "week2_rf_n_estimators_accuracy.png"

plt.figure(figsize=(8, 4.5))
plt.plot(
    acc_df["n_estimators"],
    acc_df["test_acc"],
    marker="o",
    linewidth=2,
    label="Test Accuracy",
)
plt.plot(
    acc_df["n_estimators"],
    acc_df["train_acc"],
    marker="s",
    linestyle="--",
    linewidth=1.5,
    label="Train Accuracy",
)
plt.title("Random Forest Accuracy vs. n_estimators (Wine Dataset)")
plt.xlabel("n_estimators")
plt.ylabel("Accuracy")
plt.xticks(n_values)
plt.ylim(0.85, 1.03)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(n_est_plot_path, dpi=150)
plt.close()

# 5. Plot feature importances as a bar chart
feat_imp_df = (
    pd.DataFrame({
        "feature": wine.feature_names,
        "importance": rf_model.feature_importances_,
    })
    .sort_values(by="importance", ascending=False)
    .reset_index(drop=True)
)
feat_imp_df["importance"] = feat_imp_df["importance"].round(4)

print("\n=== Random Forest Feature Importances ===")
print(feat_imp_df.to_string(index=False))

imp_plot_path = out_dir / "week2_rf_feature_importances.png"

plt.figure(figsize=(10, 5))
plt.barh(
    feat_imp_df["feature"][::-1],
    feat_imp_df["importance"][::-1],
)
plt.title("Random Forest Feature Importances (Wine Dataset)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(imp_plot_path, dpi=150)
plt.close()

# 6. Explain bootstrap aggregation (bagging) and why a forest overfits less
print("\n=== Bagging & Why Random Forest Overfits Less ===")
print(
    "1. Bootstrap aggregation (bagging) trains each tree on a random sample "
    "with replacement from the training data, and each split considers a "
    "random subset of features."
)
print(
    "2. A single deep decision tree can memorize noise or quirks in one training "
    "set, leading to high variance and overfitting."
)
print(
    "3. Averaging predictions (or majority voting) across many decorrelated "
    "trees reduces variance while keeping bias low, so the forest generalizes "
    "better on unseen data."
)

print(f"\nSaved n_estimators plot to: {n_est_plot_path}")
print(f"Saved feature importance plot to: {imp_plot_path}")