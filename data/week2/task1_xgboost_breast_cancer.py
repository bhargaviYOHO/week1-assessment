from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# 1. Load breast cancer dataset and create train / validation / test splits
cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = cancer.target

# 60% train, 20% validation (for early_stopping_rounds), 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

# 2. Try learning_rate 0.3, 0.1 and 0.03 with more trees for smaller rates
configs = [
    {"learning_rate": 0.3, "n_estimators": 200},
    {"learning_rate": 0.1, "n_estimators": 400},
    {"learning_rate": 0.03, "n_estimators": 800},
]

results = []
best_model = None
best_overall_acc = -1.0

for cfg in configs:
    lr = cfg["learning_rate"]
    n_est = cfg["n_estimators"]

    clf = XGBClassifier(
        n_estimators=n_est,
        learning_rate=lr,
        max_depth=4,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )

    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    test_preds = clf.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    best_iter = getattr(clf, "best_iteration", n_est - 1)

    results.append({
        "learning_rate": lr,
        "best_iteration": int(best_iter),
        "test_accuracy": round(float(test_acc), 4),
    })

    if test_acc > best_overall_acc:
        best_overall_acc = test_acc
        best_model = clf

res_df = pd.DataFrame(results)
print("=== Submission Table: learning_rate | best_iteration | test_accuracy ===")
print(res_df.to_string(index=False))

# 3. Print and plot feature importance
feat_imp_df = (
    pd.DataFrame({
        "feature": cancer.feature_names,
        "importance": best_model.feature_importances_,
    })
    .sort_values(by="importance", ascending=False)
    .reset_index(drop=True)
)
feat_imp_df["importance"] = feat_imp_df["importance"].round(4)

print("\n=== Top 10 Feature Importances (Best XGBoost Model) ===")
print(feat_imp_df.head(10).to_string(index=False))

out_dir = Path(__file__).resolve().parent
imp_plot_path = out_dir / "week2_xgb_feature_importances.png"

top_plot_df = feat_imp_df.head(15)
plt.figure(figsize=(10, 5.5))
plt.barh(top_plot_df["feature"][::-1], top_plot_df["importance"][::-1])
plt.title("XGBoost Top 15 Feature Importances (Breast Cancer Dataset)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(imp_plot_path, dpi=150)
plt.close()

# 4. 4 lines on how gradient boosting differs from a random forest
print("\n=== Gradient Boosting vs. Random Forest (4 Lines) ===")
print(
    "Line 1: Gradient boosting builds trees sequentially, where each new tree "
    "focuses on correcting residual errors made by previous trees."
)
print(
    "Line 2: Random forest builds many independent trees in parallel using "
    "bootstrap samples and combines predictions via voting or averaging."
)
print(
    "Line 3: Gradient boosting relies on a learning_rate (shrinkage) to step "
    "gradually and avoid overfitting, whereas random forest reduces variance "
    "by averaging decorrelated deep trees."
)
print(
    "Line 4: Gradient boosting can overfit if given too many trees or too high "
    "a learning rate, so early stopping and regularization (like XGBoost) are "
    "commonly used."
)

print(f"\nSaved feature importance chart to: {imp_plot_path}")