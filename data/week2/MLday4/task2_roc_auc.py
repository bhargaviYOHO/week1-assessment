from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier

    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_label = "XGBoost"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier

    xgb_model = HistGradientBoostingClassifier(random_state=42)
    xgb_label = "XGBoost (HistGB)"

out_dir = Path(__file__).resolve().parent


def best_threshold(y_true, proba, min_recall=0.80):
    """Return threshold giving at least min_recall with the highest precision."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    valid_idx = np.where(recalls[:-1] >= min_recall)[0]
    if len(valid_idx) == 0:
        return 0.0, float(recalls[0]), float(precisions[0])
    best_idx = valid_idx[np.argmax(precisions[valid_idx])]
    return float(thresholds[best_idx]), float(recalls[best_idx]), float(precisions[best_idx])


# 1. Create imbalanced dataset (95% class 0, 5% class 1)
X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.95, 0.05],
    flip_y=0.01,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# 2. Train models, get probabilities with predict_proba, compute AUC & F1
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    xgb_label: xgb_model,
}

probas = {}
print(f"{'Model':<22} {'AUC':>8} {'F1':>8}")
print("-" * 40)

plt.figure(figsize=(8, 6))
for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)
    probas[name] = y_prob

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"{name:<22} {auc_score:>8.4f} {f1:>8.4f}")
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_score:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance (AUC = 0.500)")
plt.title("ROC Curves Comparison")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (Recall)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "roc_curves.png", dpi=150)
plt.close()

# 3. Choose threshold with >= 80% recall and report precision
thresh_val, rec_val, prec_val = best_threshold(y_test, probas["Logistic Regression"], min_recall=0.80)
print("\nThreshold selection (Logistic Regression, recall >= 0.80):")
print(f"Threshold: {thresh_val:.4f} | Recall: {rec_val:.4f} | Precision: {prec_val:.4f}")

# 4. Plot Precision-Recall curve for all three models
plt.figure(figsize=(8, 6))
for name, y_prob in probas.items():
    p_vals, r_vals, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    plt.plot(r_vals, p_vals, lw=2, label=f"{name} (AP = {ap:.3f})")

plt.axhline(y=np.mean(y_test), color="k", linestyle="--", lw=1, label=f"Baseline ({np.mean(y_test):.2f})")
plt.title("Precision-Recall Curves Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "precision_recall_curves.png", dpi=150)
plt.close()