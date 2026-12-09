from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

OUTPUT_DIR = Path(__file__).resolve().parent

# Prepare dataset (replace with trainer's dataset if needed)
rng = np.random.default_rng(42)
X_raw, y_cls = make_classification(
    n_samples=1500,
    n_features=10,
    n_informative=7,
    weights=[0.85, 0.15],
    random_state=42,
)
X = pd.DataFrame(X_raw, columns=[f"f_{i}" for i in range(10)])
y_reg = (
    250000.0
    + 70000.0 * X["f_0"]
    - 30000.0 * X["f_2"]
    + rng.normal(0.0, 20000.0, size=len(X))
)

# 60/20/20 stratified split; keep X_test and y_test untouched until final evaluation
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_cls, test_size=0.40, stratify=y_cls, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

prep = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

clf_lr = Pipeline([
    ("prep", prep),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
]).fit(X_train, y_train)

clf_rf = Pipeline([
    ("prep", prep),
    ("model", RandomForestClassifier(n_estimators=150, random_state=42)),
]).fit(X_train, y_train)

clf_xgb = Pipeline([
    ("prep", prep),
    ("model", XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
    )),
]).fit(X_train, y_train)

# 1. Print accuracy, precision, recall, F1 and confusion matrix for every classifier
classifiers = {
    "LogisticRegression": clf_lr,
    "RandomForestClassifier": clf_rf,
    "XGBClassifier": clf_xgb,
}

for name, model in classifiers.items():
    val_preds = model.predict(X_val)
    print(f"=== {name} (Validation) ===")
    print(
        f"Accuracy: {accuracy_score(y_val, val_preds):.4f} | "
        f"Precision: {precision_score(y_val, val_preds, zero_division=0):.4f} | "
        f"Recall: {recall_score(y_val, val_preds, zero_division=0):.4f} | "
        f"F1: {f1_score(y_val, val_preds, zero_division=0):.4f}"
    )
    print("Confusion Matrix:\n", confusion_matrix(y_val, val_preds))

imbalance_explanation = (
    "Why accuracy misleads under class imbalance: If 85%-90% of loan applicants are "
    "non-defaulters, predicting the majority class every time gives high accuracy while "
    "missing risky defaulters (low recall), causing financial loss for the bank."
)
print("\n" + imbalance_explanation)

# 2. Plot ROC curves of 3 models in one chart with AUC
plt.figure(figsize=(7.5, 5.2))
val_aucs = {}
for name, model in classifiers.items():
    val_probs = model.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, val_probs)
    auc_score = roc_auc_score(y_val, val_probs)
    val_aucs[name] = auc_score
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Validation ROC Curves Comparison")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "task4_roc_curves.png")
plt.close()

# 3. Choose decision threshold with recall >= 0.75 and report precision at that threshold
best_roc_model_name = max(val_aucs, key=val_aucs.get)
best_roc_model = classifiers[best_roc_model_name]
best_val_probs = best_roc_model.predict_proba(X_val)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_val, best_val_probs)
chosen_threshold = 0.50
precision_at_thresh = 0.0
recall_at_thresh = 0.0

for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
    if r >= 0.75:
        chosen_threshold = float(t)
        precision_at_thresh = float(p)
        recall_at_thresh = float(r)
        break

print(
    f"\nThreshold Tuning ({best_roc_model_name}) -> "
    f"Threshold: {chosen_threshold:.4f} | Recall: {recall_at_thresh:.4f} | "
    f"Precision: {precision_at_thresh:.4f}"
)

# 4. GridSearchCV on RandomForest (3 parameters) & RandomizedSearchCV on XGBoost (n_iter=15)
rf_search = GridSearchCV(
    Pipeline([("prep", prep), ("model", RandomForestClassifier(random_state=42))]),
    param_grid={
        "model__n_estimators": [100, 200],
        "model__max_depth": [4, 8, None],
        "model__min_samples_split": [2, 5],
    },
    scoring="f1",
    cv=3,
    n_jobs=-1,
)
rf_search.fit(X_train, y_train)
print("\nGridSearchCV (RandomForest):")
print("  Best Params:", rf_search.best_params_)
print(f"  Best CV F1: {rf_search.best_score_:.4f}")

xgb_search = RandomizedSearchCV(
    Pipeline([("prep", prep), ("model", XGBClassifier(eval_metric="logloss", random_state=42))]),
    param_distributions={
        "model__n_estimators": [100, 150, 250],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
    },
    n_iter=15,
    scoring="f1",
    cv=3,
    random_state=42,
    n_jobs=-1,
)
xgb_search.fit(X_train, y_train)
print("\nRandomizedSearchCV (XGBoost):")
print("  Best Params:", xgb_search.best_params_)
print(f"  Best CV F1: {xgb_search.best_score_:.4f}")

# 5. Report MAE, RMSE and R-squared for regression model vs mean baseline
y_r_tr, y_r_te = y_reg[X_train.index], y_reg[X_test.index]
X_r_tr, X_r_te = X.loc[X_train.index], X.loc[X_test.index]

reg_pipe = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))]).fit(X_r_tr, y_r_tr)
y_r_pred = reg_pipe.predict(X_r_te)
y_r_base = np.full_like(y_r_te, fill_value=np.mean(y_r_tr), dtype=float)

mae_val = mean_absolute_error(y_r_te, y_r_pred)
rmse_val = root_mean_squared_error(y_r_te, y_r_pred)
r2_val = r2_score(y_r_te, y_r_pred)

mae_base = mean_absolute_error(y_r_te, y_r_base)
rmse_base = root_mean_squared_error(y_r_te, y_r_base)
r2_base = r2_score(y_r_te, y_r_base)

print(
    f"\nRegression: MAE {mae_val:.2f} (vs {mae_base:.2f}) | "
    f"RMSE {rmse_val:.2f} (vs {rmse_base:.2f}) | "
    f"R2 {r2_val:.4f} (vs {r2_base:.4f})"
)

# 6. Evaluate the single best model ONCE on the untouched test set
if xgb_search.best_score_ >= rf_search.best_score_:
    best_model_name = "XGBoost"
    final_model = xgb_search.best_estimator_
else:
    best_model_name = "RandomForest"
    final_model = rf_search.best_estimator_

test_probs = final_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= chosen_threshold).astype(int)
test_auc = roc_auc_score(y_test, test_probs)
test_f1 = f1_score(y_test, test_preds)

print(f"\nBest model: {best_model_name} | ROC-AUC {test_auc:.2f} | F1 {test_f1:.2f}")