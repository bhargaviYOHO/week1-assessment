import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

# 1. Dataset & 80/20 Train-Test Split (Test set kept strictly untouched until final evaluation)
X, y = make_classification(
    n_samples=2000,
    n_features=12,
    n_informative=8,
    n_redundant=2,
    weights=[0.85, 0.15],
    flip_y=0.01,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Tune Random Forest with RandomizedSearchCV
rf_param_dist = {
    "n_estimators": np.arange(50, 401, 25),
    "max_depth": [None, 5, 10, 15, 20, 30],
    "min_samples_leaf": [1, 2, 4, 6, 10],
    "max_features": ["sqrt", "log2", None],
}

rf_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=rf_param_dist,
    n_iter=20,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
)

t0 = time.perf_counter()
rf_search.fit(X_train, y_train)
rf_tune_time = time.perf_counter() - t0

# 3. Tune XGBoost with RandomizedSearchCV
xgb_param_dist = {
    "n_estimators": [50, 100, 150, 200, 300],
    "max_depth": [3, 4, 6, 8, 10],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}

xgb_search = RandomizedSearchCV(
    estimator=XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
    param_distributions=xgb_param_dist,
    n_iter=20,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
)

t0 = time.perf_counter()
xgb_search.fit(X_train, y_train)
xgb_tune_time = time.perf_counter() - t0

# 4. Evaluate both tuned best estimators ONCE on the untouched test set
rf_best = rf_search.best_estimator_
xgb_best = xgb_search.best_estimator_

rf_pred = rf_best.predict(X_test)
xgb_pred = xgb_best.predict(X_test)

comparison_rows = [
    {
        "Model": "Random Forest (Tuned)",
        "Best_CV_F1": round(float(rf_search.best_score_), 4),
        "Tune_Time_s": round(rf_tune_time, 2),
        "Test_F1": round(float(f1_score(y_test, rf_pred)), 4),
        "Test_Precision": round(float(precision_score(y_test, rf_pred)), 4),
        "Test_Recall": round(float(recall_score(y_test, rf_pred)), 4),
        "Test_Accuracy": round(float(accuracy_score(y_test, rf_pred)), 4),
    },
    {
        "Model": "XGBoost (Tuned)",
        "Best_CV_F1": round(float(xgb_search.best_score_), 4),
        "Tune_Time_s": round(xgb_tune_time, 2),
        "Test_F1": round(float(f1_score(y_test, xgb_pred)), 4),
        "Test_Precision": round(float(precision_score(y_test, xgb_pred)), 4),
        "Test_Recall": round(float(recall_score(y_test, xgb_pred)), 4),
        "Test_Accuracy": round(float(accuracy_score(y_test, xgb_pred)), 4),
    },
]

df_compare = pd.DataFrame(comparison_rows)

print("=== Best Hyperparameters ===")
print("Random Forest Best Params:", rf_search.best_params_)
print("XGBoost Best Params      :", xgb_search.best_params_)

print("\n=== Random Forest vs XGBoost Comparison ===")
print(df_compare.to_string(index=False))