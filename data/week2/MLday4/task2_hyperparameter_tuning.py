import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)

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

# Optional baseline cross_val_score on training set
base_rf = RandomForestClassifier(random_state=42, n_jobs=-1)
base_cv = cross_val_score(base_rf, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
print(f"Base RF 5-fold CV F1: {base_cv.mean():.4f} (+/- {base_cv.std():.4f})\n")

# 2. GridSearchCV (cv=5, scoring='f1')
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 2, 5],
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
)

t0 = time.perf_counter()
grid_search.fit(X_train, y_train)
grid_time = time.perf_counter() - t0

grid_df = pd.DataFrame(grid_search.cv_results_).sort_values("rank_test_score")
print("=== GridSearchCV Results ===")
print("best_params_:", grid_search.best_params_)
print(f"best_score_ (CV F1): {grid_search.best_score_:.4f} | Time: {grid_time:.2f} s")
print(
    grid_df[
        [
            "rank_test_score",
            "param_n_estimators",
            "param_max_depth",
            "param_min_samples_leaf",
            "mean_test_score",
            "std_test_score",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

# 3. RandomizedSearchCV (n_iter=20 on a wider range)
param_distributions = {
    "n_estimators": np.arange(50, 401, 25),
    "max_depth": [None, 5, 10, 15, 20, 30],
    "min_samples_leaf": [1, 2, 4, 6, 10],
    "max_features": ["sqrt", "log2", None],
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_distributions,
    n_iter=20,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
)

t0 = time.perf_counter()
random_search.fit(X_train, y_train)
random_time = time.perf_counter() - t0

random_df = pd.DataFrame(random_search.cv_results_).sort_values("rank_test_score")
print("\n=== RandomizedSearchCV Results (n_iter=20) ===")
print("best_params_:", random_search.best_params_)
print(f"best_score_ (CV F1): {random_search.best_score_:.4f} | Time: {random_time:.2f} s")
print(
    random_df[
        [
            "rank_test_score",
            "param_n_estimators",
            "param_max_depth",
            "param_min_samples_leaf",
            "param_max_features",
            "mean_test_score",
            "std_test_score",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print(
    f"\nGrid search: best F1 {grid_search.best_score_:.4f} in {grid_time:.2f} s | "
    f"Randomized: best F1 {random_search.best_score_:.4f} in {random_time:.2f} s"
)

# 4. Evaluate the overall best model ONCE on the untouched test set
best_search = (
    random_search
    if random_search.best_score_ > grid_search.best_score_
    else grid_search
)
best_model = best_search.best_estimator_
test_preds = best_model.predict(X_test)
test_f1 = f1_score(y_test, test_preds)

print("\n=== Single Final Test Set Evaluation ===")
print("Selected Search:", "RandomizedSearchCV" if best_search is random_search else "GridSearchCV")
print("Best Params   :", best_search.best_params_)
print(f"Test F1 Score : {test_f1:.4f}")
print(classification_report(y_test, test_preds, digits=4))

# 5. Why you must not tune on the test set (3 lines)
print("Why you must not tune on the test set:")
print("1. Tuning on the test set causes data leakage and overfits hyperparameters to test noise.")
print("2. The test set score becomes optimistically biased and no longer reflects real-world generalization.")
print("3. You lose an unbiased benchmark to verify how well the final model performs on unseen data.")