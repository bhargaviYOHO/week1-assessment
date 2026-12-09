import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

# 1. Load breast cancer dataset and split 80/20 (stratified)
cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Define base XGBClassifier and parameter grid for max_depth and n_estimators
base_xgb = XGBClassifier(
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

param_grid = {
    "max_depth": [2, 3, 4, 5, 6],
    "n_estimators": [50, 100, 150, 200],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=base_xgb,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    refit=True,
)

grid_search.fit(X_train, y_train)

# 3. Display top GridSearchCV results and test set performance
cv_results_df = (
    pd.DataFrame(grid_search.cv_results_)
    [[
        "param_max_depth",
        "param_n_estimators",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
    ]]
    .sort_values(by="rank_test_score")
    .rename(
        columns={
            "param_max_depth": "max_depth",
            "param_n_estimators": "n_estimators",
            "mean_test_score": "cv_mean_acc",
            "std_test_score": "cv_std_acc",
            "rank_test_score": "rank",
        }
    )
)
cv_results_df["cv_mean_acc"] = cv_results_df["cv_mean_acc"].round(4)
cv_results_df["cv_std_acc"] = cv_results_df["cv_std_acc"].round(4)

print("=== Top 10 GridSearchCV Parameter Combinations ===")
print(cv_results_df.head(10).to_string(index=False))

best_model = grid_search.best_estimator_
test_preds = best_model.predict(X_test)
test_acc = accuracy_score(y_test, test_preds)

print("\n=== Best Hyperparameters & Test Evaluation ===")
print(f"Best params:      {grid_search.best_params_}")
print(f"Best 5-fold CV acc: {grid_search.best_score_:.4f}")
print(f"Test set accuracy:  {test_acc:.4f}")