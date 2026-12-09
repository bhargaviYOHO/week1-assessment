import time
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Load wine dataset and split 80/20 (stratified) — same split as Tasks 1 & 2
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Train and compare RandomForestClassifier vs. ExtraTreesClassifier
models = {
    "RandomForestClassifier": RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=42
    ),
    "ExtraTreesClassifier": ExtraTreesClassifier(
        n_estimators=200, bootstrap=True, oob_score=True, random_state=42
    ),
}

comparison_rows = []
for name, model in models.items():
    start_t = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed_ms = (time.perf_counter() - start_t) * 1000

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    oob = getattr(model, "oob_score_", None)

    comparison_rows.append({
        "Model": name,
        "Train Acc": round(train_acc, 4),
        "Test Acc": round(test_acc, 4),
        "OOB Score": round(oob, 4) if oob is not None else "N/A",
        "Fit Time (ms)": round(elapsed_ms, 2),
    })

comp_df = pd.DataFrame(comparison_rows)
print("=== RandomForestClassifier vs. ExtraTreesClassifier ===")
print(comp_df.to_string(index=False))

# 3. Compare top 5 features from both models
rf_top5 = (
    pd.Series(
        models["RandomForestClassifier"].feature_importances_,
        index=wine.feature_names,
    )
    .sort_values(ascending=False)
    .head(5)
    .round(4)
)
et_top5 = (
    pd.Series(
        models["ExtraTreesClassifier"].feature_importances_,
        index=wine.feature_names,
    )
    .sort_values(ascending=False)
    .head(5)
    .round(4)
)

print("\n=== Top 5 Features: RandomForestClassifier ===")
print(rf_top5.to_string())

print("\n=== Top 5 Features: ExtraTreesClassifier ===")
print(et_top5.to_string())

# 4. Key differences explanation
print("\n=== Key Differences (RF vs. ExtraTrees) ===")
print(
    "1. Split thresholds: RandomForestClassifier searches for the best cut-point "
    "(threshold) on each candidate feature, whereas ExtraTreesClassifier picks "
    "split thresholds at random among the candidate features."
)
print(
    "2. Bootstrap sampling: RandomForestClassifier uses bootstrap samples by "
    "default (bootstrap=True), while ExtraTreesClassifier uses the full "
    "training set by default (bootstrap=False) unless enabled."
)
print(
    "3. Speed & variance: ExtraTreesClassifier is often slightly faster to train "
    "because it skips searching for optimal thresholds, and adds extra "
    "randomization which can further reduce variance (at the cost of slightly "
    "higher bias if over-randomized)."
)