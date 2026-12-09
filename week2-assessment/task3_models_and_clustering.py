from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

OUTPUT_DIR = Path(__file__).resolve().parent

# Prepare dataset (replace with trainer's dataset if desired)
rng = np.random.default_rng(42)
X_syn, y_cls = make_classification(
    n_samples=1500,
    n_features=10,
    n_informative=7,
    weights=[0.82, 0.18],
    random_state=42,
)
X = pd.DataFrame(X_syn, columns=[f"num_{i}" for i in range(10)])
X["segment_group"] = np.where(X["num_0"] > 0.0, "Group_A", "Group_B")

# Numeric target for regression (e.g., loan_amount)
y_loan_amount = (
    250000.0
    + 75000.0 * X["num_0"]
    - 40000.0 * X["num_1"]
    + 20000.0 * X["num_2"]
    + rng.normal(0.0, 25000.0, size=len(X))
)

X_train, X_val, y_train, y_val = train_test_split(
    X, y_cls, test_size=0.25, stratify=y_cls, random_state=42
)

num_cols = [f"num_{i}" for i in range(10)]
cat_cols = ["segment_group"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ]
)

# 1. Train 4 classifiers inside pipelines (XGBClassifier with early stopping on validation set)
pipelines = {
    "LogisticRegression": Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "DecisionTreeClassifier": Pipeline([
        ("prep", preprocessor),
        ("clf", DecisionTreeClassifier(max_depth=6, random_state=42)),
    ]),
    "RandomForestClassifier": Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42)),
    ]),
}

results_rows = []
for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    val_f1 = f1_score(y_val, val_pred)
    results_rows.append({"Model": name, "Validation score": round(val_f1, 4)})

# XGBClassifier inside Pipeline with validation early stopping
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)

xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42,
)
xgb_model.fit(X_train_proc, y_train, eval_set=[(X_val_proc, y_val)], verbose=False)

xgb_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", xgb_model),
])
xgb_val_pred = xgb_pipeline.predict(X_val)
xgb_val_f1 = f1_score(y_val, xgb_val_pred)
results_rows.append({"Model": "XGBClassifier", "Validation score": round(xgb_val_f1, 4)})

oob_score_val = pipelines["RandomForestClassifier"].named_steps["clf"].oob_score_
print(f"RandomForestClassifier OOB score: {oob_score_val:.4f}")

# 2. Print predict_proba for 5 rows from LogisticRegression and compare with predict
lr_pipe = pipelines["LogisticRegression"]
sample_5 = X_val.iloc[:5]
probs_5 = lr_pipe.predict_proba(sample_5)
preds_5 = lr_pipe.predict(sample_5)

print("\nLogisticRegression predict_proba vs predict (first 5 validation rows):")
for idx in range(5):
    print(
        f"Row {idx}: P(class=0)={probs_5[idx, 0]:.4f}, "
        f"P(class=1)={probs_5[idx, 1]:.4f} -> predict={preds_5[idx]}"
    )

# 3. Print top 5 most important features from RandomForest and XGBoost
feature_names = preprocessor.get_feature_names_out()

rf_importances = pipelines["RandomForestClassifier"].named_steps["clf"].feature_importances_
top5_rf = sorted(zip(feature_names, rf_importances), key=lambda item: item[1], reverse=True)[:5]
print("\nTop 5 features - RandomForestClassifier:")
for feat, imp in top5_rf:
    print(f"  {feat}: {imp:.4f}")

xgb_importances = xgb_model.feature_importances_
top5_xgb = sorted(zip(feature_names, xgb_importances), key=lambda item: item[1], reverse=True)[:5]
print("\nTop 5 features - XGBClassifier:")
for feat, imp in top5_xgb:
    print(f"  {feat}: {imp:.4f}")

# 4. Train LinearRegression, Ridge and Lasso to predict loan_amount and compare coefficients
X_reg = X[num_cols].fillna(X[num_cols].median())
X_r_tr, X_r_va, y_r_tr, y_r_va = train_test_split(
    X_reg, y_loan_amount, test_size=0.25, random_state=42
)

scaler_reg = StandardScaler()
X_r_tr_s = scaler_reg.fit_transform(X_r_tr)
X_r_va_s = scaler_reg.transform(X_r_va)

lin_reg = LinearRegression().fit(X_r_tr_s, y_r_tr)
ridge_reg = Ridge(alpha=10.0).fit(X_r_tr_s, y_r_tr)
lasso_reg = Lasso(alpha=15000.0, max_iter=10000).fit(X_r_tr_s, y_r_tr)

coef_df = pd.DataFrame({
    "feature": num_cols,
    "LinearRegression": np.round(lin_reg.coef_, 2),
    "Ridge": np.round(ridge_reg.coef_, 2),
    "Lasso": np.round(lasso_reg.coef_, 2),
})
lasso_zero_count = int(np.sum(np.isclose(lasso_reg.coef_, 0.0)))

print("\nRegression Coefficients Comparison (predicting loan_amount):")
print(coef_df.to_string(index=False))
print(f"Lasso zero coefficients count: {lasso_zero_count}")

# 5. Run K-Means for k = 2 to 8 on numeric columns, plot elbow & silhouette scores
clust_cols = ["num_0", "num_1", "num_2"]
clust_scaled = StandardScaler().fit_transform(X[clust_cols].fillna(X[clust_cols].median()))

k_range = list(range(2, 9))
inertias = []
sil_scores = []

print("\nK-Means Silhouette Scores (k = 2 to 8):")
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    cluster_labels = km.fit_predict(clust_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(clust_scaled, cluster_labels)
    sil_scores.append(sil)
    print(f"  k={k}: inertia={km.inertia_:.2f}, silhouette={sil:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(k_range, inertias, marker="o")
ax1.set_title("Elbow Curve (Inertia)")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia")
ax1.grid(True)

ax2.plot(k_range, sil_scores, marker="s", color="teal")
ax2.set_title("Silhouette Score by k")
ax2.set_xlabel("Number of clusters (k)")
ax2.set_ylabel("Silhouette Score")
ax2.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "task3_kmeans_elbow_silhouette.png")
plt.close()

# Segment description for k=3 as an example
km_best = KMeans(n_clusters=3, n_init=10, random_state=42).fit(clust_scaled)
seg_summary = X[clust_cols].copy()
seg_summary["cluster"] = km_best.labels_
print("\nCluster Feature Means (k=3):")
print(seg_summary.groupby("cluster").mean().round(3).to_string())

# Submission table: Model | Validation score
results_df = pd.DataFrame(results_rows)
print("\nSubmission Table:")
print(results_df.to_string(index=False))