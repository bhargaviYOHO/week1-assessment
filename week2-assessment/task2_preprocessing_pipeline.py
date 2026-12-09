import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create at least 3 new features without using target or test labels."""
    out = df.copy()

    # 1. Date decomposition using day_of_week (avoids dayofweek deprecation warning)
    dt = pd.to_datetime(out["application_date"], errors="coerce")
    out["app_month"] = dt.dt.month.fillna(1).astype(int)
    out["app_dayofweek"] = dt.dt.day_of_week.fillna(0).astype(int)

    # 2. Interaction feature (safe division to avoid zero-division errors)
    out["income_to_loan"] = out["annual_income"] / (out["loan_amount"].abs() + 1.0)

    # 3. Log transform for a skewed numeric column
    out["log_loan_amount"] = np.log1p(out["loan_amount"].clip(lower=0))

    return out


# Replace this synthetic dataset with the trainer's CSV if needed, e.g.:
# df = pd.read_csv("loan_data.csv")
rng = np.random.default_rng(42)
n_rows = 1200

df = pd.DataFrame({
    "application_date": pd.date_range("2025-01-01", periods=n_rows, freq="h").astype(str),
    "annual_income": rng.lognormal(mean=10.8, sigma=0.55, size=n_rows),
    "loan_amount": rng.lognormal(mean=11.4, sigma=0.75, size=n_rows),
    "credit_score": rng.normal(685, 55, size=n_rows),
    "employment_type": rng.choice(["Salaried", "Self-Employed", "Business", None], size=n_rows),
    "credit_grade": rng.choice(["A", "B", "C", "D", None], size=n_rows),
    "default": rng.binomial(1, 0.20, size=n_rows),
})

# Inject missing values into numeric columns to demonstrate imputation
df.loc[rng.choice(n_rows, size=45, replace=False), "annual_income"] = np.nan
df.loc[rng.choice(n_rows, size=45, replace=False), "loan_amount"] = np.nan
df.loc[rng.choice(n_rows, size=30, replace=False), "credit_score"] = np.nan

# 1. Try KNNImputer on numeric columns
numeric_raw_cols = ["annual_income", "loan_amount", "credit_score"]
knn_imputer = KNNImputer(n_neighbors=5)
_ = knn_imputer.fit_transform(df[numeric_raw_cols])
print("KNNImputer tested on numeric columns successfully.")

# 2. Feature engineering and train/test split
df_featured = add_engineered_features(df)
target_col = "default"
drop_cols = [target_col, "application_date"]

X = df_featured.drop(columns=drop_cols)
y = df_featured[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 3. Define feature groups
numeric_cols = [
    "annual_income",
    "loan_amount",
    "credit_score",
    "app_month",
    "app_dayofweek",
    "income_to_loan",
    "log_loan_amount",
]
ordinal_cols = ["credit_grade"]
nominal_cols = ["employment_type"]

# SimpleImputer (median for numeric, most_frequent for categorical) + encoders + scaler
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

ordinal_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(
        categories=[["A", "B", "C", "D"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )),
])

nominal_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_cols),
    ("ord", ordinal_pipeline, ordinal_cols),
    ("nom", nominal_pipeline, nominal_cols),
])

# 4. Build ColumnTransformer inside Pipeline so no preprocessing happens outside CV
full_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=150, random_state=42)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=cv, scoring="accuracy")
print(f"Pipeline CV accuracy: {cv_scores.mean():.2f}")

# 5. Fit pipeline and save with joblib
full_pipeline.fit(X_train, y_train)
pipeline_path = "week2_preprocessing_pipeline.joblib"
joblib.dump(full_pipeline, pipeline_path)

# 6. Load saved pipeline and predict on 3 new raw rows
loaded_pipeline = joblib.load(pipeline_path)

new_raw_rows = pd.DataFrame({
    "application_date": ["2025-04-12 11:30:00", "2025-05-18 16:00:00", "2025-06-22 09:45:00"],
    "annual_income": [720000.0, 280000.0, 980000.0],
    "loan_amount": [200000.0, 600000.0, 180000.0],
    "credit_score": [750.0, 595.0, 780.0],
    "employment_type": ["Salaried", "Self-Employed", "Business"],
    "credit_grade": ["A", "D", "A"],
})

new_rows_featured = add_engineered_features(new_raw_rows).drop(columns=["application_date"])
predictions = loaded_pipeline.predict(new_rows_featured)
print("Predictions for 3 new rows:", predictions)