import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load the diabetes dataset and split 80/20
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 2. Train LinearRegression and print the 5 largest coefficients with feature names
lin_model = LinearRegression().fit(X_train, y_train)

coef_df = pd.DataFrame({
    "feature": diabetes.feature_names,
    "LinearRegression": lin_model.coef_,
})

top5 = coef_df.reindex(
    coef_df["LinearRegression"].abs().sort_values(ascending=False).index
).head(5)

print("Top 5 largest LinearRegression coefficients (by magnitude):")
print(top5[["feature", "LinearRegression"]].to_string(index=False))

# 3. Train Ridge(alpha=1.0) and Lasso(alpha=0.1) and compare coefficients and test RMSE
ridge_model = Ridge(alpha=1.0).fit(X_train, y_train)
lasso_model = Lasso(alpha=0.1).fit(X_train, y_train)

coef_df["Ridge(alpha=1.0)"] = ridge_model.coef_
coef_df["Lasso(alpha=0.1)"] = lasso_model.coef_

print("\nCoefficient comparison across all features:")
print(coef_df.to_string(index=False))

results = []
for name, model in [
    ("LinearRegression", lin_model),
    ("Ridge(alpha=1.0)", ridge_model),
    ("Lasso(alpha=0.1)", lasso_model),
]:
  preds = model.predict(X_test)
  rmse = root_mean_squared_error(y_test, preds)
  zero_count = int(np.sum(model.coef_ == 0))
  results.append({
      "Model": name,
      "Test RMSE": round(rmse, 4),
      "Number of zero coefficients": zero_count,
  })

summary_df = pd.DataFrame(results)
print("\nModel | Test RMSE | Number of zero coefficients:")
print(summary_df.to_string(index=False))

# 4. Count how many Lasso coefficients became exactly zero and explain why
lasso_zeros = int(np.sum(lasso_model.coef_ == 0))
print(f"\nNumber of Lasso coefficients that became exactly zero: {lasso_zeros}")
print(
    "Why: Lasso uses L1 regularisation, which adds a penalty proportional to"
    " the sum of absolute weights (|w|). Because of the sharp corner at zero,"
    " optimisation shrinks weak or redundant features all the way to 0.0,"
    " performing automatic feature selection."
)

# 5. Write 3 lines on how to interpret a coefficient
print("\nHow to interpret a coefficient:")
print(
    "Line 1: A coefficient represents the expected change in the target for a"
    " one-unit increase in that feature while keeping all other features"
    " constant."
)
print(
    "Line 2: A positive coefficient indicates the target increases as the"
    " feature increases, whereas a negative coefficient indicates a decrease."
)
print(
    "Line 3: The magnitude shows the strength of the effect on that feature's"
    " scale (and Ridge/Lasso shrink coefficients to reduce overfitting)."
)