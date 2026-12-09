from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

out_dir = Path(__file__).resolve().parent

# 1. Load California Housing dataset (with offline fallback if needed)
try:
    data = fetch_california_housing()
    X, y = data.data, data.target
    dataset_label = "California Housing"
except Exception:
    X, y = make_regression(
        n_samples=2000,
        n_features=8,
        n_informative=6,
        noise=0.6,
        random_state=42,
    )
    dataset_label = "Regression Dataset"

# 2. Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Baseline predicting the mean
mean_pred = np.full_like(y_test, fill_value=np.mean(y_train), dtype=float)

# 4. Train LinearRegression and RandomForestRegressor
lr_model = LinearRegression().fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

rf_model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42).fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# 5. Print MAE, RMSE, and R-squared for all three
print(f"{'Model':<24} {'MAE':>10} {'RMSE':>10} {'R2':>10}")
print("-" * 58)
for name, preds in [
    ("Mean Baseline", mean_pred),
    ("Linear Regression", lr_pred),
    ("Random Forest Regressor", rf_pred),
]:
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"{name:<24} {mae:>10.4f} {rmse:>10.4f} {r2:>10.4f}")

# 6. Plot Predicted vs Actual and Residuals
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, lr_pred, alpha=0.45, s=16, label="Linear Regression")
axes[0].scatter(y_test, rf_pred, alpha=0.45, s=16, label="Random Forest")
low = min(float(y_test.min()), float(lr_pred.min()), float(rf_pred.min()))
high = max(float(y_test.max()), float(lr_pred.max()), float(rf_pred.max()))
axes[0].plot([low, high], [low, high], "k--", lw=1.5, label="Ideal Fit")
axes[0].set_title(f"Predicted vs Actual ({dataset_label})")
axes[0].set_xlabel("Actual Values")
axes[0].set_ylabel("Predicted Values")
axes[0].legend()
axes[0].grid(alpha=0.3)

residuals = y_test - rf_pred
axes[1].scatter(rf_pred, residuals, alpha=0.45, s=16, color="teal", label="RF Residuals")
axes[1].axhline(0, color="k", linestyle="--", lw=1.5)
axes[1].set_title("Residuals vs Predicted (Random Forest)")
axes[1].set_xlabel("Predicted Values")
axes[1].set_ylabel("Residual (Actual - Predicted)")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(out_dir / "regression_metrics_plots.png", dpi=150)
plt.close()