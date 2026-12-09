import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target

# 1. 5-fold cross-validation on LogisticRegression
clf = LogisticRegression(max_iter=5000, random_state=42)
scores_raw = cross_val_score(clf, X, y, cv=5)
print("1. LogisticRegression (cv=5) scores:", np.round(scores_raw, 4))
print(f"   Mean: {scores_raw.mean():.4f} | Std: {scores_raw.std():.4f}")

# 2. Leakage: fit StandardScaler on ENTIRE dataset BEFORE splitting/CV
X_scaled_leaky = StandardScaler().fit_transform(X)
scores_leaky = cross_val_score(
    LogisticRegression(max_iter=5000, random_state=42),
    X_scaled_leaky,
    y,
    cv=5,
)
print("\n2. Leaky (StandardScaler fit on full data before CV):")
print("   Scores:", np.round(scores_leaky, 4))
print(f"   Mean: {scores_leaky.mean():.4f} | Std: {scores_leaky.std():.4f}")

# 3. Proper way: Pipeline fits StandardScaler on each training fold only
pipe_clean = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)
)
scores_clean = cross_val_score(pipe_clean, X, y, cv=5)
print("\n3. Clean Pipeline (StandardScaler fit inside each train fold):")
print("   Scores:", np.round(scores_clean, 4))
print(f"   Mean: {scores_clean.mean():.4f} | Std: {scores_clean.std():.4f}")

# 4. Classify problem types
print("\n4. Supervised vs Unsupervised:")
print("   - Spam detection: Supervised")
print("   - Customer segmentation: Unsupervised")
print("   - House price prediction: Supervised")
print("   - Anomaly detection: Unsupervised")

# 5. ML Workflow in own words
print("\n5. ML Workflow:")
print(
    "   collect -> clean -> split -> train -> evaluate -> improve -> deploy: "
    "collect relevant data, clean missing/noisy entries, split data properly "
    "without leakage, train the model on training data, evaluate on unseen "
    "validation/test data, improve features or model hyperparameters, and "
    "deploy to production with ongoing monitoring."
)