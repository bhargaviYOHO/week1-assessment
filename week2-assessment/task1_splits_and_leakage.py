import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Problem classification (Supervised vs Unsupervised)
problem_types = {
    "spam detection": "Supervised",
    "customer segmentation": "Unsupervised",
    "house price prediction": "Supervised",
    "anomaly detection": "Unsupervised",
}
print("Problem Classification:", problem_types)

# 2. 7-step ML workflow
ml_workflow_7_steps = [
    "1. Define the business problem and choose evaluation metrics.",
    "2. Collect and inspect data (EDA, missing values, class balance).",
    "3. Split data into train, validation, and test sets before preprocessing.",
    "4. Build leakage-safe preprocessing and feature engineering pipelines.",
    "5. Train baseline and candidate models.",
    "6. Tune hyperparameters and select models using validation/CV.",
    "7. Evaluate the single final model on the test set and document decisions.",
]
print("\n7-Step ML Workflow:")
for step in ml_workflow_7_steps:
    print(" ", step)

# 3. Load dataset (replace with trainer's dataset path and target column if needed)
# df = pd.read_csv("loan_data.csv")
# X = df.drop(columns=["default"])
# y = df["default"]
X, y = make_classification(
    n_samples=2000,
    n_features=12,
    n_informative=8,
    weights=[0.82, 0.18],
    random_state=42,
)
X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
y = pd.Series(y, name="default")

# 4. Split into 60% train, 20% validation, 20% test (stratified, random_state=42)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)
print(f"\nSplit shapes -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# 5. Overfitting demo with DecisionTreeClassifier
depths = [1, 3, 5, 10, None]
train_accs = []
val_accs = []

print("\nOverfitting Check (DecisionTreeClassifier):")
for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, clf.predict(X_train))
    va_acc = accuracy_score(y_val, clf.predict(X_val))
    train_accs.append(tr_acc)
    val_accs.append(va_acc)
    print(f"Depth {str(d):4s}: train {tr_acc:.2f} val {va_acc:.2f}")

plt.figure(figsize=(7, 4))
x_labels = [str(d) for d in depths]
plt.plot(x_labels, train_accs, marker="o", label="Train Accuracy")
plt.plot(x_labels, val_accs, marker="s", label="Validation Accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Train vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("task1_overfitting.png")
plt.close()

# 6. 5-fold stratified cross_val_score for LogisticRegression
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr = LogisticRegression(max_iter=1000, random_state=42)
cv_scores = cross_val_score(lr, X_train, y_train, cv=cv, scoring="accuracy")
print(f"\nCV: {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")

# 7. Data leakage demonstration: fit scaler before split vs fit on train only
scaler_leaky = StandardScaler()
X_scaled_leaky = pd.DataFrame(
    scaler_leaky.fit_transform(X), columns=X.columns, index=X.index
)
X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
    X_scaled_leaky, y, test_size=0.20, stratify=y, random_state=42
)
model_leaky = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_l, y_tr_l)
leaky_acc = accuracy_score(y_te_l, model_leaky.predict(X_te_l))

X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
scaler_clean = StandardScaler()
X_tr_c_scaled = scaler_clean.fit_transform(X_tr_c)
X_te_c_scaled = scaler_clean.transform(X_te_c)
model_clean = LogisticRegression(max_iter=1000, random_state=42).fit(
    X_tr_c_scaled, y_tr_c
)
clean_acc = accuracy_score(y_te_c, model_clean.predict(X_te_c_scaled))

print(f"\nLeaky test accuracy: {leaky_acc:.4f} | Clean test accuracy: {clean_acc:.4f}")

# 4-line explanation of the difference:
# Fitting StandardScaler on the full dataset leaks test/validation distribution stats into training.
# That leakage can make evaluation metrics artificially optimistic compared to real unseen data.
# Fitting only on the training split keeps validation and test data genuinely unseen.
# Always fit scalers and preprocessors strictly on training data (or inside CV folds).