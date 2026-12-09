from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# 1. Create an imbalanced dataset (95% class 0, 5% class 1)
X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.95, 0.05],
    flip_y=0.01,
    random_state=42,
)

# Stratified split preserves the 95:5 ratio in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# 2. Majority-class baseline model (always predicts class 0)
majority_clf = DummyClassifier(strategy="most_frequent", random_state=42)
majority_clf.fit(X_train, y_train)
y_pred_maj = majority_clf.predict(X_test)

acc_maj = accuracy_score(y_test, y_pred_maj)
prec_maj = precision_score(y_test, y_pred_maj, zero_division=0)
rec_maj = recall_score(y_test, y_pred_maj, zero_division=0)
f1_maj = f1_score(y_test, y_pred_maj, zero_division=0)

print(
    f"Majority-class model: accuracy {acc_maj:.2f}, precision {prec_maj:.2f}, "
    f"recall {rec_maj:.2f}, F1 {f1_maj:.2f}"
)

# 3. Default LogisticRegression model
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)

print("\n--- Default LogisticRegression ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print("\nClassification Report:\n", classification_report(y_test, y_pred_lr, zero_division=0))

# 4. LogisticRegression with class_weight='balanced'
log_reg_bal = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
log_reg_bal.fit(X_train, y_train)
y_pred_bal = log_reg_bal.predict(X_test)

print("--- LogisticRegression (class_weight='balanced') ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_bal))
print("\nClassification Report:\n", classification_report(y_test, y_pred_bal, zero_division=0))

rec_lr = recall_score(y_test, y_pred_lr, zero_division=0)
f1_lr = f1_score(y_test, y_pred_lr, zero_division=0)
rec_bal = recall_score(y_test, y_pred_bal, zero_division=0)
f1_bal = f1_score(y_test, y_pred_bal, zero_division=0)

print(f"Recall change: {rec_lr:.2f} -> {rec_bal:.2f}")
print(f"F1 change:     {f1_lr:.2f} -> {f1_bal:.2f}")