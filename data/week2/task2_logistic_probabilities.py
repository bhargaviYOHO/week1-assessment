import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Binary LogisticRegression on breast cancer dataset
bc = load_breast_cancer()
X_bc_tr, X_bc_te, y_bc_tr, y_bc_te = train_test_split(
    bc.data, bc.target, test_size=0.20, random_state=42, stratify=bc.target
)

bc_model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
)
bc_model.fit(X_bc_tr, y_bc_tr)

bc_preds = bc_model.predict(X_bc_te)
bc_acc = accuracy_score(y_bc_te, bc_preds)
print(f"Breast Cancer Test Accuracy: {bc_acc:.4f}")

# 2. First 5 test rows probabilities vs predict
probs_5 = bc_model.predict_proba(X_bc_te[:5])
preds_5 = bc_preds[:5]
comp_df = pd.DataFrame({
    "Row": [0, 1, 2, 3, 4],
    "Prob_Class0(malignant)": np.round(probs_5[:, 0], 4),
    "Prob_Class1(benign)": np.round(probs_5[:, 1], 4),
    "Pred_0.5": preds_5,
    "True_Label": y_bc_te[:5],
})
print("\nFirst 5 test rows (predict_proba vs predict at 0.5):")
print(comp_df.to_string(index=False))

# 3. Change decision threshold from 0.5 to 0.3
pos_probs = bc_model.predict_proba(X_bc_te)[:, 1]
preds_05 = (pos_probs >= 0.5).astype(int)
preds_03 = (pos_probs >= 0.3).astype(int)

changed_indices = np.where(preds_05 != preds_03)[0]
print(f"\nPositive predictions at threshold 0.5: {int(preds_05.sum())}")
print(f"Positive predictions at threshold 0.3: {int(preds_03.sum())}")
print(f"Number of test rows that changed prediction: {len(changed_indices)}")

if len(changed_indices) > 0:
  changed_df = pd.DataFrame({
      "Test_Idx": changed_indices,
      "Prob_Class1": np.round(pos_probs[changed_indices], 4),
      "Pred@0.5": preds_05[changed_indices],
      "Pred@0.3": preds_03[changed_indices],
      "True_Label": y_bc_te[changed_indices],
  })
  print("Rows whose prediction changed:")
  print(changed_df.to_string(index=False))

# 4. Multi-class LogisticRegression on iris and probability table for 3 flowers
iris = load_iris()
X_ir_tr, X_ir_te, y_ir_tr, y_ir_te = train_test_split(
    iris.data, iris.target, test_size=0.20, random_state=42, stratify=iris.target
)

iris_model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
)
iris_model.fit(X_ir_tr, y_ir_tr)
iris_acc = accuracy_score(y_ir_te, iris_model.predict(X_ir_te))

iris_probs_3 = iris_model.predict_proba(X_ir_te[:3])
iris_preds_3 = iris_model.predict(X_ir_te[:3])

flower_table = pd.DataFrame(
    np.round(iris_probs_3, 4),
    columns=[f"P({name})" for name in iris.target_names],
)
flower_table.insert(0, "Flower", [1, 2, 3])
flower_table["Predicted_Class"] = [iris.target_names[c] for c in iris_preds_3]
flower_table["True_Class"] = [iris.target_names[c] for c in y_ir_te[:3]]

print(f"\nIris Test Accuracy: {iris_acc:.4f}")
print("Probability table for 3 flowers:")
print(flower_table.to_string(index=False))

# 5. Explain in 3 lines why probabilities are more useful than only a class label
print("\nWhy probabilities are more useful than only a class label:")
print(
    "Line 1: Probabilities show model confidence (for example, 0.98 vs 0.53),"
    " helping distinguish clear cases from borderline ones."
)
print(
    "Line 2: They let you adjust the decision threshold (such as from 0.5 to"
    " 0.3) when false negatives or false positives carry different costs."
)
print(
    "Line 3: In multi-class problems, they reveal the runner-up class"
    " likelihood rather than hiding everything behind a single label."
)