from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load wine dataset and split 80/20 (stratified)
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Train DecisionTreeClassifier with criterion='gini' and 'entropy'
clf_gini = DecisionTreeClassifier(criterion="gini", random_state=42).fit(
    X_train, y_train
)
clf_entropy = DecisionTreeClassifier(criterion="entropy", random_state=42).fit(
    X_train, y_train
)

acc_gini = accuracy_score(y_test, clf_gini.predict(X_test))
acc_entropy = accuracy_score(y_test, clf_entropy.predict(X_test))

print("=== Criterion Comparison (Test Accuracy) ===")
print(f"Gini test accuracy:    {acc_gini:.4f}")
print(f"Entropy test accuracy: {acc_entropy:.4f}")

# 3. Tune max_depth and min_samples_leaf and show the best combination
best_combo = None
for crit in ["gini", "entropy"]:
    for depth in [1, 2, 3, 4, 5, None]:
        for min_leaf in [1, 2, 3, 5, 10]:
            model = DecisionTreeClassifier(
                criterion=crit,
                max_depth=depth,
                min_samples_leaf=min_leaf,
                random_state=42,
            ).fit(X_train, y_train)
            tr_acc = accuracy_score(y_train, model.predict(X_train))
            te_acc = accuracy_score(y_test, model.predict(X_test))
            if best_combo is None or (te_acc, tr_acc) > (
                best_combo["test_acc"],
                best_combo["train_acc"],
            ):
                best_combo = {
                    "criterion": crit,
                    "max_depth": depth,
                    "min_samples_leaf": min_leaf,
                    "train_acc": round(tr_acc, 4),
                    "test_acc": round(te_acc, 4),
                }

print("\n=== Best Hyperparameter Combination ===")
print(best_combo)

# 4. Fit max_depth=3 tree, save plot, and print plain-word explanation of first two splits
viz_tree = DecisionTreeClassifier(
    criterion="gini", max_depth=3, random_state=42
).fit(X_train, y_train)

out_dir = Path(__file__).resolve().parent
tree_img_path = out_dir / "week2_decision_tree_wine.png"

plt.figure(figsize=(18, 9))
plot_tree(
    viz_tree,
    max_depth=3,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Decision Tree on Wine Dataset (max_depth=3)")
plt.tight_layout()
plt.savefig(tree_img_path, dpi=150)
plt.close()

tree_ = viz_tree.tree_
root_feat = wine.feature_names[tree_.feature[0]]
root_thresh = tree_.threshold[0]
left_id = tree_.children_left[0]
right_id = tree_.children_right[0]

print("\n=== First Two Splits (Plain Words) ===")
print(
    f"1. Root split: Checks if '{root_feat}' <= {root_thresh:.2f}. "
    f"Wines matching this go left; higher values go right."
)
if tree_.feature[left_id] >= 0:
    l_feat = wine.feature_names[tree_.feature[left_id]]
    l_thresh = tree_.threshold[left_id]
    print(
        f"2a. Left child split: Among wines with '{root_feat}' <= {root_thresh:.2f}, "
        f"it checks '{l_feat}' <= {l_thresh:.2f} to separate classes further."
    )
if tree_.feature[right_id] >= 0:
    r_feat = wine.feature_names[tree_.feature[right_id]]
    r_thresh = tree_.threshold[right_id]
    print(
        f"2b. Right child split: Among wines with '{root_feat}' > {root_thresh:.2f}, "
        f"it checks '{r_feat}' <= {r_thresh:.2f} to separate classes further."
    )

# 5. Top 5 & full feature importance table
feat_imp_df = (
    pd.DataFrame({
        "feature": wine.feature_names,
        "importance": clf_gini.feature_importances_,
    })
    .sort_values(by="importance", ascending=False)
    .reset_index(drop=True)
)
feat_imp_df["importance"] = feat_imp_df["importance"].round(4)

print("\n=== Top 5 Most Important Features ===")
print(feat_imp_df.head(5).to_string(index=False))

print("\n=== Feature Importance Table (All Features) ===")
print(feat_imp_df.to_string(index=False))

# 6. Explain Gini impurity in 3 lines
print("\n=== Gini Impurity (3 Lines) ===")
print(
    "Line 1: Gini impurity measures how mixed the classes are inside a node "
    "(probability of misclassifying a random sample)."
)
print(
    "Line 2: A score of 0 means all samples in that node belong to one class "
    "(pure), while higher scores mean more class mixing."
)
print(
    "Line 3: Decision trees choose splits that give the largest drop in "
    "weighted Gini impurity."
)

print(f"\nSaved tree image to: {tree_img_path}")