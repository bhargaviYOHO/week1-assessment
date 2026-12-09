import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import train_test_split


def best_threshold(y_true, proba, min_recall=0.80):
    """
    Return the probability threshold that achieves at least `min_recall`
    with the highest precision.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)

    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)

    # thresholds has length N-1; precisions and recalls have length N
    valid_idx = np.where(recalls[:-1] >= min_recall)[0]

    if len(valid_idx) == 0:
        # Fallback if min_recall cannot be reached
        best_idx = int(np.argmax(recalls[:-1]))
        return float(thresholds[best_idx])

    best_idx = valid_idx[int(np.argmax(precisions[valid_idx]))]
    return float(thresholds[best_idx])


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=2000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        weights=[0.95, 0.05],
        flip_y=0.01,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    model = LogisticRegression(random_state=42, max_iter=1000).fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]

    thresh = best_threshold(y_test, y_proba, min_recall=0.80)
    y_pred_custom = (y_proba >= thresh).astype(int)

    print(f"Best Threshold (>= 80% recall): {thresh:.4f}")
    print(f"Recall at threshold           : {recall_score(y_test, y_pred_custom):.4f}")
    print(f"Precision at threshold        : {precision_score(y_test, y_pred_custom):.4f}")