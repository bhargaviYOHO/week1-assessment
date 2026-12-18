from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

BASE_DIR = Path("data/week3/DLday5_weekly_assessment")
DATA_DIR = BASE_DIR / "data_splits"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def tune_and_evaluate(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str,
) -> tuple[Pipeline, dict]:
    X_train, y_train = train_df["text"].astype(str), train_df[target].astype(str)
    X_val, y_val = val_df["text"].astype(str), val_df[target].astype(str)

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.1, 1.0, 3.0, 10.0],
    }

    min_class_count = int(y_train.value_counts().min())
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    val_preds = best_model.predict(X_val)
    val_probs = best_model.predict_proba(X_val)

    acc = accuracy_score(y_val, val_preds)
    macro_f1 = f1_score(y_val, val_preds, average="macro")
    labels = sorted(y_val.unique())
    cm = confusion_matrix(y_val, val_preds, labels=labels)

    sorted_probs = np.sort(val_probs, axis=1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]
    y_val_arr = y_val.to_numpy()
    errors_idx = np.where(val_preds != y_val_arr)[0]

    if len(errors_idx) > 0:
        order = errors_idx[np.argsort(margins[errors_idx])]
    else:
        order = np.argsort(margins)

    top_confusing = []
    for idx in order[:10]:
        top_confusing.append(
            {
                "text": str(val_df.iloc[idx]["text"]),
                "true": str(y_val_arr[idx]),
                "pred": str(val_preds[idx]),
                "margin": round(float(margins[idx]), 3),
                "guess": "Template phrasing overlap or [ref-xxxx] token noise",
            }
        )

    return best_model, {
        "best_params": grid.best_params_,
        "cv_macro_f1": round(float(grid.best_score_), 4),
        "val_accuracy": round(float(acc), 4),
        "val_macro_f1": round(float(macro_f1), 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "top_10_confusing": top_confusing,
    }


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    cat_model, cat_report = tune_and_evaluate(train_df, val_df, "category")
    prio_model, prio_report = tune_and_evaluate(train_df, val_df, "priority")

    joblib.dump(cat_model, MODEL_DIR / "tfidf_logreg_category.joblib")
    joblib.dump(prio_model, MODEL_DIR / "tfidf_logreg_priority.joblib")

    lines = [
        "# Task 2: TF-IDF + Logistic Regression Baseline Report",
        "",
        "## Category Model",
        f"- Best params: {cat_report['best_params']}",
        f"- CV Macro F1: {cat_report['cv_macro_f1']}",
        f"- Val Accuracy: {cat_report['val_accuracy']}",
        f"- Val Macro F1: {cat_report['val_macro_f1']}",
        f"- Labels: {cat_report['labels']}",
        f"- Confusion Matrix: {cat_report['confusion_matrix']}",
        "",
        "## Priority Model",
        f"- Best params: {prio_report['best_params']}",
        f"- CV Macro F1: {prio_report['cv_macro_f1']}",
        f"- Val Accuracy: {prio_report['val_accuracy']}",
        f"- Val Macro F1: {prio_report['val_macro_f1']}",
        f"- Labels: {prio_report['labels']}",
        f"- Confusion Matrix: {prio_report['confusion_matrix']}",
        "",
        "## Top 10 Confusing Examples (Category)",
    ]
    for i, item in enumerate(cat_report["top_10_confusing"], 1):
        lines.append(
            f"{i}. true={item['true']} | pred={item['pred']} | margin={item['margin']} | "
            f"guess={item['guess']} | text=\"{item['text']}\""
        )

    lines.append("")
    lines.append("## Top 10 Confusing Examples (Priority)")
    for i, item in enumerate(prio_report["top_10_confusing"], 1):
        lines.append(
            f"{i}. true={item['true']} | pred={item['pred']} | margin={item['margin']} | "
            f"guess={item['guess']} | text=\"{item['text']}\""
        )

    report_text = "\n".join(lines) + "\n"
    (BASE_DIR / "task2_baseline_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)
    print("Saved models to:", MODEL_DIR)


if __name__ == "__main__":
    main()