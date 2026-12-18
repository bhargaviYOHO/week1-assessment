from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path("data/week3/DLday5_weekly_assessment")
DATA_DIR = BASE_DIR / "data_splits"


def build_features(mode: str):
    if mode == "word_1_2":
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            stop_words="english",
        )
    if mode == "char_wb_3_5":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
        )
    if mode == "word_plus_char":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        stop_words="english",
                    ),
                ),
                (
                    "char_wb",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown feature mode: {mode}")


def evaluate_target(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str,
    mode: str,
    C: float,
) -> dict:
    X_train = train_df["text"].astype(str)
    y_train = train_df[target].astype(str)
    X_val = val_df["text"].astype(str)
    y_val = val_df[target].astype(str)

    pipe = Pipeline(
        [
            ("features", build_features(mode)),
            ("clf", LogisticRegression(C=C, max_iter=1000, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)

    return {
        "target": target,
        "features": mode,
        "C": C,
        "val_accuracy": round(float(accuracy_score(y_val, preds)), 4),
        "val_macro_f1": round(float(f1_score(y_val, preds, average="macro")), 4),
    }


def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(row[c]) for c in cols) + " |"
        for _, row in df.iterrows()
    ]
    return "\n".join([header, sep, *rows])


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    modes = ["word_1_2", "char_wb_3_5", "word_plus_char"]
    configs = [
        ("category", 0.1),
        ("priority", 10.0),
    ]

    results = []
    for target, c_val in configs:
        for mode in modes:
            results.append(evaluate_target(train_df, val_df, target, mode, c_val))

    res_df = pd.DataFrame(results)
    table_md = df_to_markdown_table(res_df)

    report_lines = [
        "# Bonus: TF-IDF Word vs Character N-Grams Comparison",
        "",
        table_md,
        "",
        "## Takeaways",
        "- `word_plus_char` combines word n-grams `(1, 2)` with `char_wb` n-grams `(3, 5)` via `FeatureUnion`.",
        "- Character n-grams help with typos, prefixes/suffixes, and ID/code patterns, though on clean synthetic templates word features already perform strongly.",
    ]
    report_text = "\n".join(report_lines) + "\n"
    (BASE_DIR / "bonus_char_ngrams_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()