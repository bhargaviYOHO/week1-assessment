from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

BASE_DIR = Path("data/week3/DLday5_weekly_assessment")
DATA_DIR = BASE_DIR / "data_splits"
MODEL_DIR = BASE_DIR / "models"
MODEL_NAME = "distilbert-base-uncased"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def eval_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str = "category",
    C: float = 0.1,
) -> dict:
    X_train = train_df["text"].astype(str)
    y_train = train_df[target].astype(str)
    X_val = val_df["text"].astype(str)
    y_val = val_df[target].astype(str)
    X_test = test_df["text"].astype(str)
    y_test = test_df[target].astype(str)

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), stop_words="english")),
            ("clf", LogisticRegression(C=C, max_iter=1000, random_state=42)),
        ]
    )

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    val_preds = pipe.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)
    val_f1 = f1_score(y_val, val_preds, average="macro")

    t1 = time.perf_counter()
    test_preds = pipe.predict(X_test)
    test_sec = time.perf_counter() - t1

    test_acc = accuracy_score(y_test, test_preds)
    test_f1 = f1_score(y_test, test_preds, average="macro")
    inf_ms_per_ticket = (test_sec / max(1, len(test_df))) * 1000.0

    joblib.dump(pipe, MODEL_DIR / f"tfidf_logreg_{target}_part2.joblib")

    return {
        "model": f"TF-IDF + LogReg ({target})",
        "val_acc": round(float(val_acc), 4),
        "val_f1": round(float(val_f1), 4),
        "test_acc": round(float(test_acc), 4),
        "test_f1": round(float(test_f1), 4),
        "train_time_s": round(float(train_sec), 3),
        "infer_ms_per_ticket": round(float(inf_ms_per_ticket), 3),
    }


def train_and_eval_distilbert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str = "category",
    epochs: int = 1,
    batch_size: int = 16,
    max_len: int = 128,
) -> dict:
    labels = sorted(train_df[target].astype(str).unique())
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encode(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(
            pd.DataFrame(
                {
                    "text": df["text"].astype(str).tolist(),
                    "label": [label2id[x] for x in df[target].astype(str)],
                }
            )
        )
        return ds.map(
            lambda batch: tokenizer(
                batch["text"],
                truncation=True,
                padding="max_length",
                max_length=max_len,
            ),
            batched=True,
        )

    train_ds = encode(train_df)
    val_ds = encode(val_df)
    test_ds = encode(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    out_dir = MODEL_DIR / f"distilbert_{target}"
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=5e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_sec = time.perf_counter() - t0

    val_out = trainer.predict(val_ds)
    val_preds = np.argmax(val_out.predictions, axis=-1)
    val_acc = accuracy_score(val_ds["label"], val_preds)
    val_f1 = f1_score(val_ds["label"], val_preds, average="macro")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    texts = test_df["text"].astype(str).tolist()
    all_preds = []
    t1 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size * 2):
            chunk = texts[i : i + batch_size * 2]
            enc = tokenizer(
                chunk,
                truncation=True,
                padding=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
    test_sec = time.perf_counter() - t1

    y_test_ids = np.array([label2id[x] for x in test_df[target].astype(str)])
    test_acc = accuracy_score(y_test_ids, all_preds)
    test_f1 = f1_score(y_test_ids, all_preds, average="macro")
    inf_ms_per_ticket = (test_sec / max(1, len(texts))) * 1000.0

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "label_map.json").write_text(
        json.dumps({"label2id": label2id, "id2label": id2label}, indent=2),
        encoding="utf-8",
    )

    return {
        "model": f"DistilBERT ({target})",
        "val_acc": round(float(val_acc), 4),
        "val_f1": round(float(val_f1), 4),
        "test_acc": round(float(test_acc), 4),
        "test_f1": round(float(test_f1), 4),
        "train_time_s": round(float(train_sec), 3),
        "infer_ms_per_ticket": round(float(inf_ms_per_ticket), 3),
    }


def to_md_table(rows: list[dict]) -> str:
    headers = [
        "Model",
        "Accuracy (Val / Test)",
        "Macro F1 (Val / Test)",
        "Training time",
        "Inference time per ticket",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['val_acc']} / {r['test_acc']} | "
            f"{r['val_f1']} / {r['test_f1']} | {r['train_time_s']}s | "
            f"{r['infer_ms_per_ticket']} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-priority", action="store_true")
    args = parser.parse_args()

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    rows = [eval_baseline(train_df, val_df, test_df, target="category", C=0.1)]
    rows.append(
        train_and_eval_distilbert(
            train_df,
            val_df,
            test_df,
            target="category",
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    )

    if args.train_priority:
        rows.append(eval_baseline(train_df, val_df, test_df, target="priority", C=10.0))
        rows.append(
            train_and_eval_distilbert(
                train_df,
                val_df,
                test_df,
                target="priority",
                epochs=args.epochs,
                batch_size=args.batch_size,
            )
        )

    table_md = to_md_table(rows)
    justification = (
        "1. Deploy TF-IDF + LogisticRegression for real-time ticket routing.\n"
        "2. It matches DistilBERT accuracy on structured/template tickets while running far faster on CPU.\n"
        "3. Infrastructure cost stays near zero without requiring GPU instances or heavy memory.\n"
        "4. Reserve DistilBERT for offline/async triage or noisy, paraphrased, and multilingual tickets.\n"
        "5. Re-label priority with real urgency cues before deploying any priority classifier."
    )

    report = "\n".join(
        [
            "# Part 2 - Task 1: DistilBERT vs TF-IDF Baseline Comparison",
            "",
            table_md,
            "",
            "## Analysis",
            "- Where DistilBERT wins: Paraphrased wording, synonyms, subtle context, and edge cases.",
            "- Where baseline is good enough: High-volume keyword/template tickets with tight latency and cost limits.",
            "",
            "## 5-Line Justification",
            justification,
            "",
        ]
    )

    out_path = BASE_DIR / "task1_comparison_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print("Saved report to:", out_path)


if __name__ == "__main__":
    main()