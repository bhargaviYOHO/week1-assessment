from contextlib import asynccontextmanager
import os
from pathlib import Path
import time

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
)

MODEL_NAME = "distilbert-base-uncased"
BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "distilbert_feedback_model"
OUTPUT_MD = BASE_DIR / "task4_comparison_table.md"

BERT_VS_GPT_NOTES = [
    "1. BERT uses a bidirectional encoder architecture that attends to both left and right tokens simultaneously.",
    "2. GPT uses a causal (left-to-right) decoder architecture trained for autoregressive next-token prediction.",
    "3. Encoder models like DistilBERT excel at classification, NER, and semantic similarity where full context matters.",
    "4. Decoder models excel at open-ended generation, summarisation, and instruction following.",
    "5. For customer feedback classification on a budget, DistilBERT/BERT is preferred for lower latency and serving cost.",
]


def make_feedback_data(n_per_class: int = 120):
    templates = {
        0: ("billing", "double charged on my card bill"),
        1: ("technical", "app freezes when uploading receipts"),
        2: ("delivery", "shipment is delayed past promised date"),
    }
    texts, labels = [], []
    for label_id, (_, phrase) in templates.items():
        for i in range(n_per_class):
            texts.append(f"{phrase} (ref {i})")
            labels.append(label_id)
    return texts, labels


class FeedbackDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def run_training_and_comparison():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 1. Tokenizer output for 2 sentences
    sample_two = [
        "I was charged twice for my subscription.",
        "The app crashes whenever I export PDFs.",
    ]
    enc = tokenizer(sample_two, padding=True, truncation=True)
    tok_lines = []
    for i, sent in enumerate(sample_two):
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][i])
        print(f"\nSentence {i + 1}: {sent}")
        print("Tokens:", tokens)
        print("Input IDs:", enc["input_ids"][i])
        print("Attention Mask:", enc["attention_mask"][i])
        tok_lines.append(
            f"- Sentence {i + 1}: `{sent}`\n"
            f"  - Tokens: `{tokens}`\n"
            f"  - Input IDs: `{enc['input_ids'][i]}`\n"
            f"  - Attention Mask: `{enc['attention_mask'][i]}`"
        )

    # 2. Sentiment & NER pipelines on 3 sentences each
    device_idx = 0 if torch.cuda.is_available() else -1
    sentiment_pipe = pipeline("sentiment-analysis", device=device_idx)
    ner_pipe = pipeline("ner", aggregation_strategy="simple", device=device_idx)

    sentiment_sents = [
        "Customer support resolved my refund within five minutes.",
        "Worst billing experience ever with my credit card.",
        "The new dashboard update is decent and fast.",
    ]
    ner_sents = [
        "Rahul visited Bengaluru and met the HDFC support lead.",
        "Priya ordered from Mumbai using Google Pay on Monday.",
        "Ananya contacted Microsoft regarding an Azure outage.",
    ]

    sent_results = sentiment_pipe(sentiment_sents)
    ner_results = ner_pipe(ner_sents)
    print("\nSentiment pipeline:", sent_results)
    print("NER pipeline:", ner_results)

    # 3. Dataset split
    texts, labels = make_feedback_data(n_per_class=120)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # 4. TF-IDF + LogisticRegression baseline
    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
    X_tr_v = vec.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000).fit(X_tr_v, y_train)
    tfidf_train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    tfidf_preds = clf.predict(vec.transform(X_test))
    tfidf_inf_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0
    tfidf_acc = accuracy_score(y_test, tfidf_preds)
    tfidf_f1 = f1_score(y_test, tfidf_preds, average="macro")

    # 5. Fine-tune distilbert-base-uncased
    train_enc = tokenizer(list(X_train), truncation=True, padding=True, max_length=64)
    test_enc = tokenizer(list(X_test), truncation=True, padding=True, max_length=64)
    train_ds = FeedbackDataset(train_enc, list(y_train))
    test_ds = FeedbackDataset(test_enc, list(y_test))

    label_names = ["billing", "technical", "delivery"]
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label={i: name for i, name in enumerate(label_names)},
        label2id={name: i for i, name in enumerate(label_names)},
    )

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(y_true, preds),
            "macro_f1": f1_score(y_true, preds, average="macro"),
        }

    args = TrainingArguments(
        output_dir=str(BASE_DIR / "trainer_out"),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        logging_strategy="no",
        save_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    bert_train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    metrics = trainer.evaluate()
    bert_inf_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)

    table_md = (
        "| Model | Accuracy | Macro F1 | Training Time (s) | Inference Time / sample (ms) |\n"
        "|---|---:|---:|---:|---:|\n"
        f"| TF-IDF + LogisticRegression | {tfidf_acc:.4f} | {tfidf_f1:.4f} | {tfidf_train_s:.2f} | {tfidf_inf_ms:.2f} |\n"
        f"| DistilBERT (fine-tuned) | {metrics['eval_accuracy']:.4f} | {metrics['eval_macro_f1']:.4f} | {bert_train_s:.2f} | {bert_inf_ms:.2f} |\n"
    )
    print("\n" + table_md)
    print("\n".join(BERT_VS_GPT_NOTES))

    report_content = (
        "# Task 4 Output Report\n\n"
        "## Tokenizer Output\n"
        + "\n".join(tok_lines)
        + "\n\n## Comparison Table\n"
        + table_md
        + "\n## BERT vs GPT\n"
        + "\n".join(BERT_VS_GPT_NOTES)
        + "\n"
    )
    OUTPUT_MD.write_text(report_content, encoding="utf-8")
    print(f"\nSaved output report to: {OUTPUT_MD}")


# FastAPI serving (loads saved model once on startup)
_api_tokenizer = None
_api_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _api_tokenizer, _api_model
    source = str(SAVE_DIR) if SAVE_DIR.is_dir() else MODEL_NAME
    _api_tokenizer = AutoTokenizer.from_pretrained(source)
    _api_model = AutoModelForSequenceClassification.from_pretrained(source).to(_device)
    _api_model.eval()
    yield


app = FastAPI(title="Feedback Classifier API", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty or whitespace")
        return v


class PredictResponse(BaseModel):
    label: str
    confidence: float


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _api_model is None or _api_tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    inputs = _api_tokenizer(
        req.text, return_tensors="pt", truncation=True, padding=True
    ).to(_device)
    with torch.no_grad():
        probs = torch.softmax(_api_model(**inputs).logits, dim=-1)[0]
    idx = int(torch.argmax(probs).item())
    label = _api_model.config.id2label.get(idx, str(idx))
    return PredictResponse(label=label, confidence=round(float(probs[idx].item()), 4))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_training_and_comparison()