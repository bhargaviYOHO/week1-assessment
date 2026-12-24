"""Week 4 - Day 2 (Second Half): Transformers vs RNNs (Task - 2)."""

from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn


def make_sorted_dataset(n_samples: int = 1200, seq_len: int = 6, seed: int = 42):
    """Generate synthetic digit sequences and binary label: 1 if non-decreasing (sorted)."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 10, size=(n_samples, seq_len))
    y = np.all(np.diff(X, axis=1) >= 0, axis=1).astype(np.float32)
    return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.float32)


class TinyLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int = 10, d_model: int = 32, hidden_size: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(d_model, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        return self.fc(out[:, -1, :]).squeeze(-1)


class TinyTransformerEncoderClassifier(nn.Module):
    def __init__(self, vocab_size: int = 10, seq_len: int = 6, d_model: int = 32, nhead: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.encoder(self.tok_emb(x) + self.pos_emb(positions))
        return self.fc(h.mean(dim=1)).squeeze(-1)


def train_and_eval(model: nn.Module, X_tr, y_tr, X_te, y_te, epochs: int = 35, lr: float = 1e-2):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(X_te)) >= 0.5).float()
        acc = (preds == y_te).float().mean().item()
        final_loss = criterion(model(X_te), y_te).item()
    return acc, final_loss, elapsed


def main() -> None:
    torch.manual_seed(42)
    X, y = make_sorted_dataset(n_samples=1200, seq_len=6, seed=42)
    split = 960
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]

    lstm = TinyLSTMClassifier()
    transformer = TinyTransformerEncoderClassifier()

    lstm_acc, lstm_loss, lstm_time = train_and_eval(lstm, X_tr, y_tr, X_te, y_te)
    tr_acc, tr_loss, tr_time = train_and_eval(transformer, X_tr, y_tr, X_te, y_te)

    manager_explanation = (
        "ChatGPT-style models write by predicting one small piece of text—called a token—at a time, "
        "much like completing a sentence one word at a time rather than drafting a whole memo at once. "
        "First, your prompt is split into tokens and turned into numbers. Next, the model uses attention "
        "to weigh which earlier words matter most—for example, linking a pronoun back to a customer name or "
        "policy rule. It then scores every candidate next token in its vocabulary and picks one based on "
        "probability and creativity settings. That chosen token is appended to the conversation, and the "
        "cycle repeats until the answer finishes. For a manager, this explains two practical realities: "
        "longer prompts and longer answers take more compute and time, and clear context up front guides "
        "every subsequent step toward accurate, reliable results."
    )

    reasons_4 = [
        "1. Parallelism: Self-attention processes all tokens simultaneously during training instead of stepping sequentially.",
        "2. Long-range attention: Any token can directly attend to any other token in one hop, shortening dependency paths.",
        "3. Scaling: Transformer blocks scale predictably with more parameters, data, and GPU/TPU compute.",
        "4. Transfer learning: Large pretrained backbones adapt efficiently to downstream tasks via fine-tuning or prompting.",
    ]

    vanishing_4 = [
        "1. Backpropagation through time multiplies gradient matrices across many sequential steps.",
        "2. When singular values are below 1, gradients shrink exponentially before reaching early layers.",
        "3. Early weights receive almost no update signal, hurting learning over long sequences.",
        "4. Transformers reduce this bottleneck using residual connections and direct attention shortcuts.",
    ]

    report_lines = [
        "Week 4 - Day 2 (Second Half) | Task 2: Transformers vs RNNs Output",
        "=" * 64,
        "Toy Task: Binary classification of whether a 6-digit sequence is sorted (non-decreasing).",
        "Dataset: 1200 samples (960 train / 240 test), epochs=35, lr=0.01",
        "",
        "Comparison Results:",
        f"  nn.LSTM (1 layer, hidden=32)          -> Accuracy: {lstm_acc:.4f} | Test Loss: {lstm_loss:.4f} | Time: {lstm_time:.4f}s",
        f"  nn.TransformerEncoder (2 layers, d=32)-> Accuracy: {tr_acc:.4f} | Test Loss: {tr_loss:.4f} | Time: {tr_time:.4f}s",
        "",
        "4 Reasons Transformers Replaced RNNs:",
        *reasons_4,
        "",
        "Vanishing Gradient Problem (4 lines):",
        *vanishing_4,
        "",
        "150-Word Explanation for a Non-Technical Manager:",
        manager_explanation,
    ]
    report = "\n".join(report_lines)

    base_dir = Path(__file__).resolve().parent
    out_file = base_dir / "task2_transformers_vs_rnns_output.txt"
    out_file.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved output file: {out_file}")


if __name__ == "__main__":
    main()