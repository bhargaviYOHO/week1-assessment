from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


def resolve_csv_path() -> Path | None:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "breast_cancer.csv",
        base_dir / "data.csv",
        base_dir.parent / "data.csv",
        base_dir.parent.parent / "data.csv",
        Path.cwd() / "data.csv",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p

    csv_in_dir = sorted(base_dir.glob("*.csv"))
    if csv_in_dir:
        return csv_in_dir[0]

    return None


class CsvDataset(Dataset):
    def __init__(self, csv_path: str | Path | None = None, label_col: str = "target"):
        resolved = Path(csv_path) if csv_path else resolve_csv_path()

        if resolved is not None and resolved.exists():
            df = pd.read_csv(resolved)
            drop_cols = [c for c in df.columns if c.lower() in {"id", "unnamed: 0"}]
            if drop_cols:
                df = df.drop(columns=drop_cols)

            if label_col in df.columns:
                y_series = df[label_col]
                X_df = df.drop(columns=[label_col])
            else:
                y_series = df.iloc[:, -1]
                X_df = df.iloc[:, :-1]

            if y_series.dtype == object or str(y_series.dtype) == "category":
                y_encoded = pd.factorize(y_series)[0]
            else:
                y_encoded = y_series.to_numpy()

            self.features = torch.tensor(X_df.to_numpy(dtype="float32"), dtype=torch.float32)
            self.labels = torch.tensor(y_encoded, dtype=torch.long)
        else:
            from sklearn.datasets import load_breast_cancer

            data = load_breast_cancer(as_frame=True)
            df = data.frame.copy()
            df.rename(columns={"target": label_col}, inplace=True)
            out_csv = Path(__file__).resolve().parent / "breast_cancer.csv"
            df.to_csv(out_csv, index=False)

            X_df = df.drop(columns=[label_col])
            y_encoded = df[label_col].to_numpy()
            self.features = torch.tensor(X_df.to_numpy(dtype="float32"), dtype=torch.float32)
            self.labels = torch.tensor(y_encoded, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


class MLP(nn.Module):
    def __init__(self, input_dim: int = 30, hidden_dim: int = 64, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_accuracy(model: nn.Module, loader: DataLoader, mean: torch.Tensor, std: torch.Tensor) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_norm = (x_batch - mean) / std
            logits = model(x_norm)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
    return correct / total if total > 0 else 0.0


def predict(
    features,
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[int, float]:
    """Return (predicted_label, probability_of_predicted_class) for a single row."""
    model.eval()
    x_tensor = torch.as_tensor(features, dtype=torch.float32)
    if x_tensor.ndim == 1:
        x_tensor = x_tensor.unsqueeze(0)

    x_norm = (x_tensor - mean) / std
    with torch.no_grad():
        logits = model(x_norm)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    return int(pred_idx.item()), float(conf.item())


def main():
    torch.manual_seed(42)

    dataset = CsvDataset(label_col="target")
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    # Compute train-only feature mean & std to prevent validation leakage
    train_indices = train_dataset.indices
    train_X = dataset.features[train_indices]
    mean = train_X.mean(dim=0)
    std = train_X.std(dim=0)
    std = torch.where(std == 0, torch.ones_like(std), std)

    input_dim = dataset.features.shape[1]
    num_classes = int(dataset.labels.max().item()) + 1

    model = MLP(input_dim=input_dim, hidden_dim=64, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 30
    lines = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_norm = (x_batch - mean) / std
            optimizer.zero_grad()
            logits = model(x_norm)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y_batch.size(0)

        val_acc = evaluate_accuracy(model, val_loader, mean, std)
        if epoch in {1, 10, 20, 30}:
            avg_loss = running_loss / len(train_dataset)
            msg = f"Epoch {epoch:02d}/{epochs} | loss: {avg_loss:.4f} | val_acc: {val_acc:.4f}"
            lines.append(msg)

    acc_before_save = evaluate_accuracy(model, val_loader, mean, std)

    model_path = Path(__file__).resolve().parent / "model.pt"
    torch.save(model.state_dict(), model_path)

    # Create a brand-new model instance and load saved weights
    loaded_model = MLP(input_dim=input_dim, hidden_dim=64, num_classes=num_classes)
    loaded_model.load_state_dict(torch.load(model_path, weights_only=True))
    loaded_model.eval()

    acc_after_load = evaluate_accuracy(loaded_model, val_loader, mean, std)

    lines.append(f"Validation Accuracy before saving : {acc_before_save:.6f}")
    lines.append(f"Validation Accuracy after loading  : {acc_after_load:.6f}")
    lines.append(f"Identical accuracy confirmed       : {acc_before_save == acc_after_load}")

    # Test single-row inference with predict(features)
    sample_row = dataset.features[0]
    pred_label, pred_prob = predict(sample_row, loaded_model, mean, std)
    lines.append(f"Sample prediction -> label: {pred_label}, probability: {pred_prob:.4f}")

    output_text = "\n".join(lines) + "\n"
    print(output_text, end="")

    output_file = Path(__file__).resolve().parent / "task2_save_load_model_output.txt"
    output_file.write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()