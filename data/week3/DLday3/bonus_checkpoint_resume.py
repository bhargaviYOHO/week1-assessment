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


def evaluate_accuracy(
    model: nn.Module, loader: DataLoader, mean: torch.Tensor, std: torch.Tensor
) -> float:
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


def train_epochs(
    start_epoch: int,
    end_epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    mean: torch.Tensor,
    std: torch.Tensor,
    log_lines: list[str],
):
    last_val_acc = 0.0
    for epoch in range(start_epoch, end_epoch + 1):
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
        last_val_acc = val_acc
        if epoch in {1, 15, 16, 30}:
            avg_loss = running_loss / len(train_loader.dataset)
            log_lines.append(
                f"Epoch {epoch:02d}/{end_epoch} | loss: {avg_loss:.4f} | val_acc: {val_acc:.4f}"
            )
    return last_val_acc


def main():
    torch.manual_seed(42)
    base_dir = Path(__file__).resolve().parent
    checkpoint_path = base_dir / "checkpoint.pt"

    dataset = CsvDataset(label_col="target")
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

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

    lines = ["--- Phase 1: Train epochs 1 to 15 ---"]
    val_acc_15 = train_epochs(
        start_epoch=1,
        end_epoch=15,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        mean=mean,
        std=std,
        log_lines=lines,
    )

    torch.save(
        {
            "epoch": 15,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc_15,
        },
        checkpoint_path,
    )
    lines.append(f"Saved full checkpoint at epoch 15 -> {checkpoint_path.name}")

    # Fresh model & optimizer to simulate resuming from a saved checkpoint
    resumed_model = MLP(input_dim=input_dim, hidden_dim=64, num_classes=num_classes)
    resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=1e-3)

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    resumed_model.load_state_dict(checkpoint["model_state_dict"])
    resumed_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1

    resumed_val_acc = evaluate_accuracy(resumed_model, val_loader, mean, std)
    lines.append(
        f"Resumed from epoch {checkpoint['epoch']} | "
        f"checkpoint val_acc: {checkpoint['val_acc']:.4f} | "
        f"loaded val_acc: {resumed_val_acc:.4f}"
    )

    lines.append("--- Phase 2: Resume training epochs 16 to 30 ---")
    final_val_acc = train_epochs(
        start_epoch=start_epoch,
        end_epoch=30,
        model=resumed_model,
        optimizer=resumed_optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        mean=mean,
        std=std,
        log_lines=lines,
    )
    lines.append(f"Final validation accuracy after epoch 30: {final_val_acc:.4f}")

    output_text = "\n".join(lines) + "\n"
    print(output_text, end="")

    output_file = base_dir / "bonus_checkpoint_resume_output.txt"
    output_file.write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()