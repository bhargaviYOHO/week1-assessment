from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class CsvDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            probs = torch.sigmoid(model(X_batch))
            preds = (probs >= 0.5).float()
            correct += (preds == y_batch).sum().item()
            total += y_batch.numel()
    return correct / max(total, 1)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_breast_cancer(as_frame=True)
    df: pd.DataFrame = data.frame
    X = df.drop(columns=["target"]).values
    y = df["target"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    train_ds = CsvDataset(X_train_s, y_train)
    val_ds = CsvDataset(X_val_s, y_val)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = MLP(in_features=X_train_s.shape[1], hidden_dim=32, dropout=0.2).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {param_count:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_acc = 0.0
    best_epoch = 0
    patience = 8
    no_improve = 0
    ckpt_path = Path("mlp_breast_cancer.pt")

    for epoch in range(1, 41):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * X_batch.size(0)

        train_loss = running_loss / len(train_ds)
        val_acc = evaluate_accuracy(model, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    print(f"Best val accuracy {best_val_acc:.4f} at epoch {best_epoch}")

    # Reload into a fresh model in eval mode and prove accuracy is identical
    reloaded = MLP(in_features=X_train_s.shape[1], hidden_dim=32, dropout=0.2).to(device)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=device))
    reloaded.eval()
    reloaded_acc = evaluate_accuracy(reloaded, val_loader, device)
    assert abs(reloaded_acc - best_val_acc) < 1e-6, "Reloaded accuracy mismatch!"
    print(f"Reloaded model accuracy: {reloaded_acc:.4f} (identical)")

    # Compare with scikit-learn LogisticRegression
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_s, y_train)
    lr_acc = accuracy_score(y_val, clf.predict(X_val_s))
    print(f"LogisticRegression val accuracy: {lr_acc:.4f}")


if __name__ == "__main__":
    main()