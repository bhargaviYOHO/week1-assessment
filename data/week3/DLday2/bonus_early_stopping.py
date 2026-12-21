from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


class BreastCancerMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 32, dropout_p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_dir = Path(__file__).resolve().parent
    output_file = base_dir / "bonus_early_stopping_output.txt"
    weights_file = base_dir / "best_breast_cancer_mlp.pt"

    # 1. Load, split, scale, and convert to tensors
    data = load_breast_cancer()
    X, y = data.data, data.target.astype(np.float32)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=seed
    )

    scaler = StandardScaler()
    X_train_t = torch.from_numpy(scaler.fit_transform(X_train).astype(np.float32))
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(scaler.transform(X_val).astype(np.float32))
    y_val_t = torch.from_numpy(y_val)
    X_test_t = torch.from_numpy(scaler.transform(X_test).astype(np.float32))

    # 2. Model, loss, optimizer, early stopping settings
    model = BreastCancerMLP(in_features=X_train_t.shape[1], hidden_dim=32, dropout_p=0.2)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    max_epochs = 100
    patience = 10
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    logs: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        logs.append(msg)

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = (val_preds == y_val_t).float().mean().item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "epoch": best_epoch,
                    "val_loss": best_val_loss,
                    "val_acc": val_acc,
                    "model_state_dict": model.state_dict(),
                },
                weights_file,
            )
            status = "saved best"
        else:
            no_improve += 1
            status = f"no improve ({no_improve}/{patience})"

        log(
            f"Epoch {epoch:3d}: train loss {loss.item():.4f}, "
            f"val loss {val_loss:.4f}, val accuracy {val_acc:.4f} [{status}]"
        )

        if no_improve >= patience:
            log(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch} (val loss: {best_val_loss:.4f})")
            break

    # 3. Load best weights and evaluate on test set
    checkpoint = torch.load(weights_file, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    with torch.no_grad():
        test_preds = (torch.sigmoid(model(X_test_t)) >= 0.5).numpy().astype(int)

    test_acc = accuracy_score(y_test.astype(int), test_preds)
    log(f"Loaded best weights from epoch {checkpoint['epoch']} -> Test accuracy: {test_acc:.4f}")

    output_file.write_text("\n".join(logs) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()