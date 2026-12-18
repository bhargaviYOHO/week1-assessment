from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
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


def plot_curves(
    epochs: list[int],
    train_losses: list[float],
    val_accs: list[float],
    save_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, train_losses, color="tab:blue", linewidth=2, label="Train Loss")
    ax1.set_title("Training Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCEWithLogitsLoss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, val_accs, color="tab:green", linewidth=2, label="Val Accuracy")
    ax2.set_title("Validation Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.5, 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_task2_training_loop(
    output_path: Path | None = None,
    plot_path: Path | None = None,
    epochs: int = 50,
    lr: float = 1e-2,
) -> str:
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Load breast_cancer data (60% train, 20% val, 20% test), scale, and convert to tensors
    data = load_breast_cancer()
    X, y = data.data, data.target.astype(np.float32)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=seed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    X_train_t = torch.from_numpy(X_train_scaled)
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(X_val_scaled)
    y_val_t = torch.from_numpy(y_val)
    X_test_t = torch.from_numpy(X_test_scaled)
    y_test_t = torch.from_numpy(y_test)

    log("=== 1. Dataset & Tensors ===")
    log(f"Train shape: {tuple(X_train_t.shape)}, Val shape: {tuple(X_val_t.shape)}, Test shape: {tuple(X_test_t.shape)}")

    # 2. Model, loss, and optimizer
    model = BreastCancerMLP(in_features=X_train_t.shape[1], hidden_dim=32, dropout_p=0.2)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses: list[float] = []
    val_accuracies: list[float] = []
    epoch_list: list[int] = list(range(1, epochs + 1))

    log("\n=== 2. Training Loop (50 Epochs: zero_grad -> forward -> loss -> backward -> step) ===")
    for epoch in epoch_list:
        model.train()
        optimizer.zero_grad()          # 1. clear old gradients
        logits = model(X_train_t)      # 2. forward pass
        loss = criterion(logits, y_train_t)  # 3. compute loss
        loss.backward()                # 4. backpropagate gradients
        optimizer.step()               # 5. update parameters

        train_loss_val = loss.item()
        train_losses.append(train_loss_val)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_probs = torch.sigmoid(val_logits)
            val_preds = (val_probs >= 0.5).float()
            val_acc = (val_preds == y_val_t).float().mean().item()
        val_accuracies.append(val_acc)

        if epoch in (1, 10, 20, 30, 40, 50):
            log(f"Epoch {epoch:2d}: train loss {train_loss_val:.4f}, val accuracy {val_acc:.4f}")

    if plot_path is not None:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_curves(epoch_list, train_losses, val_accuracies, plot_path)
        log(f"\nSaved training & validation plot to: {plot_path.name}")

    # 3. Evaluate on test set inside torch.no_grad() and model.eval()
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_t)
        test_loss = criterion(test_logits, y_test_t).item()
        test_probs = torch.sigmoid(test_logits)
        test_preds = (test_probs >= 0.5).numpy().astype(int)
        pytorch_test_acc = accuracy_score(y_test.astype(int), test_preds)

    log("\n=== 3. PyTorch Test Evaluation (model.eval() + torch.no_grad()) ===")
    log(f"PyTorch MLP Test Loss:     {test_loss:.4f}")
    log(f"PyTorch MLP Test Accuracy: {pytorch_test_acc:.4f}")

    # 4. Compare with scikit-learn LogisticRegression baseline
    log_reg = LogisticRegression(max_iter=1000, random_state=seed)
    log_reg.fit(X_train_scaled, y_train.astype(int))
    sk_val_acc = accuracy_score(y_val.astype(int), log_reg.predict(X_val_scaled))
    sk_test_acc = accuracy_score(y_test.astype(int), log_reg.predict(X_test_scaled))

    log("\n=== 4. Comparison with Scikit-Learn Logistic Regression ===")
    log(f"Sklearn LogisticRegression Val Accuracy:  {sk_val_acc:.4f} | Test Accuracy: {sk_test_acc:.4f}")
    log(f"PyTorch MLP                Val Accuracy:  {val_accuracies[-1]:.4f} | Test Accuracy: {pytorch_test_acc:.4f}")

    report = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

    return report


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    run_task2_training_loop(
        output_path=base_dir / "task2_training_loop_output.txt",
        plot_path=base_dir / "task2_training_loop_curves.png",
    )