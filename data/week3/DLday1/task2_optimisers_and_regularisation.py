from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_moons_data(n_samples: int = 1000, noise: float = 0.2, batch_size: int = 32):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)
    return train_loader, val_loader


class BaseMLP(nn.Module):
    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


class RegularisedMLP(nn.Module):
    def __init__(self, hidden_dim: int = 32, dropout_p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


def evaluate_loss(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * len(yb)
            total_samples += len(yb)
    return total_loss / total_samples


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int = 100,
    patience: int | None = None,
):
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improve = 0
    stopped_epoch = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(yb)
            total_samples += len(yb)

        epoch_train_loss = running_loss / total_samples
        epoch_val_loss = evaluate_loss(model, val_loader, criterion)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        if patience is not None:
            if epoch_val_loss < best_val_loss - 1e-6:
                best_val_loss = epoch_val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= patience:
                    stopped_epoch = epoch
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    return train_losses, val_losses, stopped_epoch, best_val_loss


def plot_optimiser_curves(curves: dict, save_path: Path):
    plt.figure(figsize=(8, 5))
    for name, losses in curves.items():
        plt.plot(range(1, len(losses) + 1), losses, linewidth=2, label=name)
    plt.title("Optimisers on make_moons (100 Epochs)")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss (CrossEntropyLoss)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_regularisation_curves(
    base_val: list[float],
    reg_val: list[float],
    early_val: list[float],
    save_path: Path,
):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(base_val) + 1), base_val, linewidth=2, label="Base MLP (Val Loss)")
    plt.plot(
        range(1, len(reg_val) + 1),
        reg_val,
        linewidth=2,
        label="BatchNorm1d + Dropout(0.3) (Val Loss)",
    )
    plt.plot(
        range(1, len(early_val) + 1),
        early_val,
        marker="o",
        markersize=3,
        linewidth=2,
        linestyle="--",
        label="BatchNorm1d + Dropout(0.3) + Early Stopping (patience=10)",
    )
    plt.title("Validation Loss: Base vs Dropout(0.3) + BatchNorm1d + Early Stopping")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss (CrossEntropyLoss)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def build_report() -> str:
    criterion = nn.CrossEntropyLoss()
    save_dir = Path(__file__).resolve().parent

    # 1. Compare SGD, SGD + Momentum, Adam for 100 epochs
    optimiser_configs = {
        "SGD": lambda params: torch.optim.SGD(params, lr=0.05),
        "SGD + Momentum": lambda params: torch.optim.SGD(params, lr=0.05, momentum=0.9),
        "Adam": lambda params: torch.optim.Adam(params, lr=0.01),
    }

    opt_train_curves = {}
    lines = [
        "==================== SUBMISSION: TASK 2 (OPTIMISERS & REGULARISATION) ====================",
        "",
        "--- 1. Optimisers (100 Epochs on make_moons) ---",
    ]

    for opt_name, make_opt in optimiser_configs.items():
        set_seed(42)
        train_loader, val_loader = get_moons_data(batch_size=32)
        model = BaseMLP(hidden_dim=32)
        optimizer = make_opt(model.parameters())

        tr_losses, val_losses, _, _ = train_epochs(
            model, train_loader, val_loader, optimizer, criterion, epochs=100, patience=None
        )
        opt_train_curves[opt_name] = tr_losses
        lines.append(
            f"{opt_name:<15}: start_train_loss={tr_losses[0]:.4f} -> "
            f"final_train_loss={tr_losses[-1]:.4f}, final_val_loss={val_losses[-1]:.4f}"
        )

    opt_plot_path = save_dir / "task2_optimisers_loss_curves.png"
    plot_optimiser_curves(opt_train_curves, opt_plot_path)
    lines.append(f"Saved optimiser loss chart to: {opt_plot_path}")

    # 2. Base vs Dropout(0.3) + BatchNorm1d + Early Stopping (patience=10)
    set_seed(42)
    train_loader, val_loader = get_moons_data(batch_size=32)
    base_model = BaseMLP(hidden_dim=32)
    base_opt = torch.optim.Adam(base_model.parameters(), lr=0.01)
    _, base_val_losses, _, _ = train_epochs(
        base_model, train_loader, val_loader, base_opt, criterion, epochs=100, patience=None
    )

    set_seed(42)
    train_loader, val_loader = get_moons_data(batch_size=32)
    reg_model = RegularisedMLP(hidden_dim=32, dropout_p=0.3)
    reg_opt = torch.optim.Adam(reg_model.parameters(), lr=0.01)
    _, reg_val_losses, _, _ = train_epochs(
        reg_model, train_loader, val_loader, reg_opt, criterion, epochs=100, patience=10
    )

    set_seed(42)
    train_loader, val_loader = get_moons_data(batch_size=32)
    es_model = RegularisedMLP(hidden_dim=32, dropout_p=0.3)
    es_opt = torch.optim.Adam(es_model.parameters(), lr=0.01)
    _, es_val_losses, stopped_ep, best_es_val = train_epochs(
        es_model, train_loader, val_loader, es_opt, criterion, epochs=100, patience=10
    )

    reg_plot_path = save_dir / "task2_regularisation_val_loss.png"
    plot_regularisation_curves(base_val_losses, reg_val_losses, es_val_losses, reg_plot_path)

    lines.extend([
        "",
        "--- 2. Dropout(0.3) + BatchNorm1d & Early Stopping (patience=10) ---",
        f"Base MLP final validation loss                : {base_val_losses[-1]:.4f} (min: {min(base_val_losses):.4f})",
        f"Dropout(0.3) + BatchNorm1d final val loss     : {reg_val_losses[-1]:.4f} (min: {min(reg_val_losses):.4f})",
        f"Early Stopping stopped at epoch               : {stopped_ep} / 100",
        f"Early Stopping best validation loss           : {best_es_val:.4f}",
        f"Saved regularisation val loss chart to        : {reg_plot_path}",
        "",
        "--- 3. Adam vs AdamW (Weight Decay Difference - 3 Lines) ---",
        "1. Standard Adam couples L2 weight decay directly into the gradient before adaptive moment scaling, distorting effective decay for parameters with large gradients.",
        "2. AdamW decouples weight decay from gradient updates and applies shrinkage directly to the weights each step.",
        "3. Because of decoupled weight decay, AdamW provides cleaner, more consistent regularisation and often better generalisation than Adam with L2 penalty.",
        "",
        "--- 4. Hyperparameter Table (Too High vs Too Low) ---",
        "| Hyperparameter | Too Low | Too High |",
        "|---|---|---|",
        "| Learning rate | Slow convergence; may get stuck in plateaus or suboptimal minima. | Unstable updates; loss may oscillate or diverge/explode. |",
        "| Batch size | Noisy gradients; slower per-epoch throughput due to less parallelism. | Weaker generalisation (risk of sharp minima); higher memory usage. |",
        "| Epochs | Underfitting; model stops before learning underlying patterns. | Overfitting; training loss drops while validation loss starts rising. |",
        "| Weight decay | Weak shrinkage; higher risk of overfitting weights to training noise. | Underfitting; overly shrunk weights limit model expressiveness. |",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report()
    print(report)

    out_file = Path(__file__).resolve().parent / "task2_Optimisers_and_Regularisation_output.txt"
    out_file.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved output file to: {out_file}")