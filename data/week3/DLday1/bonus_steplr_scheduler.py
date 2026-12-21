from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_moons_loader(n_samples: int = 1000, noise: float = 0.2, batch_size: int = 32):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


class TinyClassifier(nn.Module):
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


def train_with_steplr(
    epochs: int = 100,
    lr_init: float = 0.05,
    step_size: int = 25,
    gamma: float = 0.5,
):
    set_seed(42)
    loader = get_moons_loader()
    model = TinyClassifier(hidden_dim=32)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr_init)
    scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    lr_history = []
    loss_history = []

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        lr_history.append((epoch, current_lr))

        model.train()
        running_loss = 0.0
        total = 0

        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(yb)
            total += len(yb)

        loss_history.append(running_loss / total)
        scheduler.step()

    return lr_history, loss_history


def plot_lr_schedule(lr_history, loss_history, save_path: Path):
    epochs = [e for e, _ in lr_history]
    lrs = [lr for _, lr in lr_history]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.step(epochs, lrs, where="post", linewidth=2, label="Learning Rate (StepLR)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Learning Rate")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(epochs, loss_history, linestyle="--", linewidth=1.8, color="tab:orange", label="Train Loss")
    ax2.set_ylabel("Training Loss")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

    plt.title("StepLR Learning Rate Decay Over Time (step_size=25, gamma=0.5)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def build_report() -> str:
    step_size = 25
    gamma = 0.5
    lr_history, loss_history = train_with_steplr(
        epochs=100, lr_init=0.05, step_size=step_size, gamma=gamma
    )

    save_dir = Path(__file__).resolve().parent
    plot_path = save_dir / "bonus_steplr_lr_schedule.png"
    plot_lr_schedule(lr_history, loss_history, plot_path)

    lines = [
        "==================== BONUS CHALLENGE: STEPLR SCHEDULER ====================",
        f"Config: epochs=100, initial_lr=0.05, step_size={step_size}, gamma={gamma}",
        "",
        "--- Learning Rate Over Time (Selected Epochs) ---",
    ]

    for epoch, lr_val in lr_history:
        if epoch in (1, 25, 26, 50, 51, 75, 76, 100):
            loss_val = loss_history[epoch - 1]
            lines.append(f"Epoch {epoch:3d}: lr = {lr_val:.6f} | train_loss = {loss_val:.4f}")

    lines.extend([
        "",
        f"Saved LR schedule chart to: {plot_path}",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report()
    print(report)

    out_file = Path(__file__).resolve().parent / "bonus_StepLR_Scheduler_output.txt"
    out_file.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved output file to: {out_file}")