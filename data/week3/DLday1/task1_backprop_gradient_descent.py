from pathlib import Path
import matplotlib.pyplot as plt


def loss_and_grads(w: float, b: float, x: float = 2.0, t: float = 10.0):
    """
    For L = (w * x + b - t)^2:
    Returns (loss, dL_dw, dL_db) using the chain rule in plain Python.
    """
    y_hat = w * x + b
    diff = y_hat - t
    loss = diff * diff

    dL_dy = 2.0 * diff
    dL_dw = dL_dy * x
    dL_db = dL_dy * 1.0
    return loss, dL_dw, dL_db


def run_gradient_descent(
    w_init: float = 1.0,
    b_init: float = 0.0,
    x: float = 2.0,
    t: float = 10.0,
    lr: float = 0.05,
    steps: int = 50,
):
    """Runs plain-Python gradient descent and records step-by-step losses."""
    w = w_init
    b = b_init
    history = []

    for step in range(steps):
        loss, dL_dw, dL_db = loss_and_grads(w, b, x=x, t=t)
        history.append((step, w, b, loss, dL_dw, dL_db))

        # Guard against float overflow when lr is too large (e.g., 0.5 diverging)
        try:
            w = w - lr * dL_dw
            b = b - lr * dL_db
        except OverflowError:
            break

    final_loss, _, _ = loss_and_grads(w, b, x=x, t=t)
    return w, b, final_loss, history


def plot_loss_curves(curves: dict, save_path: Path):
    """Plots loss curves for multiple learning rates."""
    plt.figure(figsize=(8, 5))

    for lr, losses in curves.items():
        steps_axis = list(range(len(losses)))
        plt.plot(steps_axis, losses, marker="o", markersize=3, linewidth=1.8, label=f"lr = {lr}")

    plt.yscale("log")
    plt.title("Gradient Descent Loss Curve Across Learning Rates (50 Steps)")
    plt.xlabel("Step")
    plt.ylabel("Loss (log scale)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def build_report() -> str:
    x, t = 2.0, 10.0
    w_start, b_start = 1.0, 0.0

    start_loss, start_dw, start_db = loss_and_grads(w_start, b_start, x=x, t=t)
    w_50, b_50, final_loss_50, hist_005 = run_gradient_descent(
        w_init=w_start, b_init=b_start, x=x, t=t, lr=0.05, steps=50
    )

    lines = [
        "==================== SUBMISSION: TASK 1 (BACKPROP & GD) ====================",
        "",
        "--- 1. Hand Gradient at Start (x=2, t=10, w=1, b=0) ---",
        "dL/dw = 2*(2-10)*2 = -32",
        "dL/db = -16",
        f"Start loss L = {start_loss:.1f} | dL/dw = {start_dw:.1f} | dL/db = {start_db:.1f}",
        "",
        "--- 2. Gradient Descent (lr=0.05, 50 steps, every 10 steps) ---",
    ]

    for step, w, b, loss, _, _ in hist_005:
        if step % 10 == 0:
            lines.append(f"Step {step:2d}: loss = {loss:.6f}, w = {w:.4f}, b = {b:.4f}")

    lines.extend([
        f"After 50 steps: final loss = {final_loss_50:.6f}, w = {w_50:.4f}, b = {b_50:.4f}",
        "",
        "--- 3. Learning Rate Comparison (0.001, 0.05, 0.5) ---",
    ])

    lr_values = [0.001, 0.05, 0.5]
    curves_for_plot = {}

    for lr in lr_values:
        w_end, b_end, end_loss, hist = run_gradient_descent(
            w_init=w_start, b_init=b_start, x=x, t=t, lr=lr, steps=50
        )
        losses = [item[3] for item in hist]
        curves_for_plot[lr] = losses
        lines.append(
            f"lr = {lr:<5}: start_loss = {losses[0]:.4f} -> "
            f"step49_loss = {losses[-1]:.4e}, w_end = {w_end:.4f}, b_end = {b_end:.4f}"
        )

    plot_path = Path(__file__).resolve().parent / "task1_loss_curves.png"
    plot_loss_curves(curves_for_plot, plot_path)

    lines.extend([
        f"Saved loss plot to: {plot_path}",
        "",
        "--- 4. Gradient & Why We Subtract It (4 Lines) ---",
        "1. A gradient is a vector of partial derivatives showing how much the loss changes for a tiny change in each parameter.",
        "2. It points in the direction of steepest increase (ascent) of the loss function.",
        "3. Subtracting the gradient moves parameters in the opposite direction (steepest descent) to reduce loss.",
        "4. Scaled by the learning rate, each step updates parameters steadily toward a minimum.",
        "",
        "--- 5. Batch Size and Epochs ---",
        "Batch size: Number of training samples processed together in one forward/backward pass before updating weights once.",
        "Epochs: Number of full passes over the entire training dataset (each epoch contains multiple batches if batch size < dataset size).",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report()
    print(report)

    out_file = Path(__file__).resolve().parent / "task1_Backprop_Gradient_Descent_output.txt"
    out_file.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved output file to: {out_file}")