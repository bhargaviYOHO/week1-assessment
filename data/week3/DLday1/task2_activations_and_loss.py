from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def softmax(logits):
    """Numerically stable softmax over 1D or 2D logits."""
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def relu(x):
    """ReLU activation: max(0, x)."""
    return np.maximum(0.0, x)


def sigmoid(x):
    """Sigmoid activation: 1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + np.exp(-x))


def tanh_fn(x):
    """Tanh activation: tanh(x)."""
    return np.tanh(x)


def mse(y_true, y_pred):
    """Mean Squared Error loss."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_t - y_p) ** 2))


def cross_entropy(y_true, y_prob, eps=1e-12):
    """
    Categorical / multi-class cross-entropy loss.
    Supports one-hot y_true (shape N x C or C) and class-index y_true (shape N or scalar).
    """
    y_t = np.asarray(y_true)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)

    if probs.ndim == 1:
        if y_t.ndim == 1 and y_t.shape == probs.shape:
            return float(-np.sum(y_t * np.log(probs)))
        idx = int(y_t)
        return float(-np.log(probs[idx]))

    if y_t.ndim == 2 and y_t.shape == probs.shape:
        return float(-np.mean(np.sum(y_t * np.log(probs), axis=1)))

    indices = y_t.astype(int)
    rows = np.arange(probs.shape[0])
    return float(-np.mean(-np.log(probs[rows, indices])))


def plot_activations(save_path: Path):
    """Plots ReLU, Sigmoid and Tanh on [-6, 6] in one chart."""
    x = np.linspace(-6.0, 6.0, 400)

    plt.figure(figsize=(8, 5))
    plt.plot(x, relu(x), label="ReLU", linewidth=2)
    plt.plot(x, sigmoid(x), label="Sigmoid", linewidth=2)
    plt.plot(x, tanh_fn(x), label="Tanh", linewidth=2)
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.title("Activation Functions on [-6, 6]")
    plt.xlabel("x")
    plt.ylabel("Activation Output")
    plt.ylim(-1.5, 6.2)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def build_report() -> str:
    lines = ["==================== SUBMISSION: TASK 2 ===================="]

    # 1. Softmax test
    logits = np.array([2.0, 1.0, 0.1])
    sm_probs = softmax(logits)
    lines.extend([
        "",
        "--- 1. Softmax ---",
        f"Input logits : {logits.tolist()}",
        f"Softmax probs: [{sm_probs[0]:.3f} {sm_probs[1]:.3f} {sm_probs[2]:.3f}]",
        f"Exact array  : {np.round(sm_probs, 6).tolist()}",
        f"Sum of probs : {np.sum(sm_probs):.6f}",
    ])

    # 2. Activation plot
    plot_path = Path(__file__).resolve().parent / "task2_activations_plot.png"
    plot_activations(plot_path)
    lines.extend([
        "",
        "--- 2. Activation Plot (ReLU, Sigmoid, Tanh in [-6, 6]) ---",
        f"Saved plot to: {plot_path}",
    ])

    # 3. MSE & Cross-Entropy on 3 predictions
    y_true_reg = np.array([10.0, 20.0, 30.0])
    y_pred_reg = np.array([12.0, 19.0, 28.0])
    mse_val = mse(y_true_reg, y_pred_reg)

    # 3 samples across 3 classes (true classes: 0, 1, 2)
    y_true_cls = np.array([0, 1, 2])
    y_prob_3 = np.array([
        [0.80, 0.15, 0.05],  # true class 0
        [0.10, 0.75, 0.15],  # true class 1
        [0.05, 0.25, 0.70],  # true class 2
    ])
    ce_3 = cross_entropy(y_true_cls, y_prob_3)

    lines.extend([
        "",
        "--- 3. MSE and Cross-Entropy (3 Predictions) ---",
        f"MSE y_true={y_true_reg.tolist()}, y_pred={y_pred_reg.tolist()} -> {mse_val:.4f}",
        "Cross-Entropy over 3 predictions (true classes [0, 1, 2]):",
        f"  Mean CE loss: {ce_3:.4f}",
    ])

    # 4. Confident wrong vs Uncertain prediction (true class = 0)
    uncertain_prob = np.array([0.34, 0.33, 0.33])
    confident_wrong_prob = np.array([0.01, 0.98, 0.01])

    ce_uncertain = cross_entropy(0, uncertain_prob)
    ce_confident_wrong = cross_entropy(0, confident_wrong_prob)

    lines.extend([
        "",
        "--- 4. Confident Wrong vs Uncertain Prediction (True Class = 0) ---",
        f"Uncertain prediction {uncertain_prob.tolist()} -> CE = {ce_uncertain:.4f}",
        f"Confident wrong prediction {confident_wrong_prob.tolist()} -> CE = {ce_confident_wrong:.4f}",
        "Takeaway: Confident wrong prediction incurs a much higher cross-entropy penalty than an uncertain one.",
    ])

    # 5. Output layer & loss choice (4 lines)
    lines.extend([
        "",
        "--- 5. Output Activation & Loss Choice (4 Lines) ---",
        "1. House price (regression): Linear/identity activation at output with MSELoss (or Huber/MAE).",
        "2. Spam yes/no (binary classification): Sigmoid activation with Binary Cross-Entropy (BCEWithLogitsLoss).",
        "3. 5-class image label (multi-class classification): Softmax activation with CrossEntropyLoss.",
        "4. Summary: Continuous values use linear + MSE, binary probabilities use sigmoid + BCE, and mutually exclusive classes use softmax + cross-entropy.",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report()
    print(report)

    out_file = Path(__file__).resolve().parent / "task2_Activation_and_Loss_output.txt"
    out_file.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved output file to: {out_file}")