from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def relu(x):
    """Standard ReLU activation: max(0, x)."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.maximum(0.0, x_arr)


def leaky_relu(x, alpha=0.01):
    """
    Leaky ReLU activation:
    f(x) = x if x > 0 else alpha * x
    """
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(x_arr > 0.0, x_arr, alpha * x_arr)


def plot_leaky_vs_relu(save_path: Path, alpha=0.01):
    """Plots Leaky ReLU alongside ReLU on [-6, 6]."""
    x = np.linspace(-6.0, 6.0, 400)
    y_relu = relu(x)
    y_leaky = leaky_relu(x, alpha=alpha)

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_relu, label="ReLU", linewidth=2)
    plt.plot(x, y_leaky, label=f"Leaky ReLU (alpha={alpha})", linewidth=2, linestyle="--")
    plt.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    plt.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    plt.title("Leaky ReLU vs ReLU")
    plt.xlabel("x")
    plt.ylabel("Activation Output")
    plt.ylim(-1.0, 6.2)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def build_report(alpha=0.01) -> str:
    test_values = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
    relu_out = relu(test_values)
    leaky_out = leaky_relu(test_values, alpha=alpha)

    plot_path = Path(__file__).resolve().parent / "bonus_leaky_relu_vs_relu.png"
    plot_leaky_vs_relu(plot_path, alpha=alpha)

    lines = [
        "==================== BONUS CHALLENGE: LEAKY RELU ====================",
        f"Alpha (negative slope) : {alpha}",
        f"Test inputs            : {test_values.tolist()}",
        f"ReLU outputs           : {relu_out.tolist()}",
        f"Leaky ReLU outputs     : {np.round(leaky_out, 4).tolist()}",
        f"Saved comparison plot  : {plot_path}",
        "",
        "Key difference:",
        "ReLU outputs 0 for all negative inputs (risk of dying neurons), while",
        "Leaky ReLU keeps a small non-zero slope (alpha) for negative inputs.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report(alpha=0.01)
    print(report)

    out_file = Path(__file__).resolve().parent / "bonus_Leaky_ReLU_output.txt"
    out_file.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved output file to: {out_file}")