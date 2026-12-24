"""Week 4 - Day 2: Bonus Challenge - Attention Heatmap with Token Labels."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along the specified axis."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def compute_attention_weights(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4x4 self-attention weights and row sums using seed=0."""
    np.random.seed(seed)
    X = np.random.randn(4, 3)
    Wq = np.random.randn(3, 3)
    Wk = np.random.randn(3, 3)
    Wv = np.random.randn(3, 3)

    Q = X @ Wq
    K = X @ Wk
    _ = X @ Wv

    d_k = K.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)
    weights = softmax(scores, axis=-1)
    row_sums = np.sum(weights, axis=-1)
    return weights, row_sums


def plot_attention_heatmap(
    weights: np.ndarray,
    tokens: list[str],
    out_path: Path,
) -> None:
    """Plot and save an annotated attention weight heatmap with token labels."""
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(weights, cmap="Blues", vmin=0.0, vmax=1.0)

    ax.set_title("Self-Attention Heatmap with Token Labels (4x4)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, fontsize=10, fontweight="bold")
    ax.set_yticklabels(tokens, fontsize=10, fontweight="bold")
    ax.set_xlabel("Key Tokens (Attended To)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Query Tokens (Attending From)", fontsize=10.5, fontweight="bold", labelpad=8)

    for i in range(len(tokens)):
        for j in range(len(tokens)):
            val = weights[i, j]
            text_color = "white" if val > 0.5 else "#0f172a"
            ax.text(
                j, i, f"{val:.4f}",
                ha="center", va="center",
                color=text_color, fontsize=9.5, fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Attention Weight", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    tokens = ["Tok_0", "Tok_1", "Tok_2", "Tok_3"]
    weights, row_sums = compute_attention_weights(seed=0)

    base_dir = Path(__file__).resolve().parent
    heatmap_path = base_dir / "bonus_attention_heatmap.png"
    output_path = base_dir / "bonus_attention_heatmap_output.txt"

    plot_attention_heatmap(weights, tokens, heatmap_path)

    report_lines = [
        "Week 4 - Day 2 | LLM Fundamentals - Bonus Challenge Output",
        "=" * 60,
        f"Tokens: {tokens}",
        f"Heatmap File: {heatmap_path.name}",
        "",
        "Attention Weight Matrix (4x4):",
        np.array2string(np.round(weights, 6), separator=", "),
        "",
        "Row Sums Verification (each should be 1.0):",
        np.array2string(np.round(row_sums, 8), separator=", "),
    ]
    report = "\n".join(report_lines)
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved heatmap: {heatmap_path}")
    print(f"Saved output file: {output_path}")


if __name__ == "__main__":
    main()