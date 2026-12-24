"""Week 4 - Day 2: Self-Attention from Scratch (Task - 1)."""

from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along the given axis."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def save_diagram(weights: np.ndarray, out_path: Path) -> None:
    """Save self-attention data flow and 4x4 heatmap diagram to Explorer folder."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    fig.patch.set_facecolor("#ffffff")

    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("Self-Attention Data Flow", fontsize=12, fontweight="bold", pad=10)

    def box(x: float, y: float, w: float, h: float, text: str, fc: str, ec: str, tc: str = "#0f172a") -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.16,rounding_size=0.22",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax1.add_patch(patch)
        ax1.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)

    box(0.3, 4.0, 1.8, 2.0, "Input X\n(4x3)", "#f1f5f9", "#475569")
    box(3.1, 7.2, 1.8, 1.5, "Q = X @ Wq\n(4x3)", "#dbeafe", "#2563eb", "#1e3a8a")
    box(3.1, 4.25, 1.8, 1.5, "K = X @ Wk\n(4x3)", "#dcfce7", "#16a34a", "#14532d")
    box(3.1, 1.3, 1.8, 1.5, "V = X @ Wv\n(4x3)", "#fef3c7", "#d97706", "#78350f")
    box(5.65, 5.7, 1.9, 1.8, "Scores\nQ@K.T/sqrt(3)\n(4x4)", "#ede9fe", "#7c3aed", "#4c1d95")
    box(5.65, 3.2, 1.9, 1.5, "Softmax\nWeights A\n(4x4)", "#fce7f3", "#db2777", "#831843")
    box(8.15, 2.4, 1.65, 2.8, "Output Z\nA @ V\n(4x3)", "#0f172a", "#0f172a", "#ffffff")

    arrow = dict(arrowstyle="->", lw=1.5, color="#334155")
    ax1.annotate("", xy=(3.0, 7.95), xytext=(2.2, 5.4), arrowprops=arrow)
    ax1.annotate("", xy=(3.0, 5.0), xytext=(2.2, 5.0), arrowprops=arrow)
    ax1.annotate("", xy=(3.0, 2.05), xytext=(2.2, 4.6), arrowprops=arrow)
    ax1.annotate("", xy=(5.55, 6.7), xytext=(5.0, 7.8), arrowprops=arrow)
    ax1.annotate("", xy=(5.55, 6.3), xytext=(5.0, 5.1), arrowprops=arrow)
    ax1.annotate("", xy=(5.55, 3.95), xytext=(6.6, 5.6), arrowprops=arrow)
    ax1.annotate("", xy=(8.05, 3.8), xytext=(7.65, 3.95), arrowprops=arrow)
    ax1.annotate(
        "", xy=(8.05, 3.0), xytext=(5.0, 2.05),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#d97706", connectionstyle="arc3,rad=-0.16"),
    )

    im = ax2.imshow(weights, cmap="Blues", vmin=0, vmax=1)
    ax2.set_title("4x4 Attention Weights (Rows Sum to 1)", fontsize=12, fontweight="bold", pad=10)
    labels = ["Tok 0", "Tok 1", "Tok 2", "Tok 3"]
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    ax2.set_xticklabels(labels)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Key / Value Tokens")
    ax2.set_ylabel("Query Tokens")

    for i in range(4):
        for j in range(4):
            val = weights[i, j]
            ax2.text(
                j, i, f"{val:.3f}", ha="center", va="center",
                color="white" if val > 0.5 else "#0f172a", fontsize=9, fontweight="bold",
            )

    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04).set_label("Weight")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def self_attention_from_scratch(seed: int = 0) -> None:
    np.random.seed(seed)

    # 1. Create 4 token vectors of size 3 and 3 random matrices (3x3)
    X = np.random.randn(4, 3)
    Wq = np.random.randn(3, 3)
    Wk = np.random.randn(3, 3)
    Wv = np.random.randn(3, 3)

    # 2. Compute Q, K, V
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    # 3. Scaled dot-product attention scores
    d_k = K.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)

    # 4. Softmax over each row -> 4x4 attention weights
    attention_weights = softmax(scores, axis=-1)

    # 5. Output vectors
    output = attention_weights @ V

    # 6. Verify each row sums to 1
    row_sums = np.sum(attention_weights, axis=-1)

    base_dir = Path(__file__).resolve().parent
    output_file = base_dir / "task1_self_attention_output.txt"
    diagram_file = base_dir / "task1_self_attention_diagram.png"

    report = "\n".join([
        "Week 4 - Day 2 | LLM Fundamentals - Task 1 Output",
        "=" * 54,
        f"Input X (4x3):\n{np.round(X, 4)}",
        f"\nQ (4x3):\n{np.round(Q, 4)}",
        f"\nK (4x3):\n{np.round(K, 4)}",
        f"\nV (4x3):\n{np.round(V, 4)}",
        f"\nScaled Scores (4x4):\n{np.round(scores, 4)}",
        f"\nAttention Weight Matrix (4x4):\n{np.round(attention_weights, 6)}",
        f"\nRow Sums Verification:\n{np.round(row_sums, 8)}",
        f"\nContext Output (weights @ V, 4x3):\n{np.round(output, 4)}",
        "\nQuery, Key, Value Analogy (Library / Search):",
        "1. Query (Q) is the search term you enter to find what you need.",
        "2. Key (K) is the spine label or index tag on every book.",
        "3. Q @ K.T / sqrt(d) scores how well each book matches the query.",
        "4. Softmax converts row scores into probabilities summing to 1.",
        "5. Value (V) is the book content blended by those weights into the output.",
    ])

    output_file.write_text(report, encoding="utf-8")
    save_diagram(attention_weights, diagram_file)

    print(report)
    print(f"\nSaved output file: {output_file}")
    print(f"Saved diagram: {diagram_file}")


if __name__ == "__main__":
    self_attention_from_scratch(seed=0)