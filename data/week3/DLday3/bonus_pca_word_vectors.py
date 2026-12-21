from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


WORDS_30 = [
    # Royalty & people (6)
    "king", "queen", "man", "woman", "prince", "princess",
    # Computing & tech (6)
    "computer", "laptop", "software", "hardware", "server", "network",
    # Auth & login (6)
    "password", "login", "account", "reset", "sign", "security",
    # Billing & refund (6)
    "subscription", "billing", "payment", "refund", "order", "invoice",
    # Support & app issues (6)
    "app", "crash", "error", "email", "settings", "upload",
]


def build_word_vectors(words: list[str], dim: int = 50, seed: int = 42) -> np.ndarray:
    """Create 50-D word vectors with semantic cluster structure for 30 words."""
    rng = np.random.default_rng(seed)
    n_words = len(words)
    vectors = rng.normal(0.0, 0.25, size=(n_words, dim)).astype(np.float32)

    # Cluster offsets across groups of 6 words
    cluster_centers = [
        np.array([3.0, 2.0]),   # royalty & people
        np.array([-3.0, 2.2]),  # computing & tech
        np.array([-2.8, -2.2]), # auth & login
        np.array([2.8, -2.0]),  # billing & refund
        np.array([0.0, 3.2]),   # support & app issues
    ]

    for idx in range(n_words):
        group_idx = idx // 6
        vectors[idx, :2] += cluster_centers[group_idx]

    # Fine-grained semantic shifts (e.g., king/queen & man/woman)
    word_to_idx = {w: i for i, w in enumerate(words)}
    if all(w in word_to_idx for w in ["king", "queen", "man", "woman"]):
        vectors[word_to_idx["king"], 0] += 0.7
        vectors[word_to_idx["king"], 1] -= 0.5
        vectors[word_to_idx["queen"], 0] += 0.7
        vectors[word_to_idx["queen"], 1] += 0.5
        vectors[word_to_idx["man"], 1] -= 0.6
        vectors[word_to_idx["woman"], 1] += 0.6

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def main():
    assert len(WORDS_30) == 30, f"Expected 30 words, got {len(WORDS_30)}"

    vectors = build_word_vectors(WORDS_30, dim=50, seed=42)
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(vectors)

    out_dir = Path(__file__).resolve().parent
    plot_path = out_dir / "bonus_pca_30_words.png"

    group_names = [
        "Royalty & People",
        "Computing & Tech",
        "Auth & Login",
        "Billing & Refund",
        "Support & App Issues",
    ]
    colors = ["#e63946", "#1d3557", "#2a9d8f", "#f4a261", "#6a4c93"]

    fig, ax = plt.subplots(figsize=(11, 7))
    for g_idx, g_name in enumerate(group_names):
        start = g_idx * 6
        end = start + 6
        ax.scatter(
            coords_2d[start:end, 0],
            coords_2d[start:end, 1],
            label=g_name,
            color=colors[g_idx],
            s=70,
            alpha=0.9,
        )

    for i, word in enumerate(WORDS_30):
        ax.annotate(
            word,
            (coords_2d[i, 0], coords_2d[i, 1]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=9,
        )

    var_ratio = pca.explained_variance_ratio_
    ax.set_title("30 Word Vectors Projected to 2D Using PCA")
    ax.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    lines = [
        f"Total words plotted : {len(WORDS_30)}",
        f"Original vector dim : {vectors.shape[1]}",
        f"PCA output shape    : {coords_2d.shape}",
        f"Explained variance  : PC1={var_ratio[0]:.4f}, PC2={var_ratio[1]:.4f}, Total={var_ratio.sum():.4f}",
        f"Saved 2D PCA plot   : {plot_path.name}",
    ]
    output_text = "\n".join(lines) + "\n"
    print(output_text, end="")

    (out_dir / "bonus_pca_word_vectors_output.txt").write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()
