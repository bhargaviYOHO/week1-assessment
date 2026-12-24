"""Week 4 - Day 2 (Second Half): Encoder vs Decoder & Positional Encoding (Task - 1)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def sinusoidal_positional_encoding(max_len: int = 10, d_model: int = 8) -> np.ndarray:
    """Compute sinusoidal positional encoding matrix of shape (max_len, d_model)."""
    positions = np.arange(max_len, dtype=np.float64)[:, np.newaxis]
    dims = np.arange(d_model, dtype=np.float64)[np.newaxis, :]
    angle_rates = 1.0 / np.power(10000.0, (2.0 * (dims // 2)) / np.float64(d_model))
    angle_rads = positions * angle_rates

    pe = np.zeros((max_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return pe


def plot_pe_heatmap(pe: np.ndarray, out_path: Path) -> None:
    """Plot and save sinusoidal positional encoding heatmap."""
    seq_len, d_model = pe.shape
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    im = ax.imshow(pe, cmap="RdBu", vmin=-1.0, vmax=1.0, aspect="auto")

    ax.set_title(
        f"Sinusoidal Positional Encoding ({seq_len} Positions x {d_model} Dimensions)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(range(d_model))
    ax.set_xticklabels([f"d_{i}" for i in range(d_model)], fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(seq_len))
    ax.set_yticklabels([f"pos_{i}" for i in range(seq_len)], fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Embedding Dimension", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Token Position", fontsize=10.5, fontweight="bold", labelpad=8)

    for i in range(seq_len):
        for j in range(d_model):
            val = pe[i, j]
            text_color = "white" if abs(val) > 0.65 else "#0f172a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=text_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Encoding Value", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def run_hf_examples() -> list[str]:
    """Run BERT fill-mask and GPT-2 text-generation examples."""
    lines: list[str] = []
    try:
        from transformers import pipeline
    except ImportError as exc:
        return [f"Hugging Face pipelines skipped (missing dependency): {exc}"]

    try:
        fill_mask = pipeline("fill-mask", model="bert-base-uncased")
        fm = fill_mask("The capital of India is [MASK].")[0]
        lines.append(f"BERT (fill-mask): {fm['sequence']} (score={fm['score']:.4f})")
    except Exception as exc:
        lines.append(f"BERT (fill-mask) skipped: {exc}")

    try:
        gen = pipeline("text-generation", model="gpt2")
        out = gen("Transformers changed NLP because", max_new_tokens=20, num_return_sequences=1)[0]
        lines.append(f"GPT-2 (text-generation): {out['generated_text'].strip()}")
    except Exception as exc:
        lines.append(f"GPT-2 (text-generation) skipped: {exc}")

    return lines


def main() -> None:
    pe = sinusoidal_positional_encoding(max_len=10, d_model=8)
    base_dir = Path(__file__).resolve().parent
    heatmap_path = base_dir / "task1_encoder_decoder_pe_heatmap.png"
    output_path = base_dir / "task1_encoder_decoder_pe_output.txt"

    plot_pe_heatmap(pe, heatmap_path)
    hf_lines = run_hf_examples()

    report_lines = [
        "Week 4 - Day 2 (Second Half) | Task 1 Output",
        "=" * 60,
        "Encoder-only (BERT-style) vs Decoder-only (GPT-style):",
        "- How it reads: Encoder = bidirectional (all tokens); Decoder = causal left-to-right (masked future).",
        "- What it outputs: Encoder = contextual embeddings; Decoder = next-token logits/probabilities.",
        "- Best tasks: Encoder = classification, NER, QA, semantic search; Decoder = chat, generation, coding.",
        "- Example models: Encoder = BERT, RoBERTa, DeBERTa; Decoder = GPT-2, GPT-4o, Llama, Gemini.",
        "",
        "Sinusoidal Positional Encoding (10 x 8):",
        np.array2string(np.round(pe, 4), separator=", "),
        "",
        "Why Word Order Is Lost Without Positional Encoding (4 lines):",
        "1. Self-attention computes pairwise dot products over sets of vectors, making it permutation-equivariant.",
        "2. Swapping two tokens simply swaps their corresponding rows in the attention output.",
        "3. Sentences like 'Dog bites man' and 'Man bites dog' would produce identical context signals.",
        "4. Positional encodings inject unique position signatures so order and distance remain distinguishable.",
        "",
        "Hugging Face Examples:",
        *hf_lines,
        "",
        f"Heatmap saved to: {heatmap_path}",
    ]
    report = "\n".join(report_lines)
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved output file: {output_path}")


if __name__ == "__main__":
    main()