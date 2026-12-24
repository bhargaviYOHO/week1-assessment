"""Week 4 - Day 2: Multi-Head Attention & Inspection (Task - 2)."""

from pathlib import Path
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def split_heads(matrix: np.ndarray, num_heads: int, head_dim: int) -> np.ndarray:
    """Reshape (seq_len, d_model) into (num_heads, seq_len, head_dim)."""
    seq_len = matrix.shape[0]
    return matrix.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)


def multi_head_attention_scratch(seed: int = 42) -> tuple[np.ndarray, list[np.ndarray]]:
    np.random.seed(seed)
    seq_len, d_model, num_heads = 4, 4, 2
    head_dim = d_model // num_heads

    X = np.random.randn(seq_len, d_model)
    Wq = np.random.randn(d_model, d_model)
    Wk = np.random.randn(d_model, d_model)
    Wv = np.random.randn(d_model, d_model)
    Wo = np.random.randn(d_model, d_model)

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    Qh = split_heads(Q, num_heads, head_dim)
    Kh = split_heads(K, num_heads, head_dim)
    Vh = split_heads(V, num_heads, head_dim)

    head_outputs = []
    head_weights = []
    for h in range(num_heads):
        scores = (Qh[h] @ Kh[h].T) / np.sqrt(head_dim)
        weights = softmax(scores, axis=-1)
        out_h = weights @ Vh[h]
        head_weights.append(weights)
        head_outputs.append(out_h)

    concatenated = np.concatenate(head_outputs, axis=-1)
    projected_output = concatenated @ Wo
    return projected_output, head_weights


def inspect_bank_attention_hf(sentence: str = "The bank by the river was steep") -> None:
    """Inspect attention weights for 'bank' using Hugging Face Transformers."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        print(f"Hugging Face inspection skipped (missing dependency): {exc}")
        return

    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)
    model.eval()

    encoded = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])

    with torch.no_grad():
        outputs = model(**encoded)

    # Last layer attentions: (batch, num_heads, seq_len, seq_len)
    last_layer_attn = outputs.attentions[-1][0]
    head_idx = 0
    bank_indices = [i for i, tok in enumerate(tokens) if "bank" in tok]
    target_idx = bank_indices[0] if bank_indices else 2

    attn_row = last_layer_attn[head_idx, target_idx].cpu().numpy()
    print(f"Tokens: {tokens}")
    print(f"Layer -1, Head {head_idx} attention for '{tokens[target_idx]}':")
    for tok, weight in zip(tokens, attn_row):
        print(f"  {tok:10s}: {weight:.4f}")


def main() -> None:
    mha_output, head_weights = multi_head_attention_scratch(seed=42)
    base_dir = Path(__file__).resolve().parent
    output_path = base_dir / "task2_multi_head_attention_output.txt"

    lines = [
        "Week 4 - Day 2 | LLM Fundamentals - Task 2 Output",
        "=" * 56,
        "Model config: d_model=4, num_heads=2, head_dim=2",
        "",
        "Head 0 Attention Weights (4x4):",
        np.array2string(np.round(head_weights[0], 4), separator=", "),
        "\nHead 1 Attention Weights (4x4):",
        np.array2string(np.round(head_weights[1], 4), separator=", "),
        "\nProjected Multi-Head Output (4x4):",
        np.array2string(np.round(mha_output, 4), separator=", "),
        "\nWhy Several Heads Are Better Than One (4 lines):",
        "1. Different heads can specialize in distinct relationships (syntax, coreference, or local context).",
        "2. Subspace projections let the model attend to multiple positions in parallel rather than averaging.",
        "3. Concatenation plus output projection blends complementary cues into a richer token representation.",
        "4. Redundancy across heads improves robustness when one head's focus is noisy or ambiguous.",
        "\nDecoder Causal Mask Explanation:",
        "A causal (look-ahead) mask sets future token scores to -inf before softmax so position t",
        "can only attend to positions <= t, preserving autoregressive generation and preventing leakage.",
    ]
    report = "\n".join(lines)
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved output file: {output_path}")
    inspect_bank_attention_hf()


if __name__ == "__main__":
    main()