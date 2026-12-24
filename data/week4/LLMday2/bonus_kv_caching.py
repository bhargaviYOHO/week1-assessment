"""Week 4 - Day 2 (Second Half): Bonus Challenge - KV Caching."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def simulate_kv_cache_steps(num_tokens: int = 128) -> dict[str, float]:
    """Compare cumulative K/V projection steps with and without KV caching."""
    t = np.arange(1, num_tokens + 1, dtype=np.float64)
    without_cache_steps = float(np.sum(t))          # O(T^2)
    with_cache_steps = float(num_tokens)            # O(T)
    speedup = without_cache_steps / with_cache_steps
    return {
        "num_tokens": float(num_tokens),
        "without_cache_steps": without_cache_steps,
        "with_cache_steps": with_cache_steps,
        "speedup_factor": speedup,
    }


def plot_kv_cache_graph(num_tokens: int, out_path: Path) -> None:
    """Plot cumulative K/V projection steps and speedup ratio."""
    t = np.arange(1, num_tokens + 1, dtype=np.float64)
    no_cache = t * (t + 1) / 2.0
    with_cache = t
    speedup = no_cache / with_cache

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.patch.set_facecolor("#ffffff")

    ax1.plot(t, no_cache, label="Without KV Cache (O(T^2) proj)", color="#dc2626", lw=2.2)
    ax1.plot(t, with_cache, label="With KV Cache (O(T) proj)", color="#16a34a", lw=2.2)
    ax1.set_title("Cumulative K/V Projection Steps", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Generated Tokens (T)")
    ax1.set_ylabel("Cumulative Token Projections")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(fontsize=8.8)

    ax2.plot(t, speedup, color="#2563eb", lw=2.2)
    ax2.set_title("KV Cache Projection Speedup Ratio", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Generated Tokens (T)")
    ax2.set_ylabel("Speedup Factor (x)")
    ax2.grid(True, ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def explain_kv_caching() -> str:
    return (
        "KV caching (Key-Value caching) stores previously computed Key (K) and Value (V) tensors "
        "for all past tokens in GPU/HBM memory during autoregressive decoding. At step t+1, the model "
        "computes Q, K, and V only for the single new token, appends K and V to the cache, and computes "
        "attention against the cached history. This avoids redundant matrix multiplications for earlier "
        "tokens, lowering latency and boosting throughput at the cost of higher VRAM/HBM usage."
    )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    graph_path = base_dir / "bonus_kv_caching_speedup.png"
    out_path = base_dir / "bonus_kv_caching_output.txt"

    stats = simulate_kv_cache_steps(num_tokens=128)
    plot_kv_cache_graph(int(stats["num_tokens"]), graph_path)
    explanation = explain_kv_caching()

    lines = [
        "Week 4 - Day 2 (Second Half) | Bonus Challenge: KV Caching",
        "=" * 64,
        "What is KV Caching & Why It Speeds Up Generation:",
        explanation,
        "",
        "Key Trade-offs:",
        "- Compute savings: Reuses K and V projections across decoding steps instead of recomputing.",
        "- Latency & throughput: Lower TPOT and higher tokens/sec for long responses.",
        "- Memory trade-off: Scales with batch_size * num_layers * seq_len * kv_heads * head_dim.",
        "",
        f"Simulation (T={int(stats['num_tokens'])} tokens):",
        f"  Without KV cache cumulative K/V steps: {stats['without_cache_steps']:.0f}",
        f"  With KV cache cumulative K/V steps:    {stats['with_cache_steps']:.0f}",
        f"  Average compute speedup factor:      {stats['speedup_factor']:.2f}x",
        f"  Graph file:                          {graph_path.name}",
    ]
    report = "\n".join(lines)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved output file: {out_path}")
    print(f"Saved graph file:  {graph_path}")


if __name__ == "__main__":
    main()