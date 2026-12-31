# Task 3 Submission - Transformer Concepts in Code

## 4x4 Attention Matrix (Row sums = 1.0)
```json
[[0.311, 0.268, 0.2145, 0.2065], [0.2339, 0.3481, 0.314, 0.104], [0.2763, 0.2754, 0.2167, 0.2316], [0.1472, 0.1917, 0.1558, 0.5053]]
```

## 6-Line Summary
1. Encoder-only models (BERT) use bidirectional attention for classification, extraction, and fill-mask.
2. Decoder-only models (GPT, Llama) use causal masking for next-token generation.
3. RNNs process tokens sequentially, creating a training bottleneck.
4. Transformers compute attention across all tokens in parallel on GPUs.
5. Self-attention keeps path length O(1) between distant tokens, reducing vanishing gradients.
6. Positional encodings supply order without recurrence.
