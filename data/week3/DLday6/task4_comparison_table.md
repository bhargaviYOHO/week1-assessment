# Task 4 Output Report

## Tokenizer Output
- Sentence 1: `I was charged twice for my subscription.`
  - Tokens: `['[CLS]', 'i', 'was', 'charged', 'twice', 'for', 'my', 'subscription', '.', '[SEP]', '[PAD]']`
  - Input IDs: `[101, 1045, 2001, 5338, 3807, 2005, 2026, 15002, 1012, 102, 0]`
  - Attention Mask: `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]`
- Sentence 2: `The app crashes whenever I export PDFs.`
  - Tokens: `['[CLS]', 'the', 'app', 'crashes', 'whenever', 'i', 'export', 'pdf', '##s', '.', '[SEP]']`
  - Input IDs: `[101, 1996, 10439, 19119, 7188, 1045, 9167, 11135, 2015, 1012, 102]`
  - Attention Mask: `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]`

## Comparison Table
| Model | Accuracy | Macro F1 | Training Time (s) | Inference Time / sample (ms) |
|---|---:|---:|---:|---:|
| TF-IDF + LogisticRegression | 1.0000 | 1.0000 | 0.06 | 0.04 |
| DistilBERT (fine-tuned) | 1.0000 | 1.0000 | 33.87 | 11.43 |

## BERT vs GPT
1. BERT uses a bidirectional encoder architecture that attends to both left and right tokens simultaneously.
2. GPT uses a causal (left-to-right) decoder architecture trained for autoregressive next-token prediction.
3. Encoder models like DistilBERT excel at classification, NER, and semantic similarity where full context matters.
4. Decoder models excel at open-ended generation, summarisation, and instruction following.
5. For customer feedback classification on a budget, DistilBERT/BERT is preferred for lower latency and serving cost.
