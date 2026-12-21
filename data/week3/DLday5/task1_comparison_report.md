# Part 2 - Task 1: DistilBERT vs TF-IDF Baseline Comparison

| Model | Accuracy (Val / Test) | Macro F1 (Val / Test) | Training time | Inference time per ticket |
| --- | --- | --- | --- | --- |
| TF-IDF + LogReg (category) | 1.0 / 1.0 | 1.0 / 1.0 | 0.108s | 0.028 ms |
| DistilBERT (category) | 1.0 / 1.0 | 1.0 / 1.0 | 165.726s | 22.677 ms |

## Analysis
- Where DistilBERT wins: Paraphrased wording, synonyms, subtle context, and edge cases.
- Where baseline is good enough: High-volume keyword/template tickets with tight latency and cost limits.

## 5-Line Justification
1. Deploy TF-IDF + LogisticRegression for real-time ticket routing.
2. It matches DistilBERT accuracy on structured/template tickets while running far faster on CPU.
3. Infrastructure cost stays near zero without requiring GPU instances or heavy memory.
4. Reserve DistilBERT for offline/async triage or noisy, paraphrased, and multilingual tickets.
5. Re-label priority with real urgency cues before deploying any priority classifier.
