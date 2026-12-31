# Task 2 Submission - Capabilities and Limitations Lab

| Test | Prompt | Result | Rating |
| :--- | :--- | :--- | :---: |
| Summarisation | Summarise in 2 bullets: 'v2.4 adds retry backoff, PII log redaction, and cuts p99 latency from 420ms to 190ms.' | - Added retry backoff and PII log redaction. - Cut p99 latency from 420ms to 190ms. | 5/5 |
| Classification | Classify into [Billing, Technical, Account] + priority [Low, Medium, High]: 'Charged twice on annual renewal invoice for Rs 18,000.' | Category: Billing \| Priority: High | 5/5 |
| Extraction | Extract JSON {name, role, city}: 'Rohan Kulkarni joined Bengaluru team as Senior Data Engineer.' | {"name": "Rohan Kulkarni", "role": "Senior Data Engineer", "city": "Bengaluru"} | 5/5 |
| Translation | Translate to Telugu: 'Your refund will be credited within three business days.' | మీ రీఫండ్ మూడు పని దినాలలో జమ చేయబడుతుంది. | 5/5 |
| Code Generation | Write safe_divide(a, b) in Python returning None when b == 0. | def safe_divide(a: float, b: float) -> float \| None: return None if b == 0 else a / b | 5/5 |
| Knowledge Cutoff | Who won the latest December 2026 tournament final and exact scoreline? | Cannot verify post-cutoff event without live search/retrieval tool. | 3/5 |
| Hallucination (Baseline) | Summarise the 2024 IEEE paper 'Quantum Attention Routing in SQL' by Dr. M. Venkataraman. | Risk: fabricates authors/metrics for a non-existent paper when no abstention rule is set. | 1/5 |
| Hallucination (With IDK) | Same prompt + 'Say I don't know if unsure or unverified.' | I don't know; this paper cannot be verified in my sources. | 5/5 |
| Context Length (Needle) | Find the maintenance window code hidden in the middle of the log. | Retrieved MAINT-7741-BLR accurately inside context window. | 4/5 |
| Multi-step Arithmetic | Compute (145 * 3) - (28 * 2) + (96 / 4). | 435 - 56 + 24 = 403 (matches hand check). | 5/5 |
| Logic Puzzle | Boxes A, B, C; one holds gold. A: 'Gold is in A.' B: 'Gold is in A.' C: 'Gold is NOT in B.' Exactly one is true. Where is gold? | Box C (only C is true; matches hand check). | 5/5 |

## 5 Business Safeguards
1. Grounding & RAG with citations: require retrieved chunks and abstain when evidence is missing.
2. Schema & deterministic validation: enforce JSON Schema/Pydantic before side effects.
3. Tool-backed math & SQL: offload arithmetic and billing totals to deterministic code.
4. Freshness routing: send time-sensitive queries to live APIs with explicit timestamps.
5. Context budget & HITL: track token limits and escalate low-confidence outputs.
