# Task 1 Submission - Models, Tokens and Cost

## 1. Model Families Comparison
| Family | Owner | Weights | Context Window | Strengths | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GPT | OpenAI | Closed | 128k (verify) | General reasoning, coding, tool use | https://platform.openai.com/docs/models |
| Claude | Anthropic | Closed | 200k (verify) | Long-context synthesis, writing | https://docs.anthropic.com/en/docs/about-claude/models |
| Llama | Meta | Open weights | 128k (verify) | Self-hosting, fine-tuning, privacy | https://www.llama.com/docs/overview |
| Gemini | Google | Closed (Gemma: open) | 1M (verify) | Multimodality, large context | https://ai.google.dev/gemini-api/docs/models |

## 2. Token Counts (tiktoken)
| Text Type | Words | Tokens | Words/Token | Fits 8k | Fits 128k |
| :--- | :---: | :---: | :---: | :---: | :---: |
| sentence | 10 | 12 | 0.833 | True | True |
| paragraph | 32 | 38 | 0.842 | True | True |
| page | 395 | 481 | 0.821 | True | True |
| json | 21 | 68 | 0.309 | True | True |
| tamil_sentence | 6 | 75 | 0.080 | True | True |

## 3. Monthly Cost Estimate
- Chats/month: 30,000 (1,000/day x 30 days)
- Input tokens: 45,000,000 (1,500/chat)
- Output tokens: 12,000,000 (400/chat)
- Assumptions: $2.50 / 1M input, $10.00 / 1M output
- Estimated monthly cost: $232.50 USD

## 4. Recommendations (5 Lines)
1. Public customer-support bot: GPT or Gemini (managed API) for fast responses and low ops overhead.
2. Private on-premise tool: Llama (open weights) to keep sensitive data inside your network.
3. Trade-off: Managed APIs ease upgrades; self-hosted Llama prioritizes data sovereignty.
4. Context windows: All 5 samples fit 8k and 128k, though long chat histories need truncation/RAG.
5. Verify current vendor pricing before finalizing production spend.
