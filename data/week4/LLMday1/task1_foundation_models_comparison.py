from pathlib import Path

REPORT_CONTENT = """# Week 4 - Day 1: Foundation Models Comparison

| Model family | Owner | Open or closed weights | Context window | Strengths | Typical use |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT** (GPT-4 / 4o / 4.1) | OpenAI | Closed weights | Varies by tier (up to 128K-1M tokens) | Strong reasoning, coding, instruction following, multimodal I/O | Assistants, coding agents, API workflows |
| **Claude** (Claude 3.5 / 3.7 / 4) | Anthropic | Closed weights | 200K tokens (varies by tier) | Nuanced writing, synthesis, safety alignment, coding | Support bots, drafting, document analysis |
| **Llama** (Llama 3 / 4) | Meta | Open weights (custom license) | Varies by release (128K+ tokens) | Self-hostable, fine-tunable, VPC/on-prem control | Private RAG, air-gapped document tools |
| **Gemini** (Gemini 1.5 / 2.x) | Google | Closed weights (Gemma open) | Up to 1M-2M tokens (varies by tier) | Native multimodality (text, code, audio, video), long context | Large PDF/video ingestion, repo Q&A |

## Pre-Trained on Massive Text & Foundation Model
1. Pre-trained on massive text means learning grammar, facts, and reasoning patterns by predicting tokens across huge text corpora before task tuning.
2. A foundation model is a large, general-purpose model produced by that pre-training to act as a base for many tasks.
3. Instead of training separate models from scratch, teams adapt it via prompting, RAG, or fine-tuning.
4. This significantly reduces data collection and compute costs for specialised applications.
5. In short: pre-training is the learning phase; the foundation model is the reusable base.

## 5 Tasks Without Retraining
1. Summarising support tickets, articles, or meeting notes.
2. Drafting and rewriting emails, policies, or documentation.
3. Translating between languages and normalising tone.
4. Extracting structured data (such as JSON) from logs or invoices.
5. Explaining, reviewing, or refactoring code snippets.

## Model Selection & Justification
- **Customer-support bot - Claude (API):** Low operational overhead, strong instruction adherence, reliable tone control, and built-in guardrails for live user chats.
- **Private on-premise document tool - Llama (open weights):** Runs inside an internal VPC or on-prem servers so confidential files never leave the network, while supporting quantisation and fine-tuning.

## Sources Used
- OpenAI Platform Models Docs: https://platform.openai.com/docs/models
- Anthropic Claude Docs: https://docs.anthropic.com/
- Meta Llama: https://www.llama.com/
- Google AI for Developers (Gemini API Docs): https://ai.google.dev/gemini-api/docs
"""


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    output_path = script_dir / "task1_foundation_models_comparison.md"
    output_path.write_text(REPORT_CONTENT.strip() + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()