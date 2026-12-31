import json
from dataclasses import dataclass
import tiktoken


@dataclass(frozen=True)
class ModelSpec:
    family: str
    owner: str
    weights: str
    context_window_tokens: int
    strengths: str
    source_url: str


MODEL_FAMILIES = [
    ModelSpec(
        family="GPT",
        owner="OpenAI",
        weights="Closed",
        context_window_tokens=128_000,
        strengths="General reasoning, coding, tool use, instruction following",
        source_url="https://platform.openai.com/docs/models",
    ),
    ModelSpec(
        family="Claude",
        owner="Anthropic",
        weights="Closed",
        context_window_tokens=200_000,
        strengths="Long-context synthesis, nuanced writing, careful instruction adherence",
        source_url="https://docs.anthropic.com/en/docs/about-claude/models",
    ),
    ModelSpec(
        family="Llama",
        owner="Meta",
        weights="Open weights",
        context_window_tokens=128_000,
        strengths="Self-hosting, fine-tuning, data privacy on VPC/on-prem hardware",
        source_url="https://www.llama.com/docs/overview",
    ),
    ModelSpec(
        family="Gemini",
        owner="Google",
        weights="Closed (Gemma is open)",
        context_window_tokens=1_000_000,
        strengths="Native multimodality, very large context windows, Google ecosystem",
        source_url="https://ai.google.dev/gemini-api/docs/models",
    ),
]


SAMPLE_TEXTS = {
    "sentence": (
        "Customer support tickets should be triaged by urgency before routing."
    ),
    "paragraph": (
        "Large language models predict the next token given prior context. "
        "In production systems, teams pair model routing with structured outputs, "
        "retrieval grounding, and automated evaluations to keep latency and "
        "hallucinations under control."
    ),
    "page": (
        "Quarterly Engineering Review\n\n"
        + " ".join(
            [
                "Service reliability improved after introducing idempotent retries "
                "and stricter timeout budgets across upstream services."
                for _ in range(28)
            ]
        )
    ),
    "json": json.dumps(
        {
            "ticket_id": "TCK-4092",
            "category": "Billing",
            "priority": "high",
            "customer": {"region": "IN", "plan": "enterprise"},
            "tags": ["invoice", "gst", "refund"],
        },
        indent=2,
    ),
    "tamil_sentence": "வாடிக்கையாளர் சேவை குழு இன்று மாலைக்குள் பதிலளிக்கும்.",
}


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    price_in: float,
    price_out: float,
) -> float:
    """Estimate cost in USD given prices per 1M tokens."""
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return round(input_cost + output_cost, 6)


def count_words(text: str) -> int:
    return len(text.split())


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")

    token_rows = []
    for name, text in SAMPLE_TEXTS.items():
        tokens = len(enc.encode(text))
        words = count_words(text)
        words_per_token = round(words / tokens, 3) if tokens else 0.0
        fits_8k = tokens <= 8_192
        fits_128k = tokens <= 131_072
        token_rows.append(
            {
                "text_type": name,
                "words": words,
                "tokens": tokens,
                "words_per_token": words_per_token,
                "fits_8k": fits_8k,
                "fits_128k": fits_128k,
            }
        )

    # Example monthly usage: 1000 chats/day * 30 days = 30,000 chats
    chats_per_month = 1_000 * 30
    monthly_input_tokens = chats_per_month * 1_500
    monthly_output_tokens = chats_per_month * 400

    # Placeholder per-1M-token rates (replace with current vendor billing rates)
    sample_price_in = 2.50
    sample_price_out = 10.00
    monthly_cost_usd = estimate_cost(
        monthly_input_tokens,
        monthly_output_tokens,
        sample_price_in,
        sample_price_out,
    )

    output_payload = {
        "encoding": "cl100k_base",
        "models": [m.__dict__ for m in MODEL_FAMILIES],
        "token_counts": token_rows,
        "monthly_usage": {
            "chats_per_day": 1_000,
            "days": 30,
            "input_tokens_per_chat": 1_500,
            "output_tokens_per_chat": 400,
            "total_input_tokens": monthly_input_tokens,
            "total_output_tokens": monthly_output_tokens,
            "assumptions_usd_per_1m": {
                "price_in": sample_price_in,
                "price_out": sample_price_out,
            },
            "estimated_monthly_cost_usd": monthly_cost_usd,
        },
    }

    output_path = "task1_output.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(f"Wrote {output_path}")
    for row in token_rows:
        print(row)
    print(f"Monthly cost (USD): {monthly_cost_usd}")


if __name__ == "__main__":
    main()