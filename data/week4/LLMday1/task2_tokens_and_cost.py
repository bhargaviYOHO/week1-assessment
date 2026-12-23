import json
import tiktoken


def get_encoding(model_or_encoding: str = "o200k_base"):
    try:
        return tiktoken.encoding_for_model(model_or_encoding)
    except KeyError:
        return tiktoken.get_encoding(model_or_encoding)


def count_tokens(text: str, enc) -> int:
    return len(enc.encode(text))


def word_count(text: str) -> int:
    return len(text.split())


def estimate_cost(input_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    """Estimate cost given token counts and prices per 1 million tokens."""
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return input_cost + output_cost


def check_context_windows(tokens: int) -> dict[str, bool]:
    return {
        "8k": tokens <= 8_192,
        "128k": tokens <= 128_000,
    }


def main() -> None:
    enc = get_encoding("o200k_base")

    texts = {
        "Sentence": (
            "Foundation models learn general patterns from massive datasets before task adaptation."
        ),
        "Paragraph": (
            "Tokenisation splits text into subword units so language models can handle rare words, "
            "code, and multiple languages efficiently. Because billing and context limits are measured "
            "in tokens rather than characters, understanding words-per-token ratios helps engineers "
            "predict latency, memory pressure, and monthly API spend accurately."
        ),
        "Page": (
            "Large Language Model Operations Notes\n\n"
            + (
                "Context windows define how much prompt, retrieved evidence, and generated output "
                "a model can attend to at once. In production RAG pipelines, chunking strategy and "
                "prompt compression directly impact both answer quality and cost per request. "
            )
            * 18
        ),
        "JSON object": json.dumps(
            {
                "ticket_id": "SUP-4092",
                "priority": "high",
                "channel": "web_chat",
                "customer": {"region": "IN", "plan": "enterprise"},
                "tags": ["billing", "invoice", "refund"],
            },
            indent=2,
        ),
        "Hindi sentence": "बड़े भाषा मॉडल विशाल डेटा से भाषा के पैटर्न सीखते हैं।",
    }

    rule_of_thumb = 0.75
    results = []

    print(f"{'Label':<16} {'Words':>6} {'Tokens':>7} {'Words/Tok':>10} {'vs 0.75':>9} {'<=8k':>6} {'<=128k':>7}")
    print("-" * 72)

    for label, text in texts.items():
        words = word_count(text)
        tokens = count_tokens(text, enc)
        wpt = words / tokens if tokens else 0.0
        diff = wpt - rule_of_thumb
        fits = check_context_windows(tokens)
        results.append((label, words, tokens, wpt, fits))
        print(
            f"{label:<16} {words:>6} {tokens:>7} {wpt:>10.2f} {diff:>+9.2f} "
            f"{str(fits['8k']):>6} {str(fits['128k']):>7}"
        )

    print("\nExpected-style summary:")
    summary = " | ".join(
        f"{label}: {words} words -> {tokens} tokens" for label, words, tokens, _, _ in results[:2]
    )
    print(summary)

    # Monthly cost estimation: 1000 chats/day * 30 days, 1500 input & 400 output tokens/chat
    days_per_month = 30
    chats_per_day = 1000
    total_chats = chats_per_day * days_per_month
    total_input_tokens = total_chats * 1500
    total_output_tokens = total_chats * 400

    # Current official pricing (USD per 1M tokens)
    pricing_profiles = {
        "OpenAI GPT-4.1 ($/1M)": (2.00, 8.00),
        "Claude Sonnet 5.6 ($/1M)": (2.00, 10.00),
        "Claude Haiku 5.5 (<=100K, $/1M)": (0.10, 0.50),
    }

    print(
        f"\nMonthly usage ({total_chats:,} chats): "
        f"{total_input_tokens:,} input tokens, {total_output_tokens:,} output tokens"
    )
    for profile, (price_in, price_out) in pricing_profiles.items():
        monthly_cost = estimate_cost(total_input_tokens, total_output_tokens, price_in, price_out)
        print(f"  {profile}: ${monthly_cost:,.2f} / month")


if __name__ == "__main__":
    main()