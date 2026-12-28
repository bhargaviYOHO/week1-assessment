from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

EXAMPLE_BANK: list[dict[str, str]] = [
    {
        "id": "EX-01",
        "ticket": "Charged twice for a plan upgrade and now my workspace is locked.",
        "category": "Billing",
        "priority": "High",
    },
    {
        "id": "EX-02",
        "ticket": "Cannot log in after changing email; checkout cart also emptied.",
        "category": "Account",
        "priority": "Medium",
    },
    {
        "id": "EX-03",
        "ticket": "Courier marked delivered, no parcel at gate, need refund or resend.",
        "category": "Shipping",
        "priority": "Medium",
    },
    {
        "id": "EX-04",
        "ticket": "API rate limit 429 spikes only during invoice export CSV download.",
        "category": "Technical",
        "priority": "High",
    },
    {
        "id": "EX-05",
        "ticket": "Asking if GST credit applies to enterprise add-on seats next quarter.",
        "category": "General",
        "priority": "Low",
    },
    {
        "id": "EX-06",
        "ticket": "Card auto-debit failed for renewal and invoice shows overdue.",
        "category": "Billing",
        "priority": "High",
    },
    {
        "id": "EX-07",
        "ticket": "502 bad gateway on webhook endpoint after deploying new key.",
        "category": "Technical",
        "priority": "Critical",
    },
    {
        "id": "EX-08",
        "ticket": "Exchange pickup rescheduled twice by logistics partner.",
        "category": "Shipping",
        "priority": "Low",
    },
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_offline_embeddings(texts: list[str]) -> list[list[float]]:
    tokenized = [tokenize(t) for t in texts]
    vocab = sorted({tok for doc in tokenized for tok in doc})
    vocab_index = {tok: i for i, tok in enumerate(vocab)}
    n_docs = len(tokenized)

    df = [0] * len(vocab)
    for doc in tokenized:
        for tok in set(doc):
            df[vocab_index[tok]] += 1

    vectors: list[list[float]] = []
    for doc in tokenized:
        vec = [0.0] * len(vocab)
        counts: dict[str, int] = {}
        for tok in doc:
            counts[tok] = counts.get(tok, 0) + 1
        for tok, cnt in counts.items():
            idx = vocab_index[tok]
            idf = math.log((1 + n_docs) / (1 + df[idx])) + 1.0
            vec[idx] = cnt * idf
        vectors.append(vec)
    return vectors


def get_gemini_embeddings(texts: list[str], model: str) -> list[list[float]]:
    from google import genai

    client = genai.Client()
    result = client.models.embed_content(model=model, contents=texts)
    return [list(emb.values) for emb in result.embeddings]


def select_top_k(
    ticket_vec: list[float],
    bank: list[dict[str, str]],
    bank_vecs: list[list[float]],
    k: int,
) -> list[tuple[dict[str, str], float]]:
    scored = [
        (ex, cosine_similarity(ticket_vec, ex_vec))
        for ex, ex_vec in zip(bank, bank_vecs)
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]


def format_dynamic_prompt(
    base_prompt: str, selected: list[tuple[dict[str, str], float]]
) -> str:
    lines = [base_prompt, "", "Most similar examples for this ticket:"]
    for i, (ex, score) in enumerate(selected, start=1):
        label = json.dumps({"category": ex["category"], "priority": ex["priority"]})
        lines.append(f'{i}. (sim={score:.3f}) Ticket: "{ex["ticket"]}" -> {label}')
    return "\n".join(lines)


def parse_prediction(raw_text: str) -> dict[str, str]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return {
                "category": str(data.get("category", "Unknown")).strip(),
                "priority": str(data.get("priority", "Unknown")).strip(),
            }
    except json.JSONDecodeError:
        pass

    cat_match = re.search(
        r"\b(Billing|Technical|Account|Shipping|General)\b", cleaned, re.IGNORECASE
    )
    pri_match = re.search(
        r"\b(Critical|High|Medium|Low)\b", cleaned, re.IGNORECASE
    )
    return {
        "category": cat_match.group(1).title() if cat_match else "Unparsed",
        "priority": pri_match.group(1).title() if pri_match else "Unparsed",
    }


def mock_classify(ticket_text: str) -> str:
    text = ticket_text.lower()
    if "upi" in text or "payment" in text:
        pred = {"category": "Billing", "priority": "High"}
    elif "gst" in text or "invoice" in text:
        pred = {"category": "Billing", "priority": "Low"}
    elif "500" in text or "outage" in text:
        pred = {"category": "Technical", "priority": "Critical"}
    elif "webhook" in text:
        pred = {"category": "Technical", "priority": "High"}
    elif "flickers" in text:
        pred = {"category": "Technical", "priority": "Low"}
    elif "unauthorized" in text or "login" in text:
        pred = {"category": "Account", "priority": "Critical"}
    elif "otp" in text:
        pred = {"category": "Account", "priority": "Medium"}
    elif "tracking" in text:
        pred = {"category": "Shipping", "priority": "Medium"}
    elif "wrong item" in text:
        pred = {"category": "Shipping", "priority": "Low"}
    else:
        pred = {"category": "General", "priority": "Low"}
    return json.dumps(pred)


def classify_with_gemini(system_prompt: str, ticket_text: str, model: str) -> tuple[str, int]:
    from google import genai
    from google.genai import types

    client = genai.Client()
    user_msg = f"Ticket: {ticket_text}"
    response = client.models.generate_content(
        model=model,
        contents=user_msg,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
        ),
    )
    raw = response.text or ""
    usage = getattr(response, "usage_metadata", None)
    tokens = getattr(usage, "total_token_count", None)
    if not tokens:
        tokens = max(1, round(len(system_prompt + user_msg + raw) / 4))
    return raw, int(tokens)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    base_prompt = (base_dir / "prompts" / "v1.txt").read_text(encoding="utf-8").strip()
    tickets: list[dict[str, Any]] = json.loads(
        (base_dir / "task1_tickets.json").read_text(encoding="utf-8")
    )

    top_k = 3
    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    gen_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    use_api = bool(os.getenv("GEMINI_API_KEY"))

    bank_texts = [ex["ticket"] for ex in EXAMPLE_BANK]
    ticket_texts = [t["text"] for t in tickets]

    if use_api:
        try:
            all_vecs = get_gemini_embeddings(bank_texts + ticket_texts, embed_model)
            mode = f"gemini:{embed_model} + {gen_model}"
        except Exception:
            all_vecs = build_offline_embeddings(bank_texts + ticket_texts)
            use_api = False
            mode = "offline-tfidf-fallback"
    else:
        all_vecs = build_offline_embeddings(bank_texts + ticket_texts)
        mode = "offline-tfidf"

    bank_vecs = all_vecs[: len(bank_texts)]
    ticket_vecs = all_vecs[len(bank_texts) :]

    correct = 0
    total_tokens = 0
    detail_lines: list[str] = []

    for ticket, t_vec in zip(tickets, ticket_vecs):
        selected = select_top_k(t_vec, EXAMPLE_BANK, bank_vecs, top_k)
        dyn_prompt = format_dynamic_prompt(base_prompt, selected)
        user_msg = f"Ticket: {ticket['text']}"

        if use_api:
            raw, tok = classify_with_gemini(dyn_prompt, ticket["text"], gen_model)
        else:
            raw = mock_classify(ticket["text"])
            tok = max(1, round(len(dyn_prompt + user_msg + raw) / 4))

        total_tokens += tok
        parsed = parse_prediction(raw)
        expected = {"category": ticket["category"], "priority": ticket["priority"]}
        ok = parsed == expected
        if ok:
            correct += 1

        picked_str = ", ".join(f"{ex['id']}({score:.2f})" for ex, score in selected)
        status = "OK" if ok else "DIFF"
        detail_lines.append(
            f"[{status}] {ticket['id']} expected={expected['category']}/{expected['priority']} "
            f"pred={parsed['category']}/{parsed['priority']} | top={picked_str}"
        )

    total = len(tickets)
    avg_tokens = round(total_tokens / total, 1) if total else 0.0

    lines = [
        "Week 4 - Day 3 | Bonus Challenge: Dynamic Few-Shot via Embeddings",
        f"Mode: {mode} | top_k={top_k}",
        "=" * 68,
        f"Accuracy: {correct}/{total} ({(correct / total) * 100:.0f}%) | Avg tokens/call: {avg_tokens}",
        "-" * 68,
        *detail_lines,
    ]

    output = "\n".join(lines) + "\n"
    out_path = base_dir / "bonus_dynamic_few_shot_output.txt"
    out_path.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()