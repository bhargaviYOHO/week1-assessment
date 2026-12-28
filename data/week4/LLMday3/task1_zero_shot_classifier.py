from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

VALID_CATEGORIES = {"Billing", "Technical", "Account", "Shipping", "General"}
VALID_PRIORITIES = {"Low", "Medium", "High", "Critical"}


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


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


def mock_classify(version: str, ticket_text: str) -> str:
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

    if version == "v2":
        return f"Category: {pred['category']} | Priority: {pred['priority']} (needs review)"
    if version == "v3":
        if pred["priority"] == "Critical":
            pred["priority"] = "Urgent"
        return json.dumps(pred)
    return json.dumps(pred)


def classify_with_gemini(system_prompt: str, ticket_text: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=f"Ticket: {ticket_text}",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
        ),
    )
    return response.text or ""


def evaluate_version(
    version: str,
    prompt_path: Path,
    tickets: list[dict[str, Any]],
    model: str,
    use_mock: bool,
) -> dict[str, Any]:
    system_prompt = load_prompt(prompt_path)
    records: list[dict[str, Any]] = []
    exact_matches = 0
    valid_schema_count = 0

    for ticket in tickets:
        raw = (
            mock_classify(version, ticket["text"])
            if use_mock
            else classify_with_gemini(system_prompt, ticket["text"], model)
        )
        parsed = parse_prediction(raw)
        schema_ok = (
            parsed["category"] in VALID_CATEGORIES
            and parsed["priority"] in VALID_PRIORITIES
        )
        if schema_ok:
            valid_schema_count += 1

        is_correct = (
            parsed["category"] == ticket["category"]
            and parsed["priority"] == ticket["priority"]
        )
        if is_correct:
            exact_matches += 1

        records.append(
            {
                "id": ticket["id"],
                "expected": f"{ticket['category']}/{ticket['priority']}",
                "predicted": f"{parsed['category']}/{parsed['priority']}",
                "correct": is_correct,
                "raw": raw,
            }
        )

    total = len(tickets)
    return {
        "version": version,
        "correct": exact_matches,
        "total": total,
        "accuracy": (exact_matches / total) if total else 0.0,
        "schema_valid": f"{valid_schema_count}/{total}",
        "records": records,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    tickets = json.loads((base_dir / "task1_tickets.json").read_text(encoding="utf-8"))

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    use_mock = not bool(os.getenv("GEMINI_API_KEY"))

    versions = [
        ("v1", base_dir / "prompts" / "v1.txt"),
        ("v2", base_dir / "prompts" / "v2.txt"),
        ("v3", base_dir / "prompts" / "v3.txt"),
    ]

    lines = [
        "Week 4 - Day 3 | Task 1: System Prompts & Zero-Shot",
        f"Mode: {'mock' if use_mock else f'gemini:{model}'}",
        "=" * 54,
    ]

    for version, path in versions:
        res = evaluate_version(version, path, tickets, model, use_mock)
        lines.append(
            f"{version}: {res['correct']}/{res['total']} "
            f"({res['accuracy'] * 100:.0f}%) | schema_valid={res['schema_valid']}"
        )
        for rec in res["records"]:
            mark = "OK" if rec["correct"] else "DIFF"
            lines.append(
                f"  [{mark}] {rec['id']} expected={rec['expected']} "
                f"pred={rec['predicted']} raw={rec['raw']}"
            )
        lines.append("-" * 54)

    output_text = "\n".join(lines) + "\n"
    out_path = base_dir / "task1_zero_shot_output.txt"
    out_path.write_text(output_text, encoding="utf-8")
    print(output_text)


if __name__ == "__main__":
    main()