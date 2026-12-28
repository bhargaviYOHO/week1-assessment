from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TicketTriageWithConfidence(BaseModel):
    category: str = Field(min_length=1)
    priority: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "C-01",
        "text": "UPI payment failed twice on checkout; money debited, order not placed.",
        "expected": ("Billing", "High"),
        "ambiguous": False,
    },
    {
        "id": "C-02",
        "text": "Production API returning HTTP 500 for all customers.",
        "expected": ("Technical", "Critical"),
        "ambiguous": False,
    },
    {
        "id": "C-03",
        "text": "Need GST invoice PDF with our GSTIN for last month.",
        "expected": ("Billing", "Low"),
        "ambiguous": False,
    },
    {
        "id": "C-04",
        "text": "Tracking shows out for delivery for 2 days; no parcel yet.",
        "expected": ("Shipping", "Medium"),
        "ambiguous": False,
    },
    {
        "id": "C-05",
        "text": "Do you offer annual discounts for 25 seats?",
        "expected": ("General", "Low"),
        "ambiguous": False,
    },
    {
        "id": "C-06",
        "text": "Charged twice after changing login email; cart vanished and app froze.",
        "expected": ("Billing", "High"),
        "ambiguous": True,
    },
    {
        "id": "C-07",
        "text": "Parcel marked delivered, bank SMS shows refund pending, can't sign in.",
        "expected": ("Shipping", "Medium"),
        "ambiguous": True,
    },
    {
        "id": "C-08",
        "text": "Webhook 429 only during GST export; maybe billing or rate limit?",
        "expected": ("Technical", "High"),
        "ambiguous": True,
    },
    {
        "id": "C-09",
        "text": "Account locked right after card retry on courier exchange.",
        "expected": ("Account", "High"),
        "ambiguous": True,
    },
    {
        "id": "C-10",
        "text": "??? unclear ticket - need help asap maybe.",
        "expected": ("General", "Medium"),
        "ambiguous": True,
    },
]


def mock_predict(case: dict[str, Any]) -> TicketTriageWithConfidence:
    cat, pri = case["expected"]
    if not case["ambiguous"]:
        return TicketTriageWithConfidence(category=cat, priority=pri, confidence=0.94)
    # Deliberately overconfident on C-06 and C-08 to test calibration
    if case["id"] == "C-06":
        return TicketTriageWithConfidence(category="Account", priority="High", confidence=0.91)
    if case["id"] == "C-08":
        return TicketTriageWithConfidence(category="Billing", priority="High", confidence=0.86)
    if case["id"] == "C-07":
        return TicketTriageWithConfidence(category="Shipping", priority="Medium", confidence=0.58)
    if case["id"] == "C-09":
        return TicketTriageWithConfidence(category="Account", priority="Medium", confidence=0.61)
    return TicketTriageWithConfidence(category="General", priority="Low", confidence=0.35)


def predict_with_gemini(text: str, model: str) -> TicketTriageWithConfidence:
    from google import genai
    from google.genai import types

    client = genai.Client()
    system_instruction = (
        "Classify the support ticket into category (Billing, Technical, Account, Shipping, General), "
        "priority (Low, Medium, High, Critical), and confidence (0.0 to 1.0). "
        "Reserve confidence >= 0.85 only when the ticket is unambiguous."
    )
    response = client.models.generate_content(
        model=model,
        contents=f"Ticket: {text}",
        config=types.GenerateContentConfig(
            temperature=0.0,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=TicketTriageWithConfidence,
        ),
    )
    raw = (response.text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned := raw, flags=re.IGNORECASE)
    return TicketTriageWithConfidence.model_validate(json.loads(cleaned))


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    base_dir.mkdir(parents=True, exist_ok=True)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    use_api = bool(os.getenv("GEMINI_API_KEY"))
    mode = f"gemini:{model}" if use_api else "offline-mock"

    records: list[dict[str, Any]] = []
    for case in TEST_CASES:
        pred = predict_with_gemini(case["text"], model) if use_api else mock_predict(case)
        expected_pair = case["expected"]
        pred_pair = (pred.category, pred.priority)
        correct = pred_pair == expected_pair
        records.append(
            {
                "id": case["id"],
                "ambiguous": case["ambiguous"],
                "expected": f"{expected_pair[0]}/{expected_pair[1]}",
                "pred": f"{pred_pair[0]}/{pred_pair[1]}",
                "confidence": round(pred.confidence, 2),
                "correct": correct,
            }
        )

    correct_flags = [1.0 if r["correct"] else 0.0 for r in records]
    confs = [r["confidence"] for r in records]

    high_conf = [r for r in records if r["confidence"] >= 0.8]
    low_conf = [r for r in records if r["confidence"] < 0.8]

    high_acc = (
        sum(1 for r in high_conf if r["correct"]) / len(high_conf) if high_conf else 0.0
    )
    low_acc = (
        sum(1 for r in low_conf if r["correct"]) / len(low_conf) if low_conf else 0.0
    )
    brier = sum((c - y) ** 2 for c, y in zip(confs, correct_flags)) / len(records)
    corr = pearson_r(confs, correct_flags)

    # 3-bin ECE
    bins = [(0.0, 0.5), (0.5, 0.8), (0.8, 1.01)]
    ece = 0.0
    for lo, hi in bins:
        bucket = [r for r in records if lo <= r["confidence"] < hi]
        if bucket:
            avg_c = sum(r["confidence"] for r in bucket) / len(bucket)
            avg_y = sum(1.0 for r in bucket if r["correct"]) / len(bucket)
            ece += (len(bucket) / len(records)) * abs(avg_c - avg_y)

    verdict = (
        "MEANINGFUL (well-calibrated)"
        if (high_acc > low_acc and ece < 0.25)
        else "PARTIALLY MEANINGFUL / OVERCONFIDENT (needs threshold tuning or logprobs)"
    )

    lines = [
        "Week 4 - Day 3 (Second Half) | Bonus Challenge: Confidence Field Evaluation",
        f"Mode: {mode}",
        "=" * 76,
        "ID   | Ambiguous | Expected          | Predicted         | Conf | Correct",
        "-----|-----------|-------------------|-------------------|------|--------",
    ]
    for r in records:
        lines.append(
            f"{r['id']:<4} | {str(r['ambiguous']):<9} | {r['expected']:<17} | "
            f"{r['pred']:<17} | {r['confidence']:<4.2f} | {r['correct']}"
        )

    lines.extend(
        [
            "",
            "Calibration Metrics:",
            f"- High-confidence (>=0.80) accuracy: {sum(1 for r in high_conf if r['correct'])}/{len(high_conf)} ({high_acc * 100:.1f}%)",
            f"- Low-confidence  (<0.80) accuracy: {sum(1 for r in low_conf if r['correct'])}/{len(low_conf)} ({low_acc * 100:.1f}%)",
            f"- Brier score (lower is better): {brier:.4f}",
            f"- ECE (3-bin, lower is better): {ece:.4f}",
            f"- Pearson r (confidence vs correctness): {corr:.3f}",
            f"- Verdict: {verdict}",
        ]
    )

    output = "\n".join(lines) + "\n"
    out_path = base_dir / "bonus_confidence_output.txt"
    out_path.write_text(output, encoding="utf-8")
    print(f"Wrote output to: {out_path}")
    print(output)


if __name__ == "__main__":
    main()