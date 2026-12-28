from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

WORD_PROBLEMS: list[dict[str, Any]] = [
    {
        "id": "WP-1",
        "question": "A shopkeeper buys 12 notebooks at ₹45 each and sells them for ₹60 each. What is the total profit in ₹?",
        "answer": "180",
    },
    {
        "id": "WP-2",
        "question": "A train travels 180 km in 3 hours and then 120 km in 2 hours. What is the average speed in km/h?",
        "answer": "60",
    },
    {
        "id": "WP-3",
        "question": "A project has 48 tasks. 25% are completed on Monday and 12 tasks on Tuesday. How many tasks remain?",
        "answer": "24",
    },
    {
        "id": "WP-4",
        "question": "An item costs ₹1,200 after a 20% discount. What was the original price in ₹?",
        "answer": "1500",
    },
    {
        "id": "WP-5",
        "question": "Three servers handle 900 requests/min together in a 1:2:3 ratio. How many requests/min does the busiest server handle?",
        "answer": "450",
    },
]

CREATIVE_PROMPT = "Write a 1-sentence tagline for an Indian UPI expense-tracker app."


def extract_number(text: str) -> str:
    cleaned = text.replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not matches:
        return ""
    val = matches[-1]
    return str(int(float(val))) if float(val).is_integer() else val


def mock_word_problem(question: str, use_cot: bool) -> str:
    q = question.lower()
    if "12 notebooks" in q:
        ans, steps = "180", "Profit per book = 60 - 45 = 15; 12 * 15 = 180."
    elif "180 km" in q:
        ans, steps = "60", "Total distance = 300 km; total time = 5 h; speed = 300 / 5 = 60."
    elif "48 tasks" in q:
        ans, steps = "24", "25% of 48 = 12; remaining = 48 - 12 - 12 = 24."
    elif "1,200" in q or "1200" in q:
        ans, steps = "1500", "Price / 0.8 = 1500."
    else:
        ans, steps = "450", "Parts = 1+2+3 = 6; busiest = (3/6)*900 = 450."

    if use_cot:
        return f"Step-by-step: {steps} Final answer: {ans}"
    if "48 tasks" in q:
        return "36"
    return ans


def mock_creative(run_idx: int, temperature: float, top_p: float) -> str:
    pool_low = [
        "Track every rupee in real time with UPI.",
        "Instant UPI spend clarity for everyday India.",
    ]
    pool_mid = [
        "Every UPI tap, neatly budgeted before payday.",
        "Split chai, track EMIs, stay ahead of every rupee.",
        "Your UPI ledger, minus the spreadsheet headache.",
        "Smart rupee habits built for instant UPI payments.",
        "See where your salary goes one scan at a time.",
    ]
    pool_high = [
        "From auto-rickshaws to SIPs—tame the UPI rush!",
        "Rupees move fast; outsmart them with one glance.",
        "Midnight momos or monthly rent—zero blind spots.",
        "Turn chaotic QR scans into calm cashflow.",
        "Bharat's pocket CFO for every single swipe.",
    ]
    if temperature <= 0.1 or top_p <= 0.35:
        return pool_low[run_idx % len(pool_low)]
    if temperature < 1.0:
        return pool_mid[run_idx % len(pool_mid)]
    return pool_high[run_idx % len(pool_high)]


def call_gemini(
    prompt: str,
    model: str,
    temperature: float,
    top_p: float,
    system_instruction: str | None = None,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()
    config = types.GenerateContentConfig(
        temperature=temperature,
        top_p=top_p,
        system_instruction=system_instruction,
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )
    return (response.text or "").strip()


def run_word_problems(model: str, use_api: bool) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    direct_correct = 0
    cot_correct = 0

    for wp in WORD_PROBLEMS:
        q = wp["question"]
        expected = wp["answer"]

        if use_api:
            direct_raw = call_gemini(q, model, temperature=0.0, top_p=0.95)
            cot_raw = call_gemini(
                f"{q}\nThink step by step.", model, temperature=0.0, top_p=0.95
            )
        else:
            direct_raw = mock_word_problem(q, use_cot=False)
            cot_raw = mock_word_problem(q, use_cot=True)

        direct_pred = extract_number(direct_raw)
        cot_pred = extract_number(cot_raw)

        d_ok = direct_pred == expected
        c_ok = cot_pred == expected
        direct_correct += int(d_ok)
        cot_correct += int(c_ok)

        results.append(
            {
                "id": wp["id"],
                "expected": expected,
                "direct_pred": direct_pred,
                "direct_ok": d_ok,
                "cot_pred": cot_pred,
                "cot_ok": c_ok,
            }
        )

    return {
        "rows": results,
        "direct_score": f"{direct_correct}/{len(WORD_PROBLEMS)}",
        "cot_score": f"{cot_correct}/{len(WORD_PROBLEMS)}",
    }


def run_temperature_sweep(model: str, use_api: bool) -> dict[float, list[str]]:
    temps = [0.0, 0.7, 1.2]
    out: dict[float, list[str]] = {}
    for temp in temps:
        samples: list[str] = []
        for i in range(5):
            if use_api:
                txt = call_gemini(CREATIVE_PROMPT, model, temperature=temp, top_p=0.95)
            else:
                txt = mock_creative(i, temperature=temp, top_p=0.95)
            samples.append(txt)
        out[temp] = samples
    return out


def run_top_p_comparison(model: str, use_api: bool, temp: float = 0.7) -> dict[float, list[str]]:
    top_ps = [0.3, 0.95]
    out: dict[float, list[str]] = {}
    for p in top_ps:
        samples: list[str] = []
        for i in range(3):
            if use_api:
                txt = call_gemini(CREATIVE_PROMPT, model, temperature=temp, top_p=p)
            else:
                txt = mock_creative(i, temperature=temp, top_p=p)
            samples.append(txt)
        out[p] = samples
    return out


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    base_dir.mkdir(parents=True, exist_ok=True)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    use_api = bool(os.getenv("GEMINI_API_KEY"))
    mode = f"gemini:{model}" if use_api else "offline-mock"

    wp_data = run_word_problems(model, use_api)
    temp_data = run_temperature_sweep(model, use_api)
    top_p_data = run_top_p_comparison(model, use_api, temp=0.7)

    lines: list[str] = [
        "Week 4 - Day 3 (Second Half) | Task 1: Chain-of-Thought & Sampling",
        f"Mode: {mode}",
        "=" * 72,
        "",
        "1. Word Problems: Direct vs 'Think step by step'",
        "ID    | Expected | Direct | CoT",
        "------|----------|--------|----",
    ]
    for r in wp_data["rows"]:
        d_mark = "OK" if r["direct_ok"] else "ERR"
        c_mark = "OK" if r["cot_ok"] else "ERR"
        lines.append(
            f"{r['id']:<5} | {r['expected']:<8} | {r['direct_pred']} ({d_mark}) | {r['cot_pred']} ({c_mark})"
        )
    lines.append(
        f"Summary -> Direct: {wp_data['direct_score']} | Think step by step: {wp_data['cot_score']}"
    )

    lines.extend(["", "2. Temperature Sweep (5 runs each)", "Temp | Unique outputs | Samples"])
    for temp, samples in temp_data.items():
        unique_cnt = len(set(samples))
        preview = " || ".join(samples[:2])
        lines.append(f"{temp:<4} | {unique_cnt}/5 unique    | {preview}")
    lines.append(
        "Variation note: temp=0.0 is near-deterministic; temp=0.7 balances variety and brand clarity; "
        "temp=1.2 increases phrasing novelty but risks off-tone or overly punchy copy."
    )

    lines.extend(["", "3. top_p Comparison at temperature=0.7", "top_p | Samples"])
    for p, samples in top_p_data.items():
        lines.append(f"{p:<5} | {' || '.join(samples)}")
    lines.append(
        "Difference note: top_p=0.3 restricts sampling to the highest-probability nucleus (safer, narrower); "
        "top_p=0.95 admits longer-tail tokens (broader phrasing range)."
    )

    lines.extend(
        [
            "",
            "4. Recommended Settings by Task",
            "Task          | Temperature | top_p | CoT?",
            "--------------|-------------|-------|-----",
            "Extraction    | 0.0         | 0.1-0.3 | No",
            "Summarisation | 0.2-0.4     | 0.7-0.9 | No",
            "Brainstorming | 0.8-1.1     | 0.9-0.95 | Optional",
            "",
            "5. When Chain-of-Thought Is a Waste of Tokens",
            "- Direct lookups, format conversions, and simple classification where reasoning adds no signal.",
            "- Short summarisation or extraction tasks with explicit schemas.",
            "- High-volume real-time UI paths where latency and token budget matter more than multi-hop math.",
        ]
    )

    output = "\n".join(lines) + "\n"
    out_path = base_dir / "task1_cot_sampling_output.txt"
    out_path.write_text(output, encoding="utf-8")
    print(f"Wrote output to: {out_path}")
    print(output)


if __name__ == "__main__":
    main()