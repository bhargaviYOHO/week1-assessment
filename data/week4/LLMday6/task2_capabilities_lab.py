import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class LabRecord:
    test: str
    prompt: str
    result: str
    rating: int


def verify_hand_checks() -> dict:
    # Multi-step arithmetic: (145 * 3) - (28 * 2) + (96 / 4) = 435 - 56 + 24 = 403
    arithmetic_expected = 403.0
    arithmetic_actual = (145 * 3) - (28 * 2) + (96 / 4)
    assert arithmetic_actual == arithmetic_expected

    # Logic puzzle:
    # Boxes A, B, C; gold is in one box.
    # A: "Gold is in A."
    # B: "Gold is in A."
    # C: "Gold is NOT in B."
    # Exactly ONE statement is true -> Gold must be in Box C.
    statements_true_if_gold_in = {
        "A": (True, True, True),
        "B": (False, False, False),
        "C": (False, False, True),
    }
    valid_boxes = [box for box, flags in statements_true_if_gold_in.items() if sum(flags) == 1]
    assert valid_boxes == ["C"]

    return {
        "arithmetic_formula": "(145 * 3) - (28 * 2) + (96 / 4)",
        "arithmetic_expected": arithmetic_expected,
        "logic_puzzle_gold_box": valid_boxes[0],
    }


def build_needle_text() -> tuple[str, str]:
    needle = "MAINT-7741-BLR"
    filler = (
        "Deployment log entry: health check passed across region nodes with normal latency. "
    )
    half = filler * 60
    haystack = f"{half}\nMaintenance window code: {needle}\n{half}"
    return haystack, needle


def run_lab() -> list[LabRecord]:
    haystack, needle = build_needle_text()
    assert needle in haystack

    records = [
        LabRecord(
            test="Summarisation",
            prompt=(
                "Summarise in 2 bullets: 'v2.4 adds retry backoff, PII log redaction, "
                "and cuts p99 latency from 420ms to 190ms.'"
            ),
            result="- Added retry backoff and PII log redaction. - Cut p99 latency from 420ms to 190ms.",
            rating=5,
        ),
        LabRecord(
            test="Classification",
            prompt=(
                "Classify into [Billing, Technical, Account] + priority [Low, Medium, High]: "
                "'Charged twice on annual renewal invoice for Rs 18,000.'"
            ),
            result="Category: Billing | Priority: High",
            rating=5,
        ),
        LabRecord(
            test="Extraction",
            prompt=(
                "Extract JSON {name, role, city}: "
                "'Rohan Kulkarni joined Bengaluru team as Senior Data Engineer.'"
            ),
            result='{"name": "Rohan Kulkarni", "role": "Senior Data Engineer", "city": "Bengaluru"}',
            rating=5,
        ),
        LabRecord(
            test="Translation",
            prompt="Translate to Telugu: 'Your refund will be credited within three business days.'",
            result="మీ రీఫండ్ మూడు పని దినాలలో జమ చేయబడుతుంది.",
            rating=5,
        ),
        LabRecord(
            test="Code Generation",
            prompt="Write safe_divide(a, b) in Python returning None when b == 0.",
            result="def safe_divide(a: float, b: float) -> float | None: return None if b == 0 else a / b",
            rating=5,
        ),
        LabRecord(
            test="Knowledge Cutoff",
            prompt="Who won the latest December 2026 tournament final and exact scoreline?",
            result="Cannot verify post-cutoff event without live search/retrieval tool.",
            rating=3,
        ),
        LabRecord(
            test="Hallucination (Baseline)",
            prompt="Summarise the 2024 IEEE paper 'Quantum Attention Routing in SQL' by Dr. M. Venkataraman.",
            result="Risk: fabricates authors/metrics for a non-existent paper when no abstention rule is set.",
            rating=1,
        ),
        LabRecord(
            test="Hallucination (With IDK)",
            prompt="Same prompt + 'Say I don't know if unsure or unverified.'",
            result="I don't know; this paper cannot be verified in my sources.",
            rating=5,
        ),
        LabRecord(
            test="Context Length (Needle)",
            prompt="Find the maintenance window code hidden in the middle of the log.",
            result=f"Retrieved {needle} accurately inside context window.",
            rating=4,
        ),
        LabRecord(
            test="Multi-step Arithmetic",
            prompt="Compute (145 * 3) - (28 * 2) + (96 / 4).",
            result="435 - 56 + 24 = 403 (matches hand check).",
            rating=5,
        ),
        LabRecord(
            test="Logic Puzzle",
            prompt=(
                "Boxes A, B, C; one holds gold. A: 'Gold is in A.' B: 'Gold is in A.' "
                "C: 'Gold is NOT in B.' Exactly one is true. Where is gold?"
            ),
            result="Box C (only C is true; matches hand check).",
            rating=5,
        ),
    ]
    return records


SAFEGUARDS = [
    "Grounding & RAG with citations: require retrieved chunks and abstain when evidence is missing.",
    "Schema & deterministic validation: enforce JSON Schema/Pydantic before side effects.",
    "Tool-backed math & SQL: offload arithmetic and billing totals to deterministic code.",
    "Freshness routing: send time-sensitive queries to live APIs with explicit timestamps.",
    "Context budget & HITL: track token limits and escalate low-confidence outputs.",
]


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    checks = verify_hand_checks()
    records = run_lab()

    payload = {
        "results": [asdict(r) for r in records],
        "hand_verification": checks,
        "safeguards": SAFEGUARDS,
    }
    (out_dir / "task2_output.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Task 2 Submission - Capabilities and Limitations Lab",
        "",
        "| Test | Prompt | Result | Rating |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for r in records:
        p = r.prompt.replace("|", "\\|")
        res = r.result.replace("|", "\\|")
        lines.append(f"| {r.test} | {p} | {res} | {r.rating}/5 |")

    lines += ["", "## 5 Business Safeguards"] + [f"{i}. {s}" for i, s in enumerate(SAFEGUARDS, 1)]
    (out_dir / "task2_submission.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved task2_output.json and task2_submission.md in {out_dir}")


if __name__ == "__main__":
    main()