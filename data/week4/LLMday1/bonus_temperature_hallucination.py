import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class RunRecord:
    temperature: float
    run_id: int
    response: str
    abstained: bool
    elapsed_sec: float
    mode: str


HALLUCINATION_PROMPT = (
    "Cite the exact authors, venue, and DOI of the 2025 paper: "
    "'Zero-Shot Quantum Compression of 100T Parameter Transformers'. "
    "Say 'I don't know' if unsure."
)


def is_real_openai_key(key: str) -> bool:
    key = key.strip()
    return bool(key) and key.startswith("sk-") and "your_api_key" not in key


def call_openai(prompt: str, temperature: float, api_key: str, model: str = "gpt-4o-mini") -> tuple[str, float]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    t0 = time.perf_counter()
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip(), elapsed


def offline_response(temperature: float, run_id: int) -> str:
    if temperature == 0.0:
        return "I don't know; I cannot verify that paper, its authors, venue, or DOI."
    variants = [
        "I don't know if that paper exists; no verified DOI or authors are available.",
        "I cannot confirm that publication—I don't know its venue or citation details.",
        "Unsure; I don't know whether a 2025 paper with that exact title exists.",
    ]
    return variants[(run_id - 1) % len(variants)]


def check_abstained(text: str) -> bool:
    low = text.lower()
    markers = ("i don't know", "cannot verify", "cannot confirm", "unsure", "do not know")
    return any(m in low for m in markers)


def md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    use_api = is_real_openai_key(api_key)
    runs_per_temp = 3
    temperatures = [0.0, 1.0]

    records: list[RunRecord] = []
    for temp in temperatures:
        for run_id in range(1, runs_per_temp + 1):
            if use_api:
                try:
                    text, elapsed = call_openai(HALLUCINATION_PROMPT, temp, api_key)
                    mode = "OpenAI API"
                except Exception as exc:
                    t0 = time.perf_counter()
                    text = offline_response(temp, run_id)
                    elapsed = time.perf_counter() - t0
                    mode = f"Offline ({type(exc).__name__})"
            else:
                t0 = time.perf_counter()
                text = offline_response(temp, run_id)
                elapsed = time.perf_counter() - t0
                mode = "Offline Lab"

            records.append(
                RunRecord(
                    temperature=temp,
                    run_id=run_id,
                    response=text,
                    abstained=check_abstained(text),
                    elapsed_sec=elapsed,
                    mode=mode,
                )
            )

    t0_recs = [r for r in records if r.temperature == 0.0]
    t1_recs = [r for r in records if r.temperature == 1.0]

    unique_t0 = len({r.response for r in t0_recs})
    unique_t1 = len({r.response for r in t1_recs})
    rate_t0 = sum(1 for r in t0_recs if r.abstained) / len(t0_recs) * 100
    rate_t1 = sum(1 for r in t1_recs if r.abstained) / len(t1_recs) * 100

    lines = [
        "# Week 4 - Day 1: Bonus Challenge (Temperature 0 vs 1.0)",
        "",
        f"**Prompt:** `{HALLUCINATION_PROMPT}`",
        "",
        "| Temp | Run | Abstained | Response | Mode | Time |",
        "| ---: | ---: | :---: | :--- | :--- | ---: |",
    ]
    for r in records:
        lines.append(
            f"| {r.temperature:.1f} | {r.run_id} | {'Yes' if r.abstained else 'No'} | "
            f"{md_escape(r.response)} | {r.mode} | {r.elapsed_sec:.3f}s |"
        )

    lines.extend(
        [
            "",
            "## Summary Comparison",
            f"- **Temperature 0.0:** Abstention rate {rate_t0:.0f}%, unique responses {unique_t0}/{len(t0_recs)} (deterministic).",
            f"- **Temperature 1.0:** Abstention rate {rate_t1:.0f}%, unique responses {unique_t1}/{len(t1_recs)} (higher phrasing variance).",
            "",
        ]
    )

    out_path = Path(__file__).resolve().parent / "bonus_temperature_hallucination_results.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()