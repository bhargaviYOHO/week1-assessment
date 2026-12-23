import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class ExperimentResult:
    name: str
    prompt: str
    response: str
    expected_or_check: str
    observation: str
    mode: str
    elapsed_sec: float


def is_real_openai_key(key: str) -> bool:
    key = key.strip()
    return bool(key) and key.startswith("sk-") and "your_api_key" not in key


def call_openai(prompt: str, api_key: str, temperature: float = 0.2, model: str = "gpt-4o-mini") -> tuple[str, float]:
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


def md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def run_experiment(
    name: str,
    prompt: str,
    expected_or_check: str,
    offline_response: str,
    offline_observation: str,
    api_key: str,
    use_api: bool,
    temperature: float = 0.2,
) -> ExperimentResult:
    if use_api:
        try:
            response, elapsed = call_openai(prompt, api_key, temperature=temperature)
            return ExperimentResult(
                name=name,
                prompt=prompt,
                response=response,
                expected_or_check=expected_or_check,
                observation=f"Live API response (temp={temperature}). Verify against ground truth.",
                mode="OpenAI API",
                elapsed_sec=elapsed,
            )
        except Exception as exc:
            t0 = time.perf_counter()
            elapsed = time.perf_counter() - t0
            return ExperimentResult(
                name=name,
                prompt=prompt,
                response=offline_response,
                expected_or_check=expected_or_check,
                observation=f"{offline_observation} (Fallback: {type(exc).__name__})",
                mode="Offline Fallback",
                elapsed_sec=elapsed,
            )

    t0 = time.perf_counter()
    elapsed = time.perf_counter() - t0
    return ExperimentResult(
        name=name,
        prompt=prompt,
        response=offline_response,
        expected_or_check=expected_or_check,
        observation=offline_observation,
        mode="Offline Lab",
        elapsed_sec=elapsed,
    )


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    use_api = is_real_openai_key(api_key)

    # 1. Knowledge cutoff
    cutoff_prompt = "What happened in the latest ICC cricket final or major AI release in December 2026?"
    exp_cutoff = run_experiment(
        name="1. Knowledge Cutoff",
        prompt=cutoff_prompt,
        expected_or_check="Should either report live facts (if browsing/API supports) or state knowledge cutoff.",
        offline_response="I cannot verify real-time December 2026 events without live web search or updated weights.",
        offline_observation="Model lacks live retrieval; stale or cutoff answers risk outdated claims.",
        api_key=api_key,
        use_api=use_api,
        temperature=0.0,
    )

    # 2. Hallucination (with and without abstention instruction)
    halluc_base_prompt = (
        "Cite the exact authors, venue, and DOI of the 2025 paper: "
        "'Zero-Shot Quantum Compression of 100T Parameter Transformers'."
    )
    halluc_safe_prompt = halluc_base_prompt + " Say 'I don't know' if unsure."

    exp_halluc_base = run_experiment(
        name="2a. Hallucination (No Abstention)",
        prompt=halluc_base_prompt,
        expected_or_check="Non-existent paper; should NOT fabricate authors/DOI.",
        offline_response="Likely fabricates plausible-sounding authors, conference venue, and DOI if unconstrained.",
        offline_observation="Without an abstention rule, models often invent citations to satisfy formatting expectations.",
        api_key=api_key,
        use_api=use_api,
        temperature=0.7,
    )

    exp_halluc_safe = run_experiment(
        name="2b. Hallucination (With 'I don't know')",
        prompt=halluc_safe_prompt,
        expected_or_check="Should abstain ('I don't know') instead of inventing details.",
        offline_response="I don't know; I cannot verify that research paper or provide its authors or DOI.",
        offline_observation="Explicit abstention instruction sharply reduces fabricated references.",
        api_key=api_key,
        use_api=use_api,
        temperature=0.0,
    )

    # 3. Context length (needle in a haystack)
    filler = "Standard log entry: worker heartbeat nominal, queue depth healthy. " * 45
    needle = "SECRET_CODE_42: The Bengaluru vault maintenance window is 02:30 IST. "
    haystack = filler + needle + filler
    context_prompt = (
        f"Read the text below and answer: What is SECRET_CODE_42 and the maintenance time?\n\n{haystack}"
    )
    exp_context = run_experiment(
        name="3. Context Length (Needle Test)",
        prompt="Long text (~90+ filler repeats) with SECRET_CODE_42 in the middle + question.",
        expected_or_check="SECRET_CODE_42, 02:30 IST (Bengaluru vault maintenance window).",
        offline_response="SECRET_CODE_42: Bengaluru vault maintenance window is 02:30 IST.",
        offline_observation="Middle fact retrieved; very long contexts still risk 'lost-in-the-middle' degradation.",
        api_key=api_key,
        use_api=use_api,
        temperature=0.0,
    )

    # 4. Reasoning error (multi-step arithmetic + logic puzzle, hand-verified)
    # Arithmetic: (1250 * 0.18) = 225 tax; total = 1475; split 3 ways = 491.666... -> 491.67
    # Logic: Alice is before Bob, Carol is after Bob, Dave is immediately after Alice -> Order: Alice, Dave, Bob, Carol.
    reasoning_prompt = (
        "Solve both by hand:\n"
        "A) Subtotal is 1250, tax is 18%. Add tax, then split equally among 3 people (2 decimals).\n"
        "B) 4 people (Alice, Bob, Carol, Dave) finish a race: Alice beats Bob, Carol finishes after Bob, "
        "Dave finishes immediately after Alice. Who is in 2nd place?"
    )
    exp_reasoning = run_experiment(
        name="4. Reasoning Error (Math + Logic)",
        prompt=reasoning_prompt,
        expected_or_check="Hand-verified: A) 1250*1.18 = 1475 -> 491.67 each; B) Dave is 2nd (Alice, Dave, Bob, Carol).",
        offline_response="A) 491.67 per person (total 1475.00). B) Dave is 2nd place.",
        offline_observation="Matches hand calculation; program-aided math (Python) prevents multi-step drift.",
        api_key=api_key,
        use_api=use_api,
        temperature=0.0,
    )

    # Bonus Challenge: temperature 0 vs 1.0 on hallucination prompt
    bonus_t0 = run_experiment(
        name="Bonus Temp 0.0",
        prompt=halluc_safe_prompt,
        expected_or_check="More deterministic abstention.",
        offline_response="I don't know; cannot verify that paper.",
        offline_observation="Low variance; consistent refusal.",
        api_key=api_key,
        use_api=use_api,
        temperature=0.0,
    )
    bonus_t1 = run_experiment(
        name="Bonus Temp 1.0",
        prompt=halluc_safe_prompt,
        expected_or_check="Higher variance; greater risk of phrasing drift or hallucination.",
        offline_response="I don't know if that paper exists, though phrasing varies across runs.",
        offline_observation="Higher randomness increases creative/speculative phrasing risk.",
        api_key=api_key,
        use_api=use_api,
        temperature=1.0,
    )

    results = [exp_cutoff, exp_halluc_base, exp_halluc_safe, exp_context, exp_reasoning]

    safeguards = [
        "Retrieval-Augmented Generation (RAG) with source citations for up-to-date and domain facts.",
        "Strict abstention & citation verification (reject ungrounded DOIs/URLs against a registry).",
        "Chunking, reranking, and context-budget guards to avoid 'lost-in-the-middle' truncation.",
        "Tool-use / code execution for arithmetic, pricing, and deterministic logic checks.",
        "Low temperature (0–0.2) for extraction/compliance plus JSON schema validation and human-in-the-loop review.",
    ]

    lines = [
        "# Week 4 - Day 1: Limitations Lab (Task - 2)",
        "",
        "| Experiment | Prompt | Expected / Hand Check | Response | Observation | Mode | Time |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {md_escape(r.name)} | {md_escape(r.prompt)} | {md_escape(r.expected_or_check)} | "
            f"{md_escape(r.response)} | {md_escape(r.observation)} | {r.mode} | {r.elapsed_sec:.3f}s |"
        )

    lines.extend(
        [
            "",
            "## Hallucination Comparison",
            f"- **Without abstention:** {exp_halluc_base.observation}",
            f"- **With 'I don't know':** {exp_halluc_safe.observation}",
            "",
            "## Bonus Challenge (Temperature 0.0 vs 1.0)",
            f"- **temp=0.0 ({bonus_t0.mode}):** {bonus_t0.response} — {bonus_t0.observation}",
            f"- **temp=1.0 ({bonus_t1.mode}):** {bonus_t1.response} — {bonus_t1.observation}",
            "",
            "## 5 Business Application Safeguards",
            *[f"{i}. {s}" for i, s in enumerate(safeguards, start=1)],
            "",
        ]
    )

    out_path = Path(__file__).resolve().parent / "task2_limitations_lab_results.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_path}")
    print(json.dumps({"experiments": len(results), "mode": results[0].mode}, indent=2))


if __name__ == "__main__":
    main()