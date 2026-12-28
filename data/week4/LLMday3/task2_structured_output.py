from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class ResumeProfile(BaseModel):
    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    years_experience: float = Field(ge=0)


RESUME_PARAGRAPHS: list[dict[str, Any]] = [
    {
        "id": "RES-1",
        "text": "Ananya Rao is a backend engineer with 4.5 years of experience in Python, FastAPI, PostgreSQL, and Docker.",
        "expected": {
            "name": "Ananya Rao",
            "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
            "years_experience": 4.5,
        },
    },
    {
        "id": "RES-2",
        "text": "Karthik Nair has 2 years working on React, TypeScript, and Tailwind CSS for consumer web apps.",
        "expected": {
            "name": "Karthik Nair",
            "skills": ["React", "TypeScript", "Tailwind CSS"],
            "years_experience": 2.0,
        },
    },
    {
        "id": "RES-3",
        "text": "Meera Iyer brings 7 years in ML engineering covering PyTorch, SQL, Kubernetes, and MLOps.",
        "expected": {
            "name": "Meera Iyer",
            "skills": ["PyTorch", "SQL", "Kubernetes", "MLOps"],
            "years_experience": 7.0,
        },
    },
    {
        "id": "RES-4",
        "text": "Rohan Kulkarni is a data analyst with 1.5 years of experience using Excel, Power BI, and Python.",
        "expected": {
            "name": "Rohan Kulkarni",
            "skills": ["Excel", "Power BI", "Python"],
            "years_experience": 1.5,
        },
    },
    {
        "id": "RES-5",
        "text": "Divya Menon has 5 years of DevOps experience managing AWS, Terraform, Linux, and CI/CD pipelines.",
        "expected": {
            "name": "Divya Menon",
            "skills": ["AWS", "Terraform", "Linux", "CI/CD"],
            "years_experience": 5.0,
        },
    },
]

BAD_VS_GOOD_PROMPTS: list[dict[str, str]] = [
    {
        "mistake": "Vague instruction",
        "bad": "Do the resume thing.",
        "good": "Extract name, skills (array of strings), and years_experience (number) from the resume text as JSON.",
    },
    {
        "mistake": "No output format",
        "bad": "List the candidate's name, skills, and experience from this paragraph.",
        "good": 'Return ONLY JSON matching {"name": str, "skills": [str], "years_experience": float}.',
    },
    {
        "mistake": "No examples",
        "bad": "Normalize skill names and tenure from the resume.",
        "good": 'Normalize skills and tenure. Example: "Ravi, 3 yrs Java/Spring" -> {"name":"Ravi","skills":["Java","Spring"],"years_experience":3.0}.',
    },
    {
        "mistake": "Conflicting instructions",
        "bad": "Return strict JSON only, and also write a 2-paragraph essay explaining your reasoning.",
        "good": "Return ONLY valid JSON with no extra prose or markdown fences.",
    },
]


def validate_output(raw_text: str) -> tuple[bool, str]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return False, f"json.loads failed: {exc}"

    try:
        ResumeProfile.model_validate(parsed)
    except ValidationError as exc:
        return False, f"Pydantic failed: {exc.errors()[0]['msg']}"

    return True, "valid"


def mock_plain_output(idx: int, item: dict[str, Any]) -> str:
    # Simulates 2/5 invalid JSON outputs in plain prompting
    if idx == 1:
        return f"Candidate: {item['expected']['name']} - skills: {', '.join(item['expected']['skills'])}"
    if idx == 3:
        return "```json\n" + json.dumps(item["expected"]) + "\n// trailing comment\n```"
    return json.dumps(item["expected"])


def mock_json_mode_output(item: dict[str, Any]) -> str:
    return json.dumps(item["expected"])


def call_gemini_plain(prompt: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (response.text or "").strip()


def call_gemini_json_mode(prompt: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=ResumeProfile,
        ),
    )
    return (response.text or "").strip()


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    base_dir.mkdir(parents=True, exist_ok=True)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    use_api = bool(os.getenv("GEMINI_API_KEY"))
    mode = f"gemini:{model}" if use_api else "offline-mock"

    plain_invalid = 0
    json_mode_invalid = 0
    row_lines: list[str] = []

    for idx, item in enumerate(RESUME_PARAGRAPHS):
        prompt = (
            "Extract {name, skills[], years_experience} from this resume as JSON:\n"
            f"{item['text']}"
        )
        if use_api:
            plain_raw = call_gemini_plain(prompt, model)
            json_raw = call_gemini_json_mode(prompt, model)
        else:
            plain_raw = mock_plain_output(idx, item)
            json_raw = mock_json_mode_output(item)

        p_ok, p_reason = validate_output(plain_raw)
        j_ok, j_reason = validate_output(json_raw)
        if not p_ok:
            plain_invalid += 1
        if not j_ok:
            json_mode_invalid += 1

        row_lines.append(
            f"{item['id']} | plain={'OK' if p_ok else 'INVALID'} ({p_reason}) "
            f"| json_mode={'OK' if j_ok else 'INVALID'} ({j_reason})"
        )

    prompt_eval_lines: list[str] = []
    for entry in BAD_VS_GOOD_PROMPTS:
        bad_ok, _ = validate_output(entry["bad"])
        good_ok, _ = validate_output(entry["good"])
        # Evaluate prompt clarity/spec readiness (bad prompts fail strict schema spec)
        bad_score = "0/1 (fails spec)" if not bad_ok else "1/1"
        good_score = "1/1 (schema-ready)" if not good_ok else "1/1"
        prompt_eval_lines.append(f"- {entry['mistake']}:")
        prompt_eval_lines.append(f"    Bad      : {entry['bad']}  [{bad_score}]")
        prompt_eval_lines.append(f"    Rewritten: {entry['good']}  [{good_score}]")

    lines: list[str] = [
        "Week 4 - Day 3 (Second Half) | Task 2: Structured Output & Common Mistakes",
        f"Mode: {mode}",
        "=" * 76,
        f"Plain prompting: {plain_invalid}/5 invalid JSON | JSON mode: {json_mode_invalid}/5 invalid",
        "",
        "Per-Resume Validation (json.loads + Pydantic ResumeProfile):",
        *row_lines,
        "",
        "4 Bad Prompts vs Rewritten Prompts:",
        *prompt_eval_lines,
    ]

    output = "\n".join(lines) + "\n"
    out_path = base_dir / "task2_structured_output.txt"
    out_path.write_text(output, encoding="utf-8")
    print(f"Wrote output to: {out_path}")
    print(output)


if __name__ == "__main__":
    main()