import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError


class SkillItem(BaseModel):
    skill: str = Field(..., min_length=1)
    evidence: Optional[str] = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ResumeData(BaseModel):
    candidate_name: Optional[str] = None
    skills: List[SkillItem] = Field(..., min_length=1, description="Skills list must not be empty")
    years_of_experience: float = Field(..., ge=0.0, le=50.0, description="Years between 0 and 50")
    education: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)


SYSTEM_PROMPT = """You are a strict resume JSON validator/extractor.
Return ONLY valid JSON matching:
{
  "candidate_name": string | null,
  "skills": [{"skill": string, "evidence": string | null, "confidence": number}],
  "years_of_experience": number (0..50),
  "education": [string],
  "strengths": [string],
  "gaps": [string]
}
Constraints:
- years_of_experience must be between 0 and 50.
- skills must be a non-empty list.
- Never invent facts; fix any validation errors mentioned in feedback."""


def _simulated_llm_response(
    resume_name: str, resume_text: str, attempt: int, last_error: Optional[str]
) -> tuple[str, Dict[str, int]]:
    if not resume_text.strip():
        raw = json.dumps({
            "candidate_name": None,
            "skills": [],
            "years_of_experience": -1,
            "education": [],
            "strengths": [],
            "gaps": ["Empty resume text"],
        })
        return raw, {"prompt_tokens": 85, "completion_tokens": 42, "total_tokens": 127}

    if attempt == 1:
        raw = json.dumps({
            "candidate_name": "Ramesh Rao",
            "skills": [{"skill": "Python", "evidence": "Python dev", "confidence": 0.8}],
            "years_of_experience": 85,
            "education": ["B.Tech"],
            "strengths": ["Fast prototyping"],
            "gaps": ["Unverified claim"],
        })
        return raw, {"prompt_tokens": 140, "completion_tokens": 68, "total_tokens": 208}

    raw = json.dumps({
        "candidate_name": "Ramesh Rao",
        "skills": [
            {"skill": "Python", "evidence": "5 years Python & SQL", "confidence": 0.95},
            {"skill": "SQL", "evidence": "5 years Python & SQL", "confidence": 0.9},
        ],
        "years_of_experience": 5,
        "education": ["B.Tech CSE"],
        "strengths": ["Python", "SQL"],
        "gaps": ["Cloud certification missing"],
    })
    return raw, {"prompt_tokens": 195, "completion_tokens": 82, "total_tokens": 277}


def call_llm(
    messages: List[Dict[str, str]],
    resume_name: str,
    resume_text: str,
    attempt: int,
    last_error: Optional[str],
    model: str = "gpt-4o-mini",
) -> tuple[str, Dict[str, int]]:
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=messages,
        )
        content = resp.choices[0].message.content or "{}"
        usage = resp.usage
        tokens = {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }
        return content, tokens
    return _simulated_llm_response(resume_name, resume_text, attempt, last_error)


def validate_with_retry(
    resume_name: str, resume_text: str, max_retries: int = 3, model: str = "gpt-4o-mini"
) -> Dict[str, Any]:
    user_prompt = f"Resume ({resume_name}):\n{resume_text or '[EMPTY RESUME]'}"
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    attempt_logs: List[Dict[str, Any]] = []
    last_error: Optional[str] = None

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        raw_output, tokens = call_llm(messages, resume_name, resume_text, attempt, last_error, model=model)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        try:
            parsed = ResumeData.model_validate_json(raw_output)
            attempt_logs.append({
                "attempt": attempt,
                "status": "success",
                "error": None,
                "tokens": tokens,
                "latency_ms": elapsed_ms,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            return {
                "resume_name": resume_name,
                "status": "success",
                "attempts_used": attempt,
                "data": parsed.model_dump(),
                "error": None,
                "attempt_logs": attempt_logs,
            }
        except ValidationError as exc:
            err_msg = exc.json()
            last_error = str(exc)
            attempt_logs.append({
                "attempt": attempt,
                "status": "validation_error",
                "error": last_error,
                "tokens": tokens,
                "latency_ms": elapsed_ms,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            messages.append({"role": "assistant", "content": raw_output})
            messages.append({
                "role": "user",
                "content": f"Validation failed. Fix these exact errors and return valid JSON only:\n{err_msg}",
            })

    return {
        "resume_name": resume_name,
        "status": "failed",
        "attempts_used": max_retries,
        "data": None,
        "error": {
            "code": "MAX_RETRIES_EXCEEDED",
            "message": f"Failed to validate {resume_name} after {max_retries} attempts.",
            "last_validation_error": last_error,
        },
        "attempt_logs": attempt_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Second Half Task 1: Pydantic Validation & Retry")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_cases = [
        ("messy_resume.txt", "Ramesh Rao??? 85 yrs exp!! Python SQL random noise"),
        ("empty_resume.txt", ""),
    ]

    results = [
        validate_with_retry(name, text, max_retries=3, model=args.model)
        for name, text in test_cases
    ]

    report_path = out_dir / "task1_validation_retry_output.json"
    report_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    log_lines = []
    for r in results:
        log_lines.append(f"=== {r['resume_name']} -> {r['status'].upper()} (attempts={r['attempts_used']}) ===")
        for al in r["attempt_logs"]:
            t = al["tokens"]
            log_lines.append(
                f"  Attempt {al['attempt']}: {al['status']} | tokens={t['total_tokens']} "
                f"(in={t['prompt_tokens']}, out={t['completion_tokens']})"
            )
            if al["error"]:
                log_lines.append(f"    error: {al['error'].splitlines()[0]}")
        if r["error"]:
            log_lines.append(f"  FAILURE OBJECT: {json.dumps(r['error'])}")

    summary_path = out_dir / "task1_validation_retry_output.txt"
    summary_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))


if __name__ == "__main__":
    main()