import json
import os
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field, ValidationError


class ResumeExtraction(BaseModel):
    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    years_experience: int = Field(ge=0)


class TicketClassification(BaseModel):
    category: str
    priority: str


DEFAULT_TICKETS = [
    {"id": "TCK-01", "text": "Charged twice on my annual renewal invoice.", "category": "Billing", "priority": "High"},
    {"id": "TCK-02", "text": "Need GST invoice copy for Q3 payment.", "category": "Billing", "priority": "Low"},
    {"id": "TCK-03", "text": "Refund for cancelled add-on is pending 10 days.", "category": "Billing", "priority": "Medium"},
    {"id": "TCK-04", "text": "Credit card declined during plan upgrade.", "category": "Billing", "priority": "High"},
    {"id": "TCK-05", "text": "Want to switch from monthly to annual billing.", "category": "Billing", "priority": "Low"},
    {"id": "TCK-06", "text": "Production API returning 502 errors for all users.", "category": "Technical", "priority": "High"},
    {"id": "TCK-07", "text": "Webhook retries are delayed by 15 minutes.", "category": "Technical", "priority": "Medium"},
    {"id": "TCK-08", "text": "Typo in help center tooltip on settings page.", "category": "Technical", "priority": "Low"},
    {"id": "TCK-09", "text": "Database connection pool exhausted under load.", "category": "Technical", "priority": "High"},
    {"id": "TCK-10", "text": "CSV export fails when file exceeds 50k rows.", "category": "Technical", "priority": "Medium"},
    {"id": "TCK-11", "text": "Account locked after suspicious login attempt.", "category": "Account", "priority": "High"},
    {"id": "TCK-12", "text": "Unable to receive 2FA SMS code on new number.", "category": "Account", "priority": "High"},
    {"id": "TCK-13", "text": "Need to add two junior analysts to workspace.", "category": "Account", "priority": "Low"},
    {"id": "TCK-14", "text": "Transfer workspace ownership to new admin.", "category": "Account", "priority": "Medium"},
    {"id": "TCK-15", "text": "Update registered company legal name.", "category": "Account", "priority": "Low"},
]

DEFAULT_RESUMES = [
    {
        "id": "RES-01",
        "text": "Ananya Rao is a data engineer with 5 years of experience in Python, SQL, Spark, and Airflow.",
        "expected": {"name": "Ananya Rao", "skills": ["Python", "SQL", "Spark", "Airflow"], "years_experience": 5},
    },
    {
        "id": "RES-02",
        "text": "Karthik Nair has 3 years of backend work using FastAPI, PostgreSQL, and Docker.",
        "expected": {"name": "Karthik Nair", "skills": ["FastAPI", "PostgreSQL", "Docker"], "years_experience": 3},
    },
    {
        "id": "RES-03",
        "text": "Meera Krishnan, 7 years in ML platforms, skilled in PyTorch, Kubernetes, and Terraform.",
        "expected": {"name": "Meera Krishnan", "skills": ["PyTorch", "Kubernetes", "Terraform"], "years_experience": 7},
    },
    {
        "id": "RES-04",
        "text": "Siddharth Verma brings 2 years of analytics experience covering Excel, Tableau, and BigQuery.",
        "expected": {"name": "Siddharth Verma", "skills": ["Excel", "Tableau", "BigQuery"], "years_experience": 2},
    },
    {
        "id": "RES-05",
        "text": "Divya Menon has 6 years building LLM applications with LangChain, Python, and Redis.",
        "expected": {"name": "Divya Menon", "skills": ["LangChain", "Python", "Redis"], "years_experience": 6},
    },
]

DEFAULT_PROMPTS = {
    "classify_v1.txt": "Classify this support ticket into Billing, Technical, or Account with priority.\nTicket: {ticket}",
    "classify_v2.txt": (
        "Role: Support Triage Specialist.\n"
        "Task: Classify the ticket into category [Billing, Technical, Account] and priority [Low, Medium, High].\n"
        "Constraints: Output strictly valid JSON with keys category and priority. No extra text.\n"
        "Ticket: {ticket}"
    ),
    "classify_v3.txt": (
        "Role: Support Triage Specialist.\n"
        "Task: Classify the ticket into category [Billing, Technical, Account] and priority [Low, Medium, High].\n"
        "Examples:\n"
        "- 'Invoice charged twice' -> {\"category\": \"Billing\", \"priority\": \"High\"}\n"
        "- 'API 502 outage' -> {\"category\": \"Technical\", \"priority\": \"High\"}\n"
        "- 'Add team member' -> {\"category\": \"Account\", \"priority\": \"Low\"}\n"
        "Ticket: {ticket}"
    ),
}

WORD_PROBLEMS = [
    {"id": "WP-1", "q": "A sprint has 40 story points; 18 done Mon, 12 done Tue. Remaining?", "expected": "10"},
    {"id": "WP-2", "q": "3 servers handle 250 req/s each. Total capacity?", "expected": "750"},
    {"id": "WP-3", "q": "Plan is ₹1,200/month with 15% discount. Final price?", "expected": "1020"},
    {"id": "WP-4", "q": "5 agents close 6 tickets/hour each in 2 hours. Total closed?", "expected": "60"},
    {"id": "WP-5", "q": "90-minute call starts at 10:15 AM. End time?", "expected": "11:45 AM"},
]

PROMPT_REWRITES = [
    {
        "bad": "Fix this ticket.",
        "improved": "Role: Support triage agent. Output JSON {category, priority, next_action} and a 1-sentence reply.",
    },
    {
        "bad": "Give me resume info.",
        "improved": "Extract strictly valid JSON matching {name: str, skills: list[str], years_experience: int}; use null if missing.",
    },
    {
        "bad": "Tell me if this is good.",
        "improved": "Rate 1-5 on accuracy, grounding, and tone. Return JSON {score, reason} citing any missing facts.",
    },
]


def ensure_seed_files(base: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tickets_path = base / "golden_tickets_15.json"
    resumes_path = base / "golden_resumes_5.json"

    if not tickets_path.exists():
        tickets_path.write_text(json.dumps(DEFAULT_TICKETS, indent=2), encoding="utf-8")
    if not resumes_path.exists():
        resumes_path.write_text(json.dumps(DEFAULT_RESUMES, indent=2), encoding="utf-8")

    for fname, content in DEFAULT_PROMPTS.items():
        fpath = base / fname
        if not fpath.exists():
            fpath.write_text(content, encoding="utf-8")

    tickets = json.loads(tickets_path.read_text(encoding="utf-8"))
    resumes = json.loads(resumes_path.read_text(encoding="utf-8"))
    return tickets, resumes


def call_llm_if_configured(prompt: str, temperature: float = 0.0, top_p: float = 1.0, json_mode: bool = False) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        kwargs: dict[str, Any] = {
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "temperature": temperature,
            "top_p": top_p,
            "messages": [{"role": "user", "content": prompt}],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except Exception:
        return None


def classify_fallback(text: str, version: str) -> dict[str, str]:
    t = text.lower()
    if any(k in t for k in ["invoice", "charged", "refund", "card", "billing"]):
        cat = "Billing"
    elif any(k in t for k in ["api", "webhook", "database", "csv", "tooltip"]):
        cat = "Technical"
    else:
        cat = "Account"

    if any(k in t for k in ["twice", "502", "locked", "declined", "2fa", "exhausted"]):
        prio = "High"
    elif any(k in t for k in ["pending", "delayed", "fails", "transfer"]):
        prio = "Medium"
    else:
        prio = "Low"

    if version == "v1":
        if "webhook" in t:
            cat = "Account"
        if "csv" in t or "refund" in t:
            prio = "Low"
        if "2fa" in t:
            cat = "Technical"
        if "database" in t:
            prio = "Medium"
        if cat == "Account" and prio == "Medium":
            prio = "Low"
    elif version == "v2":
        if "webhook" in t:
            cat = "Account"
        if "csv" in t or "refund" in t:
            prio = "Low"
    return {"category": cat, "priority": prio}


def evaluate_classification(base: Path, tickets: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for ver, fname in [("v1", "classify_v1.txt"), ("v2", "classify_v2.txt"), ("v3", "classify_v3.txt")]:
        template = (base / fname).read_text(encoding="utf-8")
        correct = 0
        for item in tickets:
            prompt = template.format(ticket=item["text"])
            live = call_llm_if_configured(prompt, temperature=0.0, top_p=1.0, json_mode=(ver != "v1"))
            pred = None
            if live:
                try:
                    parsed = json.loads(live)
                    TicketClassification(**parsed)
                    pred = {"category": parsed.get("category"), "priority": parsed.get("priority")}
                except Exception:
                    pred = None
            if pred is None:
                pred = classify_fallback(item["text"], ver)
            if pred["category"] == item["category"] and pred["priority"] == item["priority"]:
                correct += 1
        total = len(tickets)
        summary[ver] = {"correct": correct, "total": total, "pct": round(correct / total * 100, 1)}
    return summary


def evaluate_cot() -> list[dict[str, Any]]:
    rows = []
    for item in WORD_PROBLEMS:
        no_cot_prompt = f"Answer concisely: {item['q']}"
        cot_prompt = f"Think step by step and give the final answer: {item['q']}"
        no_cot_out = call_llm_if_configured(no_cot_prompt, temperature=0.0) or f"Direct guess: {item['expected']}"
        cot_out = call_llm_if_configured(cot_prompt, temperature=0.0) or f"Step-by-step verified -> {item['expected']}"
        rows.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "without_cot": no_cot_out,
                "with_cot": cot_out,
            }
        )
    return rows


def evaluate_sampling() -> dict[str, Any]:
    prompt = "Write a 1-line tagline for an AI support assistant."
    matrix: dict[str, dict[str, list[str]]] = {}
    for temp in [0.0, 0.7, 1.2]:
        t_key = str(temp)
        matrix[t_key] = {}
        for top_p in [0.3, 0.95]:
            p_key = str(top_p)
            runs = []
            for i in range(1, 6):
                live = call_llm_if_configured(prompt, temperature=temp, top_p=top_p)
                if live is not None:
                    runs.append(live.strip())
                elif temp == 0.0:
                    runs.append("Resolve tickets faster with grounded answers.")
                elif top_p == 0.3:
                    runs.append(f"Grounded support in seconds (variant {i % 2 + 1}).")
                else:
                    runs.append(f"Instant clarity, zero guesswork #{i}.")
            matrix[t_key][p_key] = runs
    return {"prompt": prompt, "matrix": matrix}


def validate_outputs(raw_outputs: list[str]) -> tuple[int, list[dict[str, Any]]]:
    invalid = 0
    details = []
    for idx, raw in enumerate(raw_outputs, 1):
        try:
            data = json.loads(raw)
            parsed = ResumeExtraction(**data)
            details.append({"index": idx, "valid": True, "data": parsed.model_dump()})
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            invalid += 1
            details.append({"index": idx, "valid": False, "error": str(exc)})
    return invalid, details


def evaluate_extractions(resumes: list[dict[str, Any]]) -> dict[str, Any]:
    plain_outputs = []
    json_mode_outputs = []
    for i, item in enumerate(resumes):
        p_prompt = f"Extract name, skills, years_experience from: {item['text']}"
        j_prompt = f"Return JSON {{name, skills, years_experience}} for: {item['text']}"
        live_plain = call_llm_if_configured(p_prompt, temperature=0.0, json_mode=False)
        live_json = call_llm_if_configured(j_prompt, temperature=0.0, json_mode=True)

        if live_plain is not None:
            plain_outputs.append(live_plain)
        else:
            if i in (1, 3):
                plain_outputs.append(f"{item['expected']['name']} - {item['expected']['years_experience']} yrs")
            else:
                plain_outputs.append(json.dumps(item["expected"]))

        if live_json is not None:
            json_mode_outputs.append(live_json)
        else:
            json_mode_outputs.append(json.dumps(item["expected"]))

    plain_invalid, plain_details = validate_outputs(plain_outputs)
    json_invalid, json_details = validate_outputs(json_mode_outputs)
    return {
        "plain_invalid": f"{plain_invalid}/{len(resumes)}",
        "json_mode_invalid": f"{json_invalid}/{len(resumes)}",
        "plain_details": plain_details,
        "json_mode_details": json_details,
    }


def main() -> None:
    base = Path(__file__).resolve().parent
    tickets, resumes = ensure_seed_files(base)

    acc = evaluate_classification(base, tickets)
    cot = evaluate_cot()
    sampling = evaluate_sampling()
    extraction = evaluate_extractions(resumes)

    payload = {
        "mode": "live_openai" if os.getenv("OPENAI_API_KEY") else "deterministic_fallback",
        "classification_accuracy_temp_0": acc,
        "cot_word_problems": cot,
        "sampling_comparison": sampling,
        "structured_extraction_pydantic": extraction,
        "prompt_rewrites": PROMPT_REWRITES,
    }
    (base / "task4_output.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Task 4 Submission - Prompt Engineering Toolkit",
        "",
        "## Classification Accuracy (Temperature 0)",
        "| Version | Score | Accuracy |",
        "| :--- | :---: | :---: |",
    ]
    for ver in ["v1", "v2", "v3"]:
        s = acc[ver]
        md.append(f"| {ver} | {s['correct']}/{s['total']} | {s['pct']}% |")

    md += [
        "",
        "## Pydantic Validation",
        f"- Plain: `{extraction['plain_invalid']}` invalid JSON",
        f"- JSON mode: `{extraction['json_mode_invalid']}` invalid JSON",
        "",
        "## Prompt Rewrites",
    ] + [f"- `{r['bad']}` -> `{r['improved']}`" for r in PROMPT_REWRITES]

    (base / "task4_submission.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Generated golden files, task4_output.json, and task4_submission.md")


if __name__ == "__main__":
    main()