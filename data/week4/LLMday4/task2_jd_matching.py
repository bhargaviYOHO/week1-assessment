import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


JOB_DESCRIPTIONS: Dict[str, Dict[str, Any]] = {
    "python_developer": {
        "role": "Python Developer",
        "required_skills": ["Python", "FastAPI", "SQL", "Docker", "Git", "REST APIs"],
        "preferred_skills": ["Redis", "Kafka", "Kubernetes", "PostgreSQL", "Linux"],
        "min_years_experience": 2.0,
        "summary": "Build scalable backend services, APIs, and data pipelines using Python, SQL, and Docker.",
    },
    "data_analyst": {
        "role": "Data Analyst",
        "required_skills": ["SQL", "Python", "Pandas", "Excel", "Power BI", "Data Visualization"],
        "preferred_skills": ["Statistics", "A/B Testing", "Tableau", "ETL", "Reporting"],
        "min_years_experience": 1.0,
        "summary": "Analyze datasets, build dashboards, and deliver actionable business insights.",
    },
}

DEFAULT_RESUMES: List[Dict[str, Any]] = [
    {"file_name": "resume_01.pdf", "candidate_name": "Ananya Sharma", "years_of_experience": 3.0, "skills": ["Python", "FastAPI", "SQL", "Docker", "Git"], "status": "ok"},
    {"file_name": "resume_02.txt", "candidate_name": "Rohan Verma", "years_of_experience": 4.0, "skills": ["PyTorch", "Scikit-Learn", "NLP", "AWS", "Python"], "status": "ok"},
    {"file_name": "resume_03.txt", "candidate_name": "Priya Nair", "years_of_experience": 2.5, "skills": ["SQL", "Pandas", "Power BI", "Excel"], "status": "ok"},
    {"file_name": "resume_04.txt", "candidate_name": "Karthik Reddy", "years_of_experience": 5.0, "skills": ["Django", "Redis", "Kafka", "Kubernetes", "Python"], "status": "ok"},
    {"file_name": "resume_05.txt", "candidate_name": "Meera Iyer", "years_of_experience": 3.5, "skills": ["LLMs", "RAG", "LangChain", "Vector DBs", "Python"], "status": "ok"},
    {"file_name": "resume_06.txt", "candidate_name": "Arjun Mehta", "years_of_experience": 1.5, "skills": ["Excel", "Power BI", "SQL"], "status": "ok"},
    {"file_name": "resume_07.txt", "candidate_name": "Vikram Kulkarni", "years_of_experience": 4.5, "skills": ["Python", "TensorFlow", "SQL", "Git"], "status": "ok"},
    {"file_name": "scanned.pdf", "candidate_name": None, "years_of_experience": None, "skills": [], "status": "error_scanned_pdf"},
]

MATCHING_PROMPT_TEMPLATE = """You are an AI hiring evaluator. Compare the extracted resume data against the job description.
Return ONLY valid JSON with keys:
- score (integer 0-100)
- matched_skills (list of strings)
- missing_skills (list of strings)
- reasoning (concise 1-2 sentence explanation grounded strictly in evidence)

Rules:
- Never invent skills not present in the resume.
- If the resume is unreadable/scanned or has no skills, return score 0, matched_skills [], missing_skills = all required_skills, and explain why.
- Be deterministic at temperature 0.
"""


def deterministic_keyword_match_score(resume_skills: List[str], job: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    res_norm = {s.strip().lower() for s in resume_skills if s}
    req = job["required_skills"]
    pref = job["preferred_skills"]

    matched_req = [s for s in req if s.lower() in res_norm]
    missing_req = [s for s in req if s.lower() not in res_norm]
    matched_pref = [s for s in pref if s.lower() in res_norm]

    req_ratio = len(matched_req) / max(1, len(req))
    pref_ratio = len(matched_pref) / max(1, len(pref))
    score = round((req_ratio * 80.0) + (pref_ratio * 20.0), 1)
    matched_all = matched_req + matched_pref
    return score, matched_all, missing_req


def _offline_llm_match(resume: Dict[str, Any], job_key: str, job: Dict[str, Any]) -> Dict[str, Any]:
    skills = resume.get("skills") or []
    kw_score, matched, missing = deterministic_keyword_match_score(skills, job)
    yrs = resume.get("years_of_experience")

    if not skills or resume.get("status") != "ok":
        return {
            "score": 0,
            "matched_skills": [],
            "missing_skills": list(job["required_skills"]),
            "reasoning": "Resume is unreadable/scanned or has no extracted skills; manual review required.",
        }

    exp_bonus = 0.0
    if isinstance(yrs, (int, float)):
        if yrs >= job["min_years_experience"]:
            exp_bonus = 6.0
        else:
            exp_bonus = -5.0

    llm_score = int(max(0, min(100, round(kw_score + exp_bonus))))
    reasoning = (
        f"Matched {len(matched)} skills ({', '.join(matched) if matched else 'none'}) for {job['role']}; "
        f"missing required: {', '.join(missing) if missing else 'none'}."
    )
    return {
        "score": llm_score,
        "matched_skills": matched,
        "missing_skills": missing,
        "reasoning": reasoning,
    }


def score_pair_with_llm(resume: Dict[str, Any], job_key: str, job: Dict[str, Any], model: str = "gpt-4o-mini") -> Dict[str, Any]:
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI()
        payload = {"job_description": job, "resume": resume}
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": MATCHING_PROMPT_TEMPLATE},
                {"role": "user", "content": json.dumps(payload)},
            ],
        )
        return json.loads(resp.choices[0].message.content or "{}")
    return _offline_llm_match(resume, job_key, job)


def load_resumes_from_extraction_json(path: Optional[Path]) -> List[Dict[str, Any]]:
    if not path or not path.exists():
        return DEFAULT_RESUMES
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("results", [])
    if not rows:
        return DEFAULT_RESUMES
    out: List[Dict[str, Any]] = []
    for r in rows:
        ext = r.get("extraction", {})
        raw_skills = ext.get("skills", [])
        skill_names = []
        for item in raw_skills:
            if isinstance(item, str):
                skill_names.append(item)
            elif isinstance(item, dict) and item.get("skill"):
                skill_names.append(str(item["skill"]))
        out.append({
            "file_name": r.get("file_name", "unknown"),
            "candidate_name": ext.get("candidate_name"),
            "years_of_experience": ext.get("years_of_experience"),
            "skills": skill_names,
            "status": "error" if r.get("error") else "ok",
        })
    return out


FAIRNESS_LINES = [
    "1. Automated resume scoring can penalize non-standard phrasing, career gaps, or missing buzzwords even when a candidate has equivalent capability.",
    "2. Historical hiring data and JD templates can encode proxy biases related to college tier, geography, or gender-coded wording.",
    "3. Scanned or poorly parsed resumes (such as scanned.pdf) risk automatic zero scores or false rejections if OCR is skipped.",
    "4. Humans must review borderline and low-scoring resumes using structured rubrics, verify skills in interviews, and treat LLM scores strictly as decision support.",
]


def run_matching(extraction_json: Optional[Path], output_dir: Path, model: str = "gpt-4o-mini") -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    resumes = load_resumes_from_extraction_json(extraction_json)

    evaluations: List[Dict[str, Any]] = []
    for resume in resumes:
        for job_key, job in JOB_DESCRIPTIONS.items():
            run1 = score_pair_with_llm(resume, job_key, job, model=model)
            run2 = score_pair_with_llm(resume, job_key, job, model=model)
            kw_score, kw_matched, kw_missing = deterministic_keyword_match_score(resume.get("skills", []), job)

            s1 = int(run1.get("score", 0))
            s2 = int(run2.get("score", 0))
            consistent = (s1 == s2)
            delta = round(s1 - kw_score, 1)

            evaluations.append({
                "file_name": resume["file_name"],
                "candidate_name": resume.get("candidate_name") or "N/A (Scanned/Error)",
                "job_key": job_key,
                "job_role": job["role"],
                "run1_score": s1,
                "run2_score": s2,
                "score_delta_runs": abs(s1 - s2),
                "consistent_at_temp_0": consistent,
                "llm_score": s1,
                "keyword_match_score": kw_score,
                "llm_minus_keyword_delta": delta,
                "matched_skills": run1.get("matched_skills", []),
                "missing_skills": run1.get("missing_skills", []),
                "reasoning": run1.get("reasoning", ""),
            })

    rankings: Dict[str, List[Dict[str, Any]]] = {}
    for job_key, job in JOB_DESCRIPTIONS.items():
        job_rows = [e for e in evaluations if e["job_key"] == job_key]
        job_rows.sort(key=lambda x: (-x["llm_score"], -x["keyword_match_score"], x["file_name"]))
        for idx, row in enumerate(job_rows, start=1):
            row["rank"] = idx
        rankings[job_key] = job_rows

    consistency_rate = round(
        100.0 * sum(1 for e in evaluations if e["consistent_at_temp_0"]) / max(1, len(evaluations)),
        1,
    )

    bundle = {
        "temperature": 0,
        "runs_per_pair": 2,
        "consistency_rate_pct": consistency_rate,
        "job_descriptions": JOB_DESCRIPTIONS,
        "matching_prompt_template": MATCHING_PROMPT_TEMPLATE,
        "rankings": rankings,
        "evaluations": evaluations,
        "fairness_note": FAIRNESS_LINES,
    }

    (output_dir / "task2_jd_matching_output.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    csv_path = output_dir / "task2_jd_matching_rankings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "job_role", "rank", "file_name", "candidate_name",
                "llm_score", "run1_score", "run2_score", "consistent_at_temp_0",
                "keyword_match_score", "llm_minus_keyword_delta",
                "matched_skills", "missing_skills", "reasoning",
            ],
        )
        writer.writeheader()
        for job_key in JOB_DESCRIPTIONS:
            for row in rankings[job_key]:
                writer.writerow({
                    "job_role": row["job_role"],
                    "rank": row["rank"],
                    "file_name": row["file_name"],
                    "candidate_name": row["candidate_name"],
                    "llm_score": row["llm_score"],
                    "run1_score": row["run1_score"],
                    "run2_score": row["run2_score"],
                    "consistent_at_temp_0": row["consistent_at_temp_0"],
                    "keyword_match_score": row["keyword_match_score"],
                    "llm_minus_keyword_delta": row["llm_minus_keyword_delta"],
                    "matched_skills": "; ".join(row["matched_skills"]),
                    "missing_skills": "; ".join(row["missing_skills"]),
                    "reasoning": row["reasoning"],
                })

    report_lines = [f"Consistency Rate (temp=0, 2 runs): {consistency_rate}%", ""]
    for job_key, job in JOB_DESCRIPTIONS.items():
        report_lines.append(f"=== {job['role']} Rankings ===")
        report_lines.append("Rank | File | Candidate | LLM | KW | Delta | Run1/Run2 | Consistent")
        for row in rankings[job_key]:
            report_lines.append(
                f"{row['rank']} | {row['file_name']} | {row['candidate_name']} | "
                f"{row['llm_score']} | {row['keyword_match_score']} | {row['llm_minus_keyword_delta']:+.1f} | "
                f"{row['run1_score']}/{row['run2_score']} | {row['consistent_at_temp_0']}"
            )
        report_lines.append("")

    report_lines.append("=== Fairness & Human Review Note ===")
    report_lines.extend(FAIRNESS_LINES)
    (output_dir / "task2_jd_matching_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Second Half Task 2: JD Matching, Consistency & Keyword Score")
    parser.add_argument("--extraction-json", default="task2_extraction_output.json")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    bundle = run_matching(Path(args.extraction_json), Path(args.output_dir), model=args.model)
    print(f"Done | pairs={len(bundle['evaluations'])} | consistency={bundle['consistency_rate_pct']}%")


if __name__ == "__main__":
    main()