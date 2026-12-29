import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

JOB_DESCRIPTIONS: Dict[str, Dict[str, Any]] = {
    "python_developer": {
        "role": "Python Developer",
        "required_skills": ["Python", "FastAPI", "SQL", "Docker", "Git", "REST APIs"],
        "preferred_skills": ["Redis", "Kafka", "Kubernetes", "PostgreSQL", "Linux"],
    },
    "data_analyst": {
        "role": "Data Analyst",
        "required_skills": ["SQL", "Python", "Pandas", "Excel", "Power BI", "Data Visualization"],
        "preferred_skills": ["Statistics", "A/B Testing", "Tableau", "ETL", "Reporting"],
    },
}


def compute_keyword_match_score(
    resume_skills: List[str], job: Dict[str, Any]
) -> Tuple[float, List[str], List[str], List[str]]:
    """Deterministic keyword match score (0-100): 80% required skills + 20% preferred skills."""
    normalized = {s.strip().lower() for s in resume_skills if isinstance(s, str) and s.strip()}
    required = job.get("required_skills", [])
    preferred = job.get("preferred_skills", [])

    matched_req = [s for s in required if s.lower() in normalized]
    missing_req = [s for s in required if s.lower() not in normalized]
    matched_pref = [s for s in preferred if s.lower() in normalized]

    req_ratio = len(matched_req) / max(1, len(required))
    pref_ratio = len(matched_pref) / max(1, len(preferred))
    score = round((req_ratio * 80.0) + (pref_ratio * 20.0), 1)
    return score, matched_req + matched_pref, missing_req, matched_pref


def compare_scores(jd_matching_json: Path, output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(jd_matching_json.read_text(encoding="utf-8"))
    evaluations = data.get("evaluations", [])

    comparisons: List[Dict[str, Any]] = []
    for row in evaluations:
        job_key = row.get("job_key", "python_developer")
        job = JOB_DESCRIPTIONS.get(job_key, JOB_DESCRIPTIONS["python_developer"])
        matched_skills = row.get("matched_skills", [])

        kw_score, kw_matched, kw_missing, kw_pref = compute_keyword_match_score(
            matched_skills, job
        )
        llm_score = float(row.get("llm_score", row.get("run1_score", 0)))
        delta = round(llm_score - kw_score, 1)

        if abs(delta) <= 5.0:
            alignment = "aligned"
        elif delta > 5.0:
            alignment = "llm_higher"
        else:
            alignment = "keyword_higher"

        comparisons.append({
            "job_role": row.get("job_role", job["role"]),
            "file_name": row.get("file_name", "unknown"),
            "candidate_name": row.get("candidate_name", "N/A"),
            "llm_score": llm_score,
            "keyword_score": kw_score,
            "delta_llm_minus_kw": delta,
            "abs_delta": abs(delta),
            "alignment": alignment,
            "kw_matched_count": len(kw_matched),
            "kw_missing_req_count": len(kw_missing),
            "kw_preferred_matched": kw_pref,
        })

    avg_llm = round(sum(c["llm_score"] for c in comparisons) / max(1, len(comparisons)), 2)
    avg_kw = round(sum(c["keyword_score"] for c in comparisons) / max(1, len(comparisons)), 2)
    mae = round(sum(c["abs_delta"] for c in comparisons) / max(1, len(comparisons)), 2)

    bundle = {
        "total_pairs": len(comparisons),
        "avg_llm_score": avg_llm,
        "avg_keyword_score": avg_kw,
        "mean_absolute_delta": mae,
        "comparisons": comparisons,
    }

    (output_dir / "bonus_keyword_match_comparison.json").write_text(
        json.dumps(bundle, indent=2), encoding="utf-8"
    )

    csv_path = output_dir / "bonus_keyword_match_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "job_role", "file_name", "candidate_name",
                "llm_score", "keyword_score", "delta_llm_minus_kw",
                "abs_delta", "alignment", "kw_matched_count", "kw_missing_req_count",
            ],
        )
        writer.writeheader()
        for c in comparisons:
            writer.writerow({k: c[k] for k in writer.fieldnames})

    lines = [
        "Bonus Challenge: Deterministic Keyword-Match Score vs LLM Score",
        f"Total Pairs: {len(comparisons)} | Avg LLM: {avg_llm} | Avg KW: {avg_kw} | MAE: {mae}",
        "",
        "Role | File | Candidate | LLM | KW | Delta | Alignment",
    ]
    for c in comparisons:
        lines.append(
            f"{c['job_role']} | {c['file_name']} | {c['candidate_name']} | "
            f"{c['llm_score']} | {c['keyword_score']} | {c['delta_llm_minus_kw']:+.1f} | {c['alignment']}"
        )
    (output_dir / "bonus_keyword_match_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Bonus: Keyword-match score vs LLM score")
    parser.add_argument("--input-json", default="task2_jd_matching_output.json")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    bundle = compare_scores(Path(args.input_json), Path(args.output_dir))
    print(
        f"Compared {bundle['total_pairs']} pairs | Avg LLM={bundle['avg_llm_score']} "
        f"| Avg KW={bundle['avg_keyword_score']} | MAE={bundle['mean_absolute_delta']}"
    )


if __name__ == "__main__":
    main()