import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

BONUS_SKILL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["skill", "evidence", "confidence"],
    "additionalProperties": False,
    "properties": {
        "skill": {"type": "string"},
        "evidence": {
            "type": ["string", "null"],
            "description": "Exact sentence or line from the resume supporting this skill.",
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}


def find_supporting_sentence(text: str, skill: str) -> Optional[str]:
    if not text or not skill:
        return None
    units = re.split(r"(?<=[.!?])\s+|\n+", text)
    pattern = re.compile(rf"\b{re.escape(skill)}\b", re.IGNORECASE)
    for unit in units:
        cleaned = " ".join(unit.split()).strip()
        if cleaned and pattern.search(cleaned):
            return cleaned
    return None


def enrich_skills_with_evidence(skills: List[Any], resume_text: str) -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for item in skills or []:
        if isinstance(item, str):
            skill_name = item.strip()
            existing_quote = None
            existing_conf = None
        elif isinstance(item, dict):
            skill_name = str(item.get("skill", "")).strip()
            existing_quote = item.get("evidence") or item.get("evidence_quote")
            existing_conf = item.get("confidence")
        else:
            continue
        if not skill_name:
            continue
        evidence = find_supporting_sentence(resume_text, skill_name) or existing_quote
        confidence = (
            float(existing_conf)
            if isinstance(existing_conf, (int, float))
            else (0.9 if evidence else 0.3)
        )
        enriched.append(
            {
                "skill": skill_name,
                "evidence": evidence,
                "confidence": round(max(0.0, min(1.0, confidence)), 2),
            }
        )
    return enriched


def load_resume_texts(resumes_dir: Path) -> Dict[str, str]:
    texts: Dict[str, str] = {}
    if not resumes_dir.exists():
        return texts
    for path in resumes_dir.iterdir():
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            texts[path.name] = path.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".pdf":
            try:
                import pymupdf

                with pymupdf.open(str(path)) as doc:
                    texts[path.name] = "\n".join(p.get_text("text") for p in doc)
            except Exception:
                texts[path.name] = ""
    return texts


def apply_bonus_evidence(
    extraction_json_path: Path, resumes_dir: Path, output_json_path: Path
) -> Dict[str, Any]:
    data = json.loads(extraction_json_path.read_text(encoding="utf-8"))
    resume_texts = load_resume_texts(resumes_dir)
    for entry in data.get("results", []):
        file_name = entry.get("file_name", "")
        resume_text = resume_texts.get(file_name, "")
        extraction = entry.get("extraction", {})
        extraction["skills"] = enrich_skills_with_evidence(
            extraction.get("skills", []), resume_text
        )
    data["bonus_skill_schema"] = BONUS_SKILL_SCHEMA
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bonus Challenge: Add evidence quote and confidence per skill"
    )
    parser.add_argument("--input-json", default="task2_extraction_output.json")
    parser.add_argument("--resumes-dir", default="resumes")
    parser.add_argument("--output-json", default="bonus_skill_evidence_output.json")
    args = parser.parse_args()
    updated = apply_bonus_evidence(
        Path(args.input_json), Path(args.resumes_dir), Path(args.output_json)
    )
    print(f"Updated {len(updated.get('results', []))} resumes -> {args.output_json}")


if __name__ == "__main__":
    main()