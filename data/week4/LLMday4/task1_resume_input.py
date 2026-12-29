import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple

import pymupdf  # PyMuPDF

try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base) with a word-based fallback."""
    if not text:
        return 0
    if _ENCODING is not None:
        return len(_ENCODING.encode(text))
    return max(1, int(len(text.split()) * 1.3))


def clean_resume_text(raw_text: str) -> str:
    """Remove common headers, page numbers, and extra whitespace."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = []

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue

        # Drop standalone page numbers / headers
        if re.fullmatch(
            r"(?i)(page\s*\d+(\s*(of|/)\s*\d+)?|[-–—]?\s*\d+\s*[-–—]?)",
            stripped,
        ):
            continue
        if re.fullmatch(r"(?i)(curriculum vitae|resume|confidential(\s+document)?)", stripped):
            continue

        cleaned_lines.append(re.sub(r"[ \t]+", " ", stripped))

    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def read_resume(path: str | Path) -> Tuple[str, str | None]:
    """Extract and clean text from PDF (PyMuPDF) or plain text files."""
    file_path = Path(path)
    if not file_path.exists():
        return "", f"Error - file not found: {file_path.name}"

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        try:
            doc = pymupdf.open(str(file_path))
        except Exception as exc:
            return "", f"Error - unable to open PDF ({exc})"

        with doc:
            raw_text = "\n".join(page.get_text("text") for page in doc).strip()

        if not raw_text:
            return "", "Error - no text found (scanned file)"

        cleaned = clean_resume_text(raw_text)
        if not cleaned:
            return "", "Error - no text found (scanned file)"
        return cleaned, None

    if suffix in {".txt", ".md"}:
        try:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return "", f"Error - unable to read text file ({exc})"

        cleaned = clean_resume_text(raw_text)
        if not cleaned:
            return "", "Error - empty resume file"
        return cleaned, None

    return "", f"Error - unsupported file format: {suffix}"


def analyze_resumes(resumes_dir: str | Path, output_dir: str | Path) -> Dict[str, Any]:
    """Read all sample resumes and write summary report + JSON."""
    res_path = Path(resumes_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    files = sorted(
        [p for p in res_path.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}],
        key=lambda p: p.name.lower(),
    )

    records = []
    lines = []

    for file_path in files:
        cleaned_text, error = read_resume(file_path)
        if error:
            lines.append(f"{file_path.name}: {error}")
            records.append(
                {
                    "file_name": file_path.name,
                    "status": "error",
                    "error": error,
                    "characters": 0,
                    "tokens": 0,
                }
            )
        else:
            chars = len(cleaned_text)
            tokens = count_tokens(cleaned_text)
            lines.append(f"{file_path.name}: {chars} characters, {tokens} tokens")
            records.append(
                {
                    "file_name": file_path.name,
                    "status": "ok",
                    "error": None,
                    "characters": chars,
                    "tokens": tokens,
                }
            )

    (out_path / "task1_resume_input_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_path / "task1_resume_input_output.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    return {"lines": lines, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1: Resume Input Handling")
    parser.add_argument("--resumes-dir", default="resumes", help="Folder with 8 sample resumes")
    parser.add_argument("--output-dir", default=".", help="Folder for output report files")
    args = parser.parse_args()

    result = analyze_resumes(args.resumes_dir, args.output_dir)
    for line in result["lines"]:
        print(line)


if __name__ == "__main__":
    main()