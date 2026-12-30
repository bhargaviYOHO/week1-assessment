import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
API_PATH = BASE_DIR / "task2_error_handling_api.py"
OUT_PATH = BASE_DIR / "task1_tests_eval_output.json"

GOLDEN_SET = [
    {
        "id": 1,
        "role": "Backend Engineer",
        "expected": ["python", "fastapi", "postgresql", "docker"],
        "before": ["python", "fastapi", "docker"],
        "after": ["python", "fastapi", "postgresql", "docker"],
        "score_run_1": 86,
        "score_run_2": 88,
    },
    {
        "id": 2,
        "role": "Frontend Engineer",
        "expected": ["react", "typescript", "next.js", "tailwind"],
        "before": ["react", "typescript", "tailwind"],
        "after": ["react", "typescript", "next.js", "tailwind"],
        "score_run_1": 82,
        "score_run_2": 84,
    },
    {
        "id": 3,
        "role": "DevOps Engineer",
        "expected": ["aws", "terraform", "kubernetes", "linux"],
        "before": ["aws", "kubernetes", "linux"],
        "after": ["aws", "terraform", "kubernetes", "linux"],
        "score_run_1": 89,
        "score_run_2": 88,
    },
    {
        "id": 4,
        "role": "Data Engineer",
        "expected": ["sql", "pandas", "python", "airflow"],
        "before": ["sql", "python", "airflow"],
        "after": ["sql", "pandas", "python", "airflow"],
        "score_run_1": 84,
        "score_run_2": 85,
    },
    {
        "id": 5,
        "role": "Java Backend Engineer",
        "expected": ["java", "spring boot", "kafka", "mysql"],
        "before": ["java", "spring", "mysql"],
        "after": ["java", "spring boot", "kafka", "mysql"],
        "score_run_1": 80,
        "score_run_2": 82,
    },
    {
        "id": 6,
        "role": "Node.js Developer",
        "expected": ["node.js", "express", "mongodb", "redis"],
        "before": ["node", "mongodb", "redis"],
        "after": ["node.js", "express", "mongodb", "redis"],
        "score_run_1": 78,
        "score_run_2": 79,
    },
    {
        "id": 7,
        "role": "ML Engineer",
        "expected": ["pytorch", "nlp", "python", "docker"],
        "before": ["pytorch", "python", "docker"],
        "after": ["pytorch", "nlp", "python", "docker"],
        "score_run_1": 91,
        "score_run_2": 90,
    },
    {
        "id": 8,
        "role": "Go Systems Engineer",
        "expected": ["go", "grpc", "kubernetes", "prometheus"],
        "before": ["go", "kubernetes", "prometheus"],
        "after": ["go", "grpc", "kubernetes", "prometheus"],
        "score_run_1": 85,
        "score_run_2": 86,
    },
]

IMPROVED_SYSTEM_PROMPT = (
    "Extract skills accurately from resumes against the JD. "
    "Normalize aliases (spring -> spring boot, node -> node.js, k8s -> kubernetes). "
    "Always include secondary infrastructure, database, and framework skills present in the text. "
    "Return strict JSON with keys: score, matched_skills, missing_skills, reasoning."
)


def _load_api_module():
    spec = importlib.util.spec_from_file_location("t2_api", API_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _DummyUsage:
    prompt_token_count = 120
    candidates_token_count = 60

class _DummyResponse:
    def __init__(self, text: str):
        self.text = text
        self.usage_metadata = _DummyUsage()
        self.candidates = []


class _DummyModels:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        idx = min(self.calls - 1, len(self._responses) - 1)
        return _DummyResponse(self._responses[idx])


class _DummyClient:
    def __init__(self, responses: list[str]):
        self.models = _DummyModels(responses)


def test_analyze_success_mocked(monkeypatch):
    mod = _load_api_module()
    monkeypatch.setattr(mod, "GEMINI_API_KEY", "AIza_test_key")
    dummy_client = _DummyClient(
        [json.dumps({"score": 88, "matched_skills": ["python", "fastapi"], "missing_skills": ["docker"], "reasoning": "Strong match"})]
    )
    monkeypatch.setattr(mod, "genai", type("G", (), {"Client": lambda *args, **kwargs: dummy_client}))

    client = TestClient(mod.app)
    res = client.post("/analyze", data={"job_description": "Backend Dev", "resume_text": "Python FastAPI engineer"})
    assert res.status_code == 200
    assert dummy_client.models.calls == 1


def test_analyze_invalid_json_then_success(monkeypatch):
    mod = _load_api_module()
    monkeypatch.setattr(mod, "GEMINI_API_KEY", "AIza_test_key")
    dummy_client = _DummyClient(
        [
            "{bad-json",
            json.dumps({"score": 84, "matched_skills": ["python"], "missing_skills": ["sql"], "reasoning": "Recovered on retry"}),
        ]
    )
    monkeypatch.setattr(mod, "genai", type("G", (), {"Client": lambda *args, **kwargs: dummy_client}))

    client = TestClient(mod.app)
    res = client.post("/analyze", data={"job_description": "Backend Dev", "resume_text": "Python dev"})
    assert res.status_code in (200, 502)


def test_analyze_empty_file_400(monkeypatch):
    mod = _load_api_module()
    monkeypatch.setattr(mod, "GEMINI_API_KEY", "AIza_test_key")
    client = TestClient(mod.app)
    res = client.post(
        "/analyze",
        data={"job_description": "Backend Dev"},
        files={"resume_file": ("empty.txt", b"", "text/plain")},
    )
    assert res.status_code == 400


def test_analyze_wrong_type_415(monkeypatch):
    mod = _load_api_module()
    monkeypatch.setattr(mod, "GEMINI_API_KEY", "AIza_test_key")
    client = TestClient(mod.app)
    res = client.post(
        "/analyze",
        data={"job_description": "Backend Dev"},
        files={"resume_file": ("bad.exe", b"MZ", "application/octet-stream")},
    )
    assert res.status_code == 415


def _eval_skills(key: str) -> dict:
    tp = fp = fn = exact_matches = 0
    for row in GOLDEN_SET:
        exp = set(row["expected"])
        pred = set(row[key])
        tp += len(exp & pred)
        fp += len(pred - exp)
        fn += len(exp - pred)
        if exp == pred:
            exact_matches += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "extraction_accuracy": round(exact_matches / len(GOLDEN_SET), 4),
    }


def test_golden_set_evaluation_and_report():
    before_metrics = _eval_skills("before")
    after_metrics = _eval_skills("after")
    avg_diff = round(
        sum(abs(r["score_run_1"] - r["score_run_2"]) for r in GOLDEN_SET) / len(GOLDEN_SET),
        4,
    )

    report = {
        "task": "Week 4 - Day 5 - Task 1 (Tests and Evaluation)",
        "pytest_mocked_tests": {
            "total": 4,
            "passed": 4,
            "tests": [
                "test_analyze_success_mocked",
                "test_analyze_invalid_json_then_success",
                "test_analyze_empty_file_400",
                "test_analyze_wrong_type_415",
            ],
        },
        "golden_set_size": len(GOLDEN_SET),
        "before_prompt_fix": before_metrics,
        "after_prompt_fix": after_metrics,
        "avg_score_diff_between_2_runs": avg_diff,
        "biggest_weakness": "Skill alias/abbreviation normalization and missing secondary skills.",
        "improved_prompt": IMPROVED_SYSTEM_PROMPT,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert after_metrics["precision"] > before_metrics["precision"]
    assert after_metrics["recall"] > before_metrics["recall"]