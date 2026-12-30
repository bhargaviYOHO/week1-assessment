import importlib.util
import json
from pathlib import Path
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
API_PATH = BASE_DIR / "task2_error_handling_api.py"
OUT_PATH = BASE_DIR / "task2_demo_output.json"


def _load_api_module():
    spec = importlib.util.spec_from_file_location("t2_demo_api", API_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _DummyUsage:
    prompt_token_count = 140
    candidates_token_count = 75


class _DummyResponse:
    def __init__(self, text: str):
        self.text = text
        self.usage_metadata = _DummyUsage()
        self.candidates = []


class _DummyModels:
    def __init__(self, payload: str):
        self._payload = payload

    def generate_content(self, **kwargs):
        return _DummyResponse(self._payload)


class _DummyClient:
    def __init__(self, payload: str):
        self.models = _DummyModels(payload)


def run_demo() -> dict:
    mod = _load_api_module()
    mock_json = json.dumps(
        {
            "score": 87,
            "matched_skills": ["python", "fastapi", "postgresql", "docker"],
            "missing_skills": ["kubernetes"],
            "reasoning": "Strong backend match with FastAPI, PostgreSQL, and Docker; Kubernetes not listed.",
        }
    )

    orig_key = getattr(mod, "GEMINI_API_KEY", "")
    orig_genai = getattr(mod, "genai", None)
    orig_client = getattr(mod, "client", None)

    mod.GEMINI_API_KEY = "AIza_demo_key"
    mod.genai = type("DummyGenAI", (), {"Client": lambda *a, **kw: _DummyClient(mock_json)})
    if hasattr(mod, "client"):
        mod.client = _DummyClient(mock_json)

    try:
        client = TestClient(mod.app)
        success_res = client.post(
            "/analyze",
            data={"job_description": "Backend Engineer with Python, FastAPI, PostgreSQL, Docker, Kubernetes"},
            files={"resume_file": ("candidate_resume.txt", b"Python, FastAPI, PostgreSQL, Docker", "text/plain")},
        )
        failure_res = client.post(
            "/analyze",
            data={"job_description": "Backend Engineer with Python, FastAPI"},
            files={"resume_file": ("resume.exe", b"MZ-invalid", "application/octet-stream")},
        )
    finally:
        mod.GEMINI_API_KEY = orig_key
        if orig_genai is not None:
            mod.genai = orig_genai
        if hasattr(mod, "client"):
            mod.client = orig_client

    output = {
        "demo_duration_minutes": 5,
        "step_1_resume_upload_success": {"status_code": success_res.status_code, "response": success_res.json()},
        "step_2_failure_case_wrong_type": {"status_code": failure_res.status_code, "response": failure_res.json()},
        "prepared_answers": {
            "can_it_be_wrong": "Yes. Verify matched/missing skills and reasoning against the resume.",
            "how_do_you_stop_bias": "Rubric-based JD prompts, golden-set checks, and human-in-the-loop review.",
        },
    }
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
