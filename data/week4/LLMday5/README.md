# AI Resume Analyzer API (Week 4 - Day 5)

FastAPI service that evaluates candidate resumes against job descriptions using Gemini, with schema validation, retries, strict error handling, bounded async batching (`/analyze-batch`), and mocked `pytest` evaluation.

## Purpose
Provide a consistent, auditable screening API that returns a match score, matched/missing skills, and short reasoning, while failing explicitly on invalid files, oversized resumes, or upstream LLM errors.

## Architecture
- `task1_analyzer_api.py`: Baseline FastAPI resume analyzer endpoint and response schema.
- `task2_error_handling_api.py`: Hardened API with request IDs, `400` missing-input checks, `413` token limits, `415` file-type checks, `503` API-key checks, and `502` retry/timeout handling.
- `bonus_analyze_batch_api.py`: Concurrent `/analyze-batch` endpoint bounded by `asyncio.Semaphore`.
- `task1_tests_eval.py`: Mocked `TestClient` suite, 8-resume golden set evaluation, prompt-fix comparison, and coverage checks.
- `task2_demo_script.py`: Reproducible demo runner that executes one success case and one failure case and writes `task2_demo_output.json`.

## Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install fastapi uvicorn python-dotenv google-genai pytest pytest-cov