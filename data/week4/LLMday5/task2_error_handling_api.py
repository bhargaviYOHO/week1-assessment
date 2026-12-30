import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError, ServerError
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("task2_error_handling")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))
MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", "4000"))
MAX_RETRIES = 2
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

app = FastAPI(title="Resume Analyzer API - Task 2 Error Handling")


class UsageInfo(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class AnalyzeResponse(BaseModel):
    request_id: str
    candidate_name: str
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str
    usage: UsageInfo
    estimated_cost_usd: float


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("req=%s path=%s unhandled_error", request_id, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"request_id": request_id, "detail": "Internal server error."},
            headers={"x-request-id": request_id},
        )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["x-request-id"] = request_id
    logger.info(
        "req=%s method=%s path=%s status=%s latency_ms=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, json.JSONDecodeError, ServerError)):
        return True
    if isinstance(exc, ClientError):
        msg = str(exc)
        return "429" in msg or "RESOURCE_EXHAUSTED" in msg
    if isinstance(exc, APIError):
        return getattr(exc, "code", None) in {429, 500, 502, 503, 504}
    return False


async def call_gemini_with_retry(
    client: genai.Client,
    prompt: str,
    request_id: str,
) -> tuple[dict[str, Any], UsageInfo]:
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    client.models.generate_content,
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
            raw_text = (response.text or "").strip()
            parsed = json.loads(raw_text)
            meta = response.usage_metadata
            usage = UsageInfo(
                input_tokens=getattr(meta, "prompt_token_count", 0) or estimate_tokens(prompt),
                output_tokens=getattr(meta, "candidates_token_count", 0) or estimate_tokens(raw_text),
                total_tokens=getattr(meta, "total_token_count", 0) or 0,
            )
            if usage.total_tokens == 0:
                usage.total_tokens = usage.input_tokens + usage.output_tokens
            return parsed, usage
        except Exception as exc:
            last_error = exc
            logger.warning(
                "req=%s attempt=%s/%s llm_error=%s",
                request_id,
                attempt,
                MAX_RETRIES,
                type(exc).__name__,
            )
            if attempt < MAX_RETRIES and is_retryable_error(exc):
                await asyncio.sleep(0.5 * attempt)
                continue
            break

    status_code = 503 if isinstance(last_error, (TimeoutError, asyncio.TimeoutError)) else 502
    friendly = (
        "LLM request timed out. Please try again."
        if status_code == 503
        else f"LLM service failed after {MAX_RETRIES} attempts: {type(last_error).__name__}."
    )
    raise HTTPException(status_code=status_code, detail=friendly)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "api_key_configured": bool(GEMINI_API_KEY),
        "max_resume_tokens": MAX_RESUME_TOKENS,
        "timeout_seconds": LLM_TIMEOUT_SECONDS,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_resume(
    request: Request,
    job_description: str = Form(...),
    resume_text: str | None = Form(default=None),
    resume_file: UploadFile | None = File(default=None),
) -> AnalyzeResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4())[:8])

    if not GEMINI_API_KEY or GEMINI_API_KEY.startswith("AQ."):
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is missing or invalid in .env.",
        )

    if not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description cannot be empty.")

    content = (resume_text or "").strip()
    if resume_file is not None:
        ext = Path(resume_file.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}.",
            )
        raw_bytes = await resume_file.read()
        content = raw_bytes.decode("utf-8", errors="ignore").strip()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Provide either resume_file or resume_text.",
        )

    if estimate_tokens(content) > MAX_RESUME_TOKENS:
        raise HTTPException(
            status_code=413,
            detail=f"Resume exceeds maximum token limit ({MAX_RESUME_TOKENS} tokens).",
        )

    prompt = (
        "Return strict JSON with keys: candidate_name, score (0-100), "
        "matched_skills (list), missing_skills (list), reasoning.\n"
        f"JD: {job_description}\nResume: {content}"
    )

    client = genai.Client(api_key=GEMINI_API_KEY)
    parsed, usage = await call_gemini_with_retry(client, prompt, request_id)

    in_rate = float(os.getenv("INPUT_COST_PER_1M", "0.30"))
    out_rate = float(os.getenv("OUTPUT_COST_PER_1M", "2.50"))
    cost = round((usage.input_tokens / 1_000_000) * in_rate + (usage.output_tokens / 1_000_000) * out_rate, 6)

    return AnalyzeResponse(
        request_id=request_id,
        candidate_name=str(parsed.get("candidate_name", "Unknown")),
        score=int(parsed.get("score", 0)),
        matched_skills=list(parsed.get("matched_skills", [])),
        missing_skills=list(parsed.get("missing_skills", [])),
        reasoning=str(parsed.get("reasoning", "")),
        usage=usage,
        estimated_cost_usd=cost,
    )