import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("bonus_analyze_batch")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
MAX_CONCURRENCY = int(os.getenv("BATCH_MAX_CONCURRENCY", "3"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))
MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", "4000"))

app = FastAPI(title="Resume Analyzer API - Bonus /analyze-batch")


class ResumeItem(BaseModel):
    candidate_name: str = Field(min_length=1)
    resume_text: str = Field(min_length=1)


class BatchAnalyzeRequest(BaseModel):
    job_description: str = Field(min_length=1)
    resumes: list[ResumeItem] = Field(min_length=1, max_length=25)
    max_concurrency: int | None = Field(default=None, ge=1, le=10)


class BatchItemResult(BaseModel):
    index: int
    candidate_name: str
    status: str
    score: int | None = None
    matched_skills: list[str] = []
    missing_skills: list[str] = []
    reasoning: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class BatchAnalyzeResponse(BaseModel):
    request_id: str
    concurrency_limit: int
    total_resumes: int
    succeeded: int
    failed: int
    total_estimated_cost_usd: float
    results: list[BatchItemResult]


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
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


async def _analyze_single(
    client: genai.Client | None,
    semaphore: asyncio.Semaphore,
    request_id: str,
    job_description: str,
    index: int,
    item: ResumeItem,
) -> BatchItemResult:
    async with semaphore:
        if estimate_tokens(item.resume_text) > MAX_RESUME_TOKENS:
            return BatchItemResult(
                index=index,
                candidate_name=item.candidate_name,
                status="rejected_413",
                reasoning=f"Resume exceeds maximum token limit ({MAX_RESUME_TOKENS} tokens).",
            )

        if not GEMINI_API_KEY or GEMINI_API_KEY.startswith("AQ.") or client is None:
            return BatchItemResult(
                index=index,
                candidate_name=item.candidate_name,
                status="failed_503",
                reasoning="GEMINI_API_KEY is missing or invalid in .env.",
            )

        prompt = (
            "Return strict JSON with keys: score (0-100), matched_skills (list), "
            "missing_skills (list), reasoning.\n"
            f"JD: {job_description}\nResume: {item.resume_text}"
        )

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
            parsed = json.loads((response.text or "").strip())
            meta = response.usage_metadata
            in_tok = getattr(meta, "prompt_token_count", 0) or estimate_tokens(prompt)
            out_tok = getattr(meta, "candidates_token_count", 0) or 80
            cost = round((in_tok / 1_000_000) * 0.30 + (out_tok / 1_000_000) * 2.50, 6)
            return BatchItemResult(
                index=index,
                candidate_name=item.candidate_name,
                status="ok",
                score=int(parsed.get("score", 0)),
                matched_skills=list(parsed.get("matched_skills", [])),
                missing_skills=list(parsed.get("missing_skills", [])),
                reasoning=str(parsed.get("reasoning", "")),
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost,
            )
        except Exception as exc:
            logger.warning("req=%s idx=%s batch_item_error=%s", request_id, index, type(exc).__name__)
            return BatchItemResult(
                index=index,
                candidate_name=item.candidate_name,
                status="failed_502",
                reasoning=f"LLM error: {type(exc).__name__}",
            )


@app.post("/analyze-batch", response_model=BatchAnalyzeResponse)
async def analyze_batch(request: Request, payload: BatchAnalyzeRequest) -> BatchAnalyzeResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4())[:8])
    limit = payload.max_concurrency or MAX_CONCURRENCY
    semaphore = asyncio.Semaphore(limit)

    client = genai.Client(api_key=GEMINI_API_KEY) if (GEMINI_API_KEY and not GEMINI_API_KEY.startswith("AQ.")) else None

    tasks = [
        _analyze_single(client, semaphore, request_id, payload.job_description, idx, item)
        for idx, item in enumerate(payload.resumes)
    ]
    results = await asyncio.gather(*tasks)

    succeeded = sum(1 for r in results if r.status == "ok")
    failed = len(results) - succeeded
    total_cost = round(sum(r.estimated_cost_usd for r in results), 6)

    return BatchAnalyzeResponse(
        request_id=request_id,
        concurrency_limit=limit,
        total_resumes=len(results),
        succeeded=succeeded,
        failed=failed,
        total_estimated_cost_usd=total_cost,
        results=results,
    )