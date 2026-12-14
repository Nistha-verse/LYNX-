"""
LYNX backend API.

Endpoints:
  GET  /health                    — liveness + readiness check
  POST /classify                  — classifier only (no LLM call)
  POST /chat                      — full pipeline: classify → route → LLM
  POST /v1/chat/completions       — OpenAI-compatible interface

Run with:
  uvicorn lynx_api:app --host 0.0.0.0 --port 8000
"""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from lynx.model import LYNX
from lynx.pipeline import LYNXPipeline, PipelineRequest
from lynx.provider import GroqProvider, GroqProviderError
from lynx.router import LYNXRouter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Application state — loaded once at startup
# ---------------------------------------------------------------------------

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(_BASE / "config.json", encoding="utf-8") as fh:
        config = json.load(fh)

    lynx = LYNX()
    router = LYNXRouter(config=config)

    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        provider = GroqProvider()
        fallback = config.get("fallback_to_big", True)
        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=provider, fallback_to_big=fallback)
        _state["pipeline"] = pipeline
        logger.info("Pipeline ready (Groq provider configured, fallback_to_big=%s).", fallback)
    else:
        _state["pipeline"] = None
        logger.warning("GROQ_API_KEY not set — /chat and /v1/chat/completions will return 503.")

    _state["lynx"] = lynx
    _state["router"] = router
    _state["config"] = config
    yield
    _state.clear()


app = FastAPI(
    title="LYNX",
    version="0.1.0",
    description="Lightweight Neural Yield eXchange — intelligent LLM routing.",
    lifespan=lifespan,
)

# CORS — allow the local frontend and any origin during development.
# Restrict origins in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Serve the frontend from /static; root / redirects to the demo
_STATIC = _BASE / "static"
if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class ClassifyRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class ClassifyResponse(BaseModel):
    question: str
    prediction: str
    small_probability: float
    big_probability: float
    selected_model: str
    model_size: str
    routing_reason: str
    threshold: float


class OAIMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    system_prompt: str = "You are a helpful assistant."
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    history: list[OAIMessage] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class ChatResponse(BaseModel):
    question: str
    answer: str
    selected_model: str
    model_size: str
    routing_reason: str
    original_model: str
    original_model_size: str
    small_probability: float
    big_probability: float
    threshold: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    usage_is_estimated: bool
    estimated_cost: Optional[float]
    cost_status: str
    classifier_latency_ms: float
    provider_latency_ms: float
    total_latency_ms: float
    fallback_used: bool
    fallback_reason: Optional[str]
    # Legacy aliases
    prompt_tokens: int
    completion_tokens: int
    classifier_latency_seconds: float
    provider_latency_seconds: float
    total_latency_seconds: float


# OpenAI-compatible schemas
class OAIRequest(BaseModel):
    model: str = "lynx"
    messages: list[OAIMessage]
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


# ---------------------------------------------------------------------------
# Error handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    """Redirect root to the interactive demo."""
    index = _BASE / "static" / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "LYNX API. See /docs for API documentation."}


@app.get("/benchmark/results")
def benchmark_results():
    """Return saved benchmark results if available, else 404."""
    results_file = _BASE / "benchmark_results.json"
    if not results_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No benchmark results available. Run python run_benchmark.py first.",
        )
    with open(results_file, encoding="utf-8") as fh:
        return json.load(fh)


@app.get("/health")
def health():
    config = _state.get("config", {})
    return {
        "status": "ok",
        "model": config.get("name", "LYNX"),
        "version": config.get("version", "unknown"),
        "classifier": config.get("base_model", "unknown"),
        "threshold": config.get("threshold"),
        "provider_configured": _state.get("pipeline") is not None,
    }


@app.post("/classify", response_model=ClassifyResponse)
def classify(body: ClassifyRequest):
    """Run LYNX classifier and routing decision without calling an LLM."""
    lynx: LYNX = _state["lynx"]
    router: LYNXRouter = _state["router"]

    result = lynx.predict(body.question)
    decision = router.route(
        small_probability=result["small_probability"],
        big_probability=result["big_probability"],
    )
    return ClassifyResponse(
        question=result["question"],
        prediction=result["prediction"],
        small_probability=result["small_probability"],
        big_probability=result["big_probability"],
        selected_model=decision.selected_model,
        model_size=decision.model_size,
        routing_reason=decision.reason,
        threshold=decision.threshold,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    """Full pipeline: classify → route → call LLM → return answer."""
    pipeline: LYNXPipeline | None = _state.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider not configured. Set GROQ_API_KEY.",
        )

    req = PipelineRequest(
        question=body.question,
        system_prompt=body.system_prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        history=[
            {"role": m.role, "content": m.content}
            for m in body.history
            if m.role in ("user", "assistant")
        ],
    )
    resp = pipeline.run(req)

    if resp.error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=resp.error,
        )

    return ChatResponse(
        question=resp.question,
        answer=resp.answer,
        selected_model=resp.selected_model,
        model_size=resp.model_size,
        routing_reason=resp.routing_reason,
        original_model=resp.original_model,
        original_model_size=resp.original_model_size,
        small_probability=resp.small_probability,
        big_probability=resp.big_probability,
        threshold=resp.threshold,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        total_tokens=resp.total_tokens,
        usage_is_estimated=resp.usage_is_estimated,
        estimated_cost=resp.estimated_cost,
        cost_status=resp.cost_status,
        classifier_latency_ms=resp.classifier_latency_ms,
        provider_latency_ms=resp.provider_latency_ms,
        total_latency_ms=resp.total_latency_ms,
        fallback_used=resp.fallback_used,
        fallback_reason=resp.fallback_reason,
        # Legacy aliases
        prompt_tokens=resp.input_tokens,
        completion_tokens=resp.output_tokens,
        classifier_latency_seconds=resp.classifier_latency_seconds,
        provider_latency_seconds=resp.provider_latency_seconds,
        total_latency_seconds=resp.total_latency_seconds,
    )


@app.post("/v1/chat/completions")
def openai_chat(body: OAIRequest):
    """
    OpenAI-compatible chat completions endpoint.

    Accepts the standard OpenAI messages format and returns a response in the
    OpenAI ChatCompletion shape. LYNX routing metadata is included in the
    response under the 'lynx' key in each choice's message.

    Supported fields: model, messages, max_tokens, temperature.
    Not supported: stream, functions, tools, logprobs, n > 1.

    The 'model' field in the request is ignored — LYNX selects the model.
    The actual model used is reported in the response 'model' field.
    """
    pipeline: LYNXPipeline | None = _state.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider not configured. Set GROQ_API_KEY.",
        )

    # Extract the last user message as the question
    user_messages = [m for m in body.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one user message is required.",
        )
    question = user_messages[-1].content.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="User message content must not be blank.",
        )

    # Extract system prompt if present
    system_messages = [m for m in body.messages if m.role == "system"]
    system_prompt = system_messages[0].content if system_messages else "You are a helpful assistant."

    req = PipelineRequest(
        question=question,
        system_prompt=system_prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
    )
    resp = pipeline.run(req)

    if resp.error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=resp.error,
        )

    created_ts = int(time.time())
    completion_id = f"chatcmpl-lynx-{uuid.uuid4().hex[:12]}"

    usage = {
        "prompt_tokens": resp.input_tokens,
        "completion_tokens": resp.output_tokens,
        "total_tokens": resp.total_tokens,
    }

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": resp.selected_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": resp.answer,
                },
                "finish_reason": "stop",
                "lynx": {
                    "model_size": resp.model_size,
                    "routing_reason": resp.routing_reason,
                    "small_probability": resp.small_probability,
                    "big_probability": resp.big_probability,
                    "threshold": resp.threshold,
                    "fallback_used": resp.fallback_used,
                    "classifier_latency_ms": resp.classifier_latency_ms,
                },
            }
        ],
        "usage": usage,
    }
