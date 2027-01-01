"""FastAPI gateway in front of an OpenAI-compatible vLLM server.

    ENABLE_VLLM=true VLLM_BASE_URL=http://localhost:8000 MODEL_NAME=qwen-gsm8k \
        uv run uvicorn src.serving.gateway:app --host 0.0.0.0 --port 8080

Environment:
    ENABLE_VLLM         explicit opt-in; default "false" -> /v1/solve returns 503 and /ready is not ready
    VLLM_BASE_URL       upstream base URL (default http://localhost:8000)
    MODEL_NAME          served model name passed to vLLM (`--served-model-name`)
    MAX_NEW_TOKENS      default completion budget (512, same as the evaluation harness)
    REQUEST_TIMEOUT_S   upstream timeout in seconds (default 120)

Endpoints: POST /v1/solve, GET /health (liveness), GET /ready (upstream readiness), GET /metrics (Prometheus).
"""

from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.data.prepare_data import build_prompt
from src.evaluation.answer_extractor import extract_strict_answer
from src.rewards.format_reward import FORMAT_REWARD, completion_to_text, format_reward
from src.serving.openai_stream import build_chat_payload, stream_chat_completion

_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>")
_TRUTHY = {"1", "true", "yes", "on"}
_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)


def _env_flag(name: str, default: str = "false") -> bool:
    return os.environ.get(name, default).strip().lower() in _TRUTHY


@dataclass(frozen=True)
class GatewaySettings:
    enable_vllm: bool = False
    vllm_base_url: str = "http://localhost:8000"
    model_name: str = "qwen-gsm8k"
    max_new_tokens: int = 512
    request_timeout_s: float = 120.0

    @classmethod
    def from_env(cls) -> GatewaySettings:
        return cls(
            enable_vllm=_env_flag("ENABLE_VLLM"),
            vllm_base_url=os.environ.get("VLLM_BASE_URL", cls.vllm_base_url).rstrip("/"),
            model_name=os.environ.get("MODEL_NAME", cls.model_name),
            max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", cls.max_new_tokens)),
            request_timeout_s=float(os.environ.get("REQUEST_TIMEOUT_S", cls.request_timeout_s)),
        )


@dataclass
class GatewayMetrics:
    registry: CollectorRegistry = field(default_factory=CollectorRegistry)

    def __post_init__(self) -> None:
        r = self.registry
        self.requests = Counter("gateway_requests", "Solve requests by outcome.", ["status"], registry=r)
        self.latency = Histogram(
            "gateway_request_latency_seconds", "Upstream end-to-end latency.", buckets=_LATENCY_BUCKETS, registry=r
        )
        self.ttft = Histogram(
            "gateway_ttft_seconds", "Upstream streaming time to first token.", buckets=_LATENCY_BUCKETS, registry=r
        )
        self.prompt_tokens = Counter("gateway_prompt_tokens", "Prompt tokens reported by upstream.", registry=r)
        self.completion_tokens = Counter(
            "gateway_completion_tokens", "Completion tokens reported by upstream.", registry=r
        )
        self.format = Counter(
            "gateway_format_checks", "Completions checked by the <think>/<answer> format reward.", ["valid"], registry=r
        )
        self.errors = Counter("gateway_errors", "Failed solve requests by error type.", ["type"], registry=r)


class SolveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)


def parse_completion(text: str) -> dict[str, Any]:
    """Split `<think>...</think><answer>...</answer>`; format validity comes from `src.rewards.format_reward`."""
    text = completion_to_text(text)
    think = _THINK_RE.search(text)
    answer = extract_strict_answer(text)
    return {
        "answer": answer or None,
        "reasoning": think.group(1).strip() if think else None,
        "format_valid": format_reward([text])[0] == FORMAT_REWARD,
    }


def _ms(seconds: float | None) -> float | None:
    return round(seconds * 1000.0, 3) if seconds is not None else None


def create_app(settings: GatewaySettings | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or GatewaySettings.from_env()
    metrics = GatewayMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = httpx.AsyncClient(
            base_url=settings.vllm_base_url, timeout=settings.request_timeout_s, transport=transport
        )
        try:
            yield
        finally:
            await app.state.http.aclose()

    app = FastAPI(title="gsm8k-solver-gateway", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = metrics

    def _fail(status: int, kind: str, detail: str) -> HTTPException:
        metrics.requests.labels(status=str(status)).inc()
        metrics.errors.labels(type=kind).inc()
        return HTTPException(status_code=status, detail=detail)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "vllm_enabled": settings.enable_vllm}

    @app.get("/ready")
    async def ready(response: Response) -> dict[str, Any]:
        if not settings.enable_vllm:
            response.status_code = 503
            return {"ready": False, "reason": "vLLM backend disabled (set ENABLE_VLLM=true)"}
        client: httpx.AsyncClient = app.state.http
        try:
            health_resp = await client.get("/health", timeout=5.0)
            models_resp = await client.get("/v1/models", timeout=5.0)
        except httpx.HTTPError as exc:
            response.status_code = 503
            return {"ready": False, "reason": f"upstream unreachable: {type(exc).__name__}"}
        if health_resp.status_code != 200 or models_resp.status_code != 200:
            response.status_code = 503
            return {
                "ready": False,
                "reason": f"upstream health={health_resp.status_code} models={models_resp.status_code}",
            }
        served = [m.get("id") for m in models_resp.json().get("data", [])]
        if settings.model_name not in served:
            response.status_code = 503
            return {"ready": False, "reason": f"model {settings.model_name!r} not served (got {served})"}
        return {"ready": True, "model": settings.model_name}

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/solve")
    async def solve(request: SolveRequest) -> dict[str, Any]:
        if not settings.enable_vllm:
            raise _fail(503, "disabled", "vLLM backend disabled (set ENABLE_VLLM=true)")
        payload = build_chat_payload(
            settings.model_name, build_prompt(request.question), request.max_tokens or settings.max_new_tokens
        )
        result = await stream_chat_completion(app.state.http, payload)
        if not result.ok:
            if result.status_code not in (None, 200):
                raise _fail(502, "upstream_http", result.error or "upstream error")
            if (result.error or "").startswith("timeout"):
                raise _fail(504, "timeout", result.error)
            raise _fail(502, "upstream_unavailable", result.error or "upstream error")

        parsed = parse_completion(result.text)
        metrics.requests.labels(status="200").inc()
        metrics.format.labels(valid=str(parsed["format_valid"]).lower()).inc()
        if result.latency_s is not None:
            metrics.latency.observe(result.latency_s)
        if result.ttft_s is not None:
            metrics.ttft.observe(result.ttft_s)
        if result.prompt_tokens is not None:
            metrics.prompt_tokens.inc(result.prompt_tokens)
        if result.completion_tokens is not None:
            metrics.completion_tokens.inc(result.completion_tokens)
        return {
            **parsed,
            "completion": result.text,
            "model": settings.model_name,
            "finish_reason": result.finish_reason,
            "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
            "timings": {"ttft_ms": _ms(result.ttft_s), "latency_ms": _ms(result.latency_s)},
        }

    return app


app = create_app()
