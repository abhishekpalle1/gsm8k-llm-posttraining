"""Streaming client for OpenAI-compatible `/v1/chat/completions` endpoints (vLLM or `src.serving.hf_server`).

Shared by the gateway and the benchmark so both use the same request payload and the same client-side
measurement boundary: the clock starts right before the HTTP request is sent and stops when the stream ends.

* TTFT    - send -> first SSE chunk carrying non-empty `delta.content`.
* latency - send -> end of stream (`[DONE]` or connection close).
* chunk_times - arrival time of every non-empty content chunk (used for inter-token latency, ITL).
* Token counts come only from the server's `usage` block; when it is missing they stay `None`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# Greedy decoding, matching src/evaluation/generation.py at T=0.0. top_k/repetition_penalty are sent explicitly
# so vLLM does not fall back to the checkpoint's generation_config.json sampling defaults.
GREEDY_SAMPLING: dict[str, Any] = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}


def build_chat_payload(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    seed: int | None = 0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **GREEDY_SAMPLING,
    }
    if seed is not None:
        payload["seed"] = seed
    return payload


@dataclass
class StreamResult:
    text: str = ""
    ok: bool = False
    error: str | None = None
    status_code: int | None = None
    send_time: float | None = None
    first_token_time: float | None = None
    end_time: float | None = None
    chunk_times: list[float] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    @property
    def ttft_s(self) -> float | None:
        if self.send_time is None or self.first_token_time is None:
            return None
        return self.first_token_time - self.send_time

    @property
    def latency_s(self) -> float | None:
        if self.send_time is None or self.end_time is None:
            return None
        return self.end_time - self.send_time

    @property
    def tpot_s(self) -> float | None:
        """Average time per output token after the first: (latency - TTFT) / (completion_tokens - 1)."""
        if not self.ok or self.ttft_s is None or self.latency_s is None or not self.completion_tokens:
            return None
        if self.completion_tokens < 2:
            return None
        return (self.latency_s - self.ttft_s) / (self.completion_tokens - 1)

    @property
    def itl_s(self) -> list[float]:
        """Gaps between consecutive content chunks (per-token when the server streams one token per chunk)."""
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:], strict=False)]


async def stream_chat_completion(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    path: str = "/v1/chat/completions",
) -> StreamResult:
    """POST a streaming chat completion and time it. Never raises for HTTP/transport errors."""
    result = StreamResult()
    pieces: list[str] = []
    result.send_time = time.perf_counter()
    try:
        async with client.stream("POST", path, json=payload) as response:
            result.status_code = response.status_code
            if response.status_code != 200:
                body = (await response.aread()).decode("utf-8", errors="replace")
                result.error = f"upstream HTTP {response.status_code}: {body[:300]}"
                result.end_time = time.perf_counter()
                return result
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                now = time.perf_counter()
                chunk = json.loads(data)
                if "error" in chunk:
                    result.error = f"upstream stream error: {chunk['error']}"
                    break
                usage = chunk.get("usage")
                if usage:
                    result.prompt_tokens = usage.get("prompt_tokens")
                    result.completion_tokens = usage.get("completion_tokens")
                for choice in chunk.get("choices") or []:
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        if result.first_token_time is None:
                            result.first_token_time = now
                        result.chunk_times.append(now)
                        pieces.append(content)
                    if choice.get("finish_reason"):
                        result.finish_reason = choice["finish_reason"]
    except httpx.TimeoutException as exc:
        result.error = f"timeout: {type(exc).__name__}"
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    result.end_time = time.perf_counter()
    result.text = "".join(pieces)
    result.ok = result.error is None
    return result
