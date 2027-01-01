"""Minimal OpenAI-compatible HF Transformers server: the engine-parity baseline for `src.serving.benchmark`.

    uv run --extra gateway python -m src.serving.hf_server \
        --model ./checkpoints/qwen-gsm8k-final-merged --served-model-name qwen-gsm8k --port 8100

Same wire format as `vllm serve` (`/v1/chat/completions` SSE with a `usage` chunk), so the benchmark measures
both engines across the same HTTP boundary. Deliberately *no batching*: requests are served one at a time
behind an asyncio lock, so under concurrency they queue (the behaviour continuous batching removes).
Greedy decoding only, with the evaluation harness settings (src/evaluation/generation.py, T=0.0).

Prometheus metrics at /metrics: `hf_request_queue_time_seconds` (time waiting for the lock),
`hf_request_prefill_time_seconds` (lock acquired -> first streamed text), `hf_request_decode_time_seconds`,
`hf_num_requests_waiting`, `hf_num_requests_running`. `completion_tokens` counts every generated id including
the terminating EOS token.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, Histogram, generate_latest

_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256)


class Engine(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        emit: Callable[[str], None],
        should_stop: Callable[[], bool],
    ) -> dict[str, Any]: ...

    def versions(self) -> dict[str, Any]: ...


class _IncrementalStreamer:
    """`generate(streamer=...)` sink: counts generated ids and emits one text delta per decodable token."""

    def __init__(self, tokenizer, emit: Callable[[str], None]) -> None:
        self.tokenizer, self.emit = tokenizer, emit
        self.token_ids: list[int] = []
        self._prompt_seen = False
        self._text = ""

    def put(self, value) -> None:
        ids = value.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if not self._prompt_seen:
            self._prompt_seen = True
            return
        for tok in ids:
            self.token_ids.append(int(tok))
            text = self.tokenizer.decode(self.token_ids, skip_special_tokens=True)
            if text.endswith("\ufffd"):
                continue
            delta = text[len(self._text) :]
            if delta:
                self._text = text
                self.emit(delta)

    def end(self) -> None:
        pass


class HFEngine:
    def __init__(self, model_path: str, dtype: str = "bfloat16", device: str = "auto") -> None:
        from src.utils.runtime import configure_mps_env

        configure_mps_env()
        from src.evaluation.generation import eos_token_ids, load_model_and_tokenizer
        from src.utils.runtime import resolve_device, resolve_dtype

        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype)
        self.model, self.tokenizer = load_model_and_tokenizer(model_path, dtype=self.dtype, device=self.device)
        self.eos_ids = eos_token_ids(self.model, self.tokenizer)

    def generate(self, messages, max_tokens, emit, should_stop) -> dict[str, Any]:
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        class _Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), should_stop(), dtype=torch.bool, device=input_ids.device)

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        config = GenerationConfig(
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            repetition_penalty=1.0,
            eos_token_id=self.eos_ids,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        streamer = _IncrementalStreamer(self.tokenizer, emit)
        with torch.inference_mode():
            self.model.generate(
                **enc,
                generation_config=config,
                streamer=streamer,
                stopping_criteria=StoppingCriteriaList([_Cancel()]),
            )
        last = streamer.token_ids[-1] if streamer.token_ids else None
        return {
            "prompt_tokens": int(enc["input_ids"].shape[1]),
            "completion_tokens": len(streamer.token_ids),
            "finish_reason": "stop" if last in set(self.eos_ids) else "length",
        }

    def versions(self) -> dict[str, Any]:
        import torch
        import transformers

        return {
            "engine": "hf-transformers",
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
        }


def _sse(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def create_app(engine: Engine, served_model_name: str, default_max_tokens: int = 512) -> FastAPI:
    app = FastAPI(title="hf-transformers-baseline", version="0.1.0")
    registry = CollectorRegistry()
    queue_time = Histogram(
        "hf_request_queue_time_seconds", "Time waiting for the engine lock.", buckets=_BUCKETS, registry=registry
    )
    prefill_time = Histogram(
        "hf_request_prefill_time_seconds", "Lock acquired -> first streamed text.", buckets=_BUCKETS, registry=registry
    )
    decode_time = Histogram(
        "hf_request_decode_time_seconds", "First streamed text -> generation end.", buckets=_BUCKETS, registry=registry
    )
    waiting = Gauge("hf_num_requests_waiting", "Requests waiting for the engine lock.", registry=registry)
    running = Gauge("hf_num_requests_running", "Requests currently generating.", registry=registry)
    lock = asyncio.Lock()

    async def run_generation(messages, max_tokens, arrival) -> AsyncIterator[tuple[str, Any]]:
        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        waiting.inc()
        try:
            await lock.acquire()
        finally:
            waiting.dec()
        started = time.perf_counter()
        queue_time.observe(started - arrival)
        running.inc()

        def post(kind: str, value: Any) -> None:
            loop.call_soon_threadsafe(events.put_nowait, (kind, value))

        def worker() -> None:
            try:
                post("done", engine.generate(messages, max_tokens, lambda text: post("delta", text), stop.is_set))
            except Exception as exc:
                post("error", f"{type(exc).__name__}: {exc}")

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        first = None
        try:
            while True:
                kind, value = await events.get()
                if kind == "delta" and first is None:
                    first = time.perf_counter()
                    prefill_time.observe(first - started)
                yield kind, value
                if kind != "delta":
                    break
            if first is not None:
                decode_time.observe(time.perf_counter() - first)
        finally:
            stop.set()
            await asyncio.to_thread(thread.join)
            running.dec()
            lock.release()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    async def version() -> dict[str, Any]:
        return engine.versions()

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": served_model_name, "object": "model", "owned_by": "hf"}]}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        arrival = time.perf_counter()
        body = await request.json()
        if body.get("model") not in (None, served_model_name):
            return JSONResponse({"error": {"message": f"model {body.get('model')!r} not found"}}, status_code=404)
        if float(body.get("temperature") or 0.0) > 0.0:
            return JSONResponse(
                {"error": {"message": "hf_server only supports greedy (temperature=0)"}}, status_code=400
            )
        messages = body["messages"]
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or default_max_tokens)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        base = {"id": cid, "created": created, "model": served_model_name}

        if not body.get("stream"):
            pieces, result, error = [], None, None
            async for kind, value in run_generation(messages, max_tokens, arrival):
                if kind == "delta":
                    pieces.append(value)
                elif kind == "done":
                    result = value
                else:
                    error = value
            if error:
                return JSONResponse({"error": {"message": error}}, status_code=500)
            return {
                **base,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(pieces)},
                        "finish_reason": result["finish_reason"],
                    }
                ],
                "usage": _usage(result),
            }

        async def stream() -> AsyncIterator[str]:
            chunk = {**base, "object": "chat.completion.chunk"}
            yield _sse(
                {
                    **chunk,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
            )
            async for kind, value in run_generation(messages, max_tokens, arrival):
                if kind == "delta":
                    yield _sse({**chunk, "choices": [{"index": 0, "delta": {"content": value}, "finish_reason": None}]})
                elif kind == "done":
                    yield _sse(
                        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": value["finish_reason"]}]}
                    )
                    if include_usage:
                        yield _sse({**chunk, "choices": [], "usage": _usage(value)})
                else:
                    yield _sse({"error": {"message": value}})
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def _usage(result: dict[str, Any]) -> dict[str, int]:
    return {
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Merged checkpoint directory (or HF id).")
    p.add_argument("--served-model-name", default="qwen-gsm8k")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--dtype", default="bfloat16", choices=["auto", "float32", "float16", "bfloat16"])
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--max-new-tokens", type=int, default=512, help="Default when a request has no max_tokens.")
    args = p.parse_args(argv)

    import uvicorn

    engine = HFEngine(args.model, dtype=args.dtype, device=args.device)
    uvicorn.run(
        create_app(engine, args.served_model_name, args.max_new_tokens),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
