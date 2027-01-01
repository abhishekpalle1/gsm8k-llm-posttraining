"""CPU-only tests for the FastAPI gateway; the vLLM upstream is an `httpx.MockTransport`."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.data.prepare_data import SYSTEM_PROMPT
from src.serving.gateway import GatewaySettings, create_app, parse_completion

MODEL = "qwen-gsm8k-test"
VALID = "<think>6 * 7 = 42</think>\n<answer>42</answer>"


def sse_body(pieces: list[str], usage: dict | None = None, finish_reason: str = "stop") -> bytes:
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}]
    chunks += [{"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in pieces]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
    if usage is not None:
        chunks.append({"choices": [], "usage": usage})
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


class FakeVLLM:
    def __init__(self, pieces=None, usage=True, status=200, models=(MODEL,), health=200):
        self.pieces = pieces if pieces is not None else ["<think>6 * 7 = 42</think>", "\n<answer>", "42</answer>"]
        self.usage = {"prompt_tokens": 50, "completion_tokens": 12} if usage else None
        self.status, self.models, self.health = status, models, health
        self.payloads: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(self.health)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": m} for m in self.models]})
        if request.url.path == "/v1/chat/completions":
            self.payloads.append(json.loads(request.content))
            if self.status != 200:
                return httpx.Response(self.status, text="boom")
            return httpx.Response(
                200, content=sse_body(self.pieces, self.usage), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)


def make_client(fake=None, enabled=True) -> TestClient:
    settings = GatewaySettings(enable_vllm=enabled, vllm_base_url="http://vllm.test", model_name=MODEL)
    transport = httpx.MockTransport(fake) if fake is not None else None
    return TestClient(create_app(settings, transport))


def metric_value(client: TestClient, line_prefix: str) -> float:
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(line_prefix + " "):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_VLLM", raising=False)
    assert GatewaySettings.from_env().enable_vllm is False
    monkeypatch.setenv("ENABLE_VLLM", "true")
    assert GatewaySettings.from_env().enable_vllm is True


def test_health_and_disabled_solve():
    with make_client(enabled=False) as client:
        assert client.get("/health").json() == {"status": "ok", "vllm_enabled": False}
        resp = client.post("/v1/solve", json={"question": "What is 6 * 7?"})
        assert resp.status_code == 503
        assert client.get("/ready").status_code == 503
        assert metric_value(client, 'gateway_errors_total{type="disabled"}') == 1.0


def test_solve_success_parses_answer_and_forwards_prompt():
    fake = FakeVLLM()
    with make_client(fake) as client:
        resp = client.post("/v1/solve", json={"question": "  What is 6 * 7?  "})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["answer"] == "42"
        assert body["reasoning"] == "6 * 7 = 42"
        assert body["format_valid"] is True
        assert body["completion"] == VALID
        assert body["usage"] == {"prompt_tokens": 50, "completion_tokens": 12}
        assert body["finish_reason"] == "stop"
        assert 0 <= body["timings"]["ttft_ms"] <= body["timings"]["latency_ms"]

        (payload,) = fake.payloads
        assert payload["model"] == MODEL
        assert payload["stream"] is True and payload["stream_options"] == {"include_usage": True}
        assert payload["temperature"] == 0.0
        assert payload["messages"] == [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What is 6 * 7?"},
        ]

        assert metric_value(client, 'gateway_requests_total{status="200"}') == 1.0
        assert metric_value(client, 'gateway_format_checks_total{valid="true"}') == 1.0
        assert metric_value(client, "gateway_completion_tokens_total") == 12.0
        assert metric_value(client, "gateway_request_latency_seconds_count") == 1.0


def test_invalid_format_is_reported_not_rejected():
    fake = FakeVLLM(pieces=["The answer is 42."])
    with make_client(fake) as client:
        body = client.post("/v1/solve", json={"question": "q", "max_tokens": 64}).json()
        assert body["format_valid"] is False
        assert body["answer"] is None
        assert fake.payloads[0]["max_tokens"] == 64
        assert metric_value(client, 'gateway_format_checks_total{valid="false"}') == 1.0


def test_missing_usage_stays_null():
    with make_client(FakeVLLM(usage=False)) as client:
        body = client.post("/v1/solve", json={"question": "q"}).json()
        assert body["usage"] == {"prompt_tokens": None, "completion_tokens": None}


def test_upstream_http_error_maps_to_502():
    with make_client(FakeVLLM(status=500)) as client:
        resp = client.post("/v1/solve", json={"question": "q"})
        assert resp.status_code == 502
        assert metric_value(client, 'gateway_errors_total{type="upstream_http"}') == 1.0


@pytest.mark.parametrize(
    ("exc", "status", "kind"),
    [(httpx.ConnectError("refused"), 502, "upstream_unavailable"), (httpx.ReadTimeout("slow"), 504, "timeout")],
)
def test_transport_errors(exc, status, kind):
    def handler(request):
        raise exc

    with make_client(handler) as client:
        assert client.post("/v1/solve", json={"question": "q"}).status_code == status
        assert metric_value(client, f'gateway_errors_total{{type="{kind}"}}') == 1.0


@pytest.mark.parametrize(
    ("fake", "status"),
    [
        (FakeVLLM(), 200),
        (FakeVLLM(models=("other-model",)), 503),
        (FakeVLLM(health=500), 503),
    ],
)
def test_ready_checks_upstream(fake, status):
    with make_client(fake) as client:
        assert client.get("/ready").status_code == status


def test_request_validation():
    with make_client(FakeVLLM()) as client:
        assert client.post("/v1/solve", json={"question": ""}).status_code == 422
        assert client.post("/v1/solve", json={"question": "q", "max_tokens": 0}).status_code == 422


def test_parse_completion_uses_strict_format():
    assert parse_completion(VALID)["format_valid"] is True
    bad = parse_completion("<answer>42</answer>")
    assert bad["format_valid"] is False and bad["answer"] == "42" and bad["reasoning"] is None
