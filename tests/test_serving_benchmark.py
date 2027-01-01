"""CPU-only tests for the serving benchmark, the HF baseline server and the export guard rails (no GPU, no vLLM)."""

from __future__ import annotations

import json
import re

import httpx
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from src.serving import benchmark
from src.serving.benchmark import (
    bottleneck_notes,
    null_cell_metrics,
    parse_prometheus,
    percentile,
    plan_cells,
    select_slo,
    server_metrics_delta,
    summarize_cell,
)
from src.serving.export_merged import ExportError, validate_export_paths
from src.serving.hf_server import create_app as create_hf_app
from src.serving.openai_stream import StreamResult

MODEL = "qwen-gsm8k-test"
_Q_RE = re.compile(r"Q(\d+)")


def answer_pieces(question: str) -> list[str]:
    match = _Q_RE.search(question)
    value = match.group(1) if match else "0"
    return ["<think>", f"the value is {value}", "</think>\n", "<answer>", value, "</answer>"]


def fake_result(ttft=0.1, latency=1.1, tokens=11, chunks=None, ok=True, text="", finish="stop") -> StreamResult:
    r = StreamResult(text=text, ok=ok, send_time=0.0, finish_reason=finish, completion_tokens=tokens, prompt_tokens=5)
    r.first_token_time = ttft if ok else None
    r.end_time = latency
    r.chunk_times = chunks if chunks is not None else ([ttft + 0.1 * i for i in range(tokens or 0)] if ok else [])
    if not ok:
        r.error = "upstream HTTP 500: boom"
    return r


def all_leaves(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from all_leaves(value)
    else:
        yield obj


@pytest.fixture
def no_launch(monkeypatch):
    """Fail if the benchmark tries to start a server; hide nvidia-smi so results do not depend on the host."""

    def refuse(*args, **kwargs):
        raise AssertionError("servers must not be launched in this test")

    monkeypatch.setattr(benchmark.subprocess, "Popen", refuse)
    monkeypatch.setattr(benchmark, "gpu_info", lambda index: None)
    monkeypatch.setattr(benchmark, "gpu_memory_used_mib", lambda index: None)


# ----------------------------------------------------------------------------------------- statistics


def test_percentile_linear_interpolation():
    assert percentile([], 95) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_unmeasured_cell_is_null_not_zero():
    cell = null_cell_metrics()
    assert set(all_leaves(cell)) == {None}


def test_tpot_and_itl_definitions():
    r = fake_result(ttft=0.2, latency=2.2, tokens=11, chunks=[0.2, 0.3, 0.5, 0.6])
    assert r.ttft_s == pytest.approx(0.2)
    assert r.tpot_s == pytest.approx(0.2)  # (2.2 - 0.2) / (11 - 1)
    assert r.itl_s == pytest.approx([0.1, 0.2, 0.1])
    assert fake_result(tokens=1).tpot_s is None
    assert fake_result(tokens=None).tpot_s is None


def test_summarize_cell_counts_failures_and_costs():
    good = "<think>x</think><answer>7</answer>"
    results = [fake_result(text=good), fake_result(text="no tags 7"), fake_result(ok=False)]
    m = summarize_cell(results, ["7", "7", "7"], wall_s=2.0, gpu_hourly_usd=3.6)
    assert m["num_requests"] == 3 and m["num_success"] == 2 and m["failure_count"] == 1
    assert m["strict_em"] == pytest.approx(1 / 3)  # failures count as incorrect
    assert m["flexible_em"] == pytest.approx(2 / 3)
    assert m["output_tokens_total"] == 22
    assert m["output_tok_per_s"] == pytest.approx(11.0)
    assert m["requests_per_s"] == pytest.approx(1.0)
    assert m["tpot_ms"]["avg"] == pytest.approx(100.0)
    assert m["latency_ms"]["p95"] == pytest.approx(1100.0)
    assert m["cost"]["usd_per_1m_output_tokens"] == pytest.approx(0.001 / 11.0 * 1e6)
    assert m["cost"]["usd_per_1k_solves"] == pytest.approx(1.0)
    assert list(m["errors"].values()) == [1]


def test_summarize_cell_missing_usage_is_null():
    m = summarize_cell([fake_result(tokens=None, text="x")], ["1"], wall_s=1.0)
    assert m["output_tokens_total"] is None
    assert m["output_tok_per_s"] is None
    assert m["tpot_ms"]["avg"] is None
    assert m["cost"] == {"usd_per_1m_output_tokens": None, "usd_per_1k_solves": None}
    assert m["requests_per_s"] == pytest.approx(1.0)


def test_all_failures_have_no_accuracy_claims():
    m = summarize_cell([fake_result(ok=False)], ["1"], wall_s=1.0)
    assert m["failure_count"] == 1
    assert m["strict_em"] is None and m["output_tok_per_s"] is None and m["latency_ms"]["avg"] is None


# ----------------------------------------------------------------------------------------- server metrics

VLLM_METRICS = """\
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{{engine="0",model_name="m"}} {kv}
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{{engine="0",model_name="m"}} {waiting}
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{{engine="0",model_name="m"}} {queries}
# TYPE vllm:prefix_cache_hits counter
vllm:prefix_cache_hits_total{{engine="0",model_name="m"}} {hits}
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_bucket{{engine="0",model_name="m",le="+Inf"}} {count}
vllm:request_queue_time_seconds_count{{engine="0",model_name="m"}} {count}
vllm:request_queue_time_seconds_sum{{engine="0",model_name="m"}} {qsum}
"""


def test_server_metrics_delta_from_vllm_exposition():
    before = parse_prometheus(VLLM_METRICS.format(kv=0.1, waiting=0, queries=100, hits=10, count=4, qsum=0.4))
    during = [
        parse_prometheus(VLLM_METRICS.format(kv=kv, waiting=w, queries=0, hits=0, count=0, qsum=0))
        for kv, w in ((0.5, 3), (0.95, 7))
    ]
    after = parse_prometheus(VLLM_METRICS.format(kv=0.2, waiting=0, queries=500, hits=310, count=14, qsum=2.4))
    sm = server_metrics_delta(before, after, during)
    assert sm["prefix_cache_queries"] == 400 and sm["prefix_cache_hits"] == 300
    assert sm["prefix_cache_hit_rate"] == pytest.approx(0.75)
    assert sm["queue_time_mean_ms"] == pytest.approx(200.0)
    assert sm["kv_cache_usage_max"] == pytest.approx(0.95)
    assert sm["num_requests_waiting_max"] == 7
    assert sm["prefill_time_mean_ms"] is None  # not exported -> null, never 0
    assert sm["preemptions"] is None


def test_server_metrics_delta_without_scrapes_is_null():
    assert set(all_leaves(server_metrics_delta(None, None, []))) == {None}


# ----------------------------------------------------------------------------------------- planning / reporting


def test_plan_cells_dedupes_e1_into_e2_and_orders_servers():
    cells = plan_cells(["e1", "e2", "e3"], [1, 16, 32], 16)
    ids = [c.cell_id for c in cells]
    assert len(ids) == len(set(ids)) == 10
    assert ids[:3] == ["hf-load-c1", "hf-load-c16", "hf-load-c32"]
    assert {c.cell_id: c.experiments for c in cells}["vllm-load-c1"] == ("e1", "e2")
    assert [c.cell_id for c in cells if "e3" in c.experiments] == [
        "vllm-cold-c16",
        "vllm-warm-c16",
        "vllm_prefix-cold-c16",
        "vllm_prefix-warm-c16",
    ]
    assert [c.cell_id for c in plan_cells(["e1"], [1, 16, 32], 16)] == ["hf-load-c1", "vllm-load-c1"]


def _cell(cell_id, phase="load", p95=None, tput=None, failures=0, rps=None):
    c = {**null_cell_metrics(), "cell_id": cell_id, "phase": phase}
    c["latency_ms"] = {**c["latency_ms"], "p95": p95}
    c.update(output_tok_per_s=tput, requests_per_s=rps, failure_count=None if p95 is None else failures)
    return c


def test_select_slo_picks_highest_measured_throughput_within_target():
    cells = {
        "vllm-load-c1": _cell("vllm-load-c1", p95=900, tput=100, rps=1),
        "vllm-load-c16": _cell("vllm-load-c16", p95=1800, tput=900, rps=8),
        "vllm-load-c32": _cell("vllm-load-c32", p95=4000, tput=1500, rps=12),
        "hf-load-c32": _cell("hf-load-c32", p95=1000, tput=5000, failures=3),
        "vllm_prefix-warm-c16": _cell("vllm_prefix-warm-c16", phase="warm", p95=100, tput=9999),
        "hf-load-c16": _cell("hf-load-c16"),
    }
    slo = select_slo(cells, 2000)
    assert slo["best_cell"] == "vllm-load-c16"
    assert slo["meeting_slo"] == ["vllm-load-c1", "vllm-load-c16"]
    assert "failed" in slo["rejected"]["hf-load-c32"]
    assert "warm" in slo["rejected"]["vllm_prefix-warm-c16"]
    assert slo["rejected"]["hf-load-c16"] == "not measured"
    assert select_slo(cells, 50)["reason"] == "no measured cell met the SLO"
    assert select_slo({"hf-load-c16": cells["hf-load-c16"]}, 50)["reason"] == "no cells were measured"
    assert select_slo(cells, None)["best_cell"] is None


def test_bottleneck_notes_make_no_claims_without_measurements():
    cells = {c.cell_id: {**null_cell_metrics(), "phase": c.phase} for c in plan_cells(["e1", "e2", "e3"], [1, 32], 16)}
    notes = bottleneck_notes(cells, [1, 32], 16)
    assert len(notes) == 1 and notes[0].startswith("Insufficient measurements")


# ----------------------------------------------------------------------------------------- dry run


HEADER_KEYS = {"cell_id", "experiments", "server", "engine", "prefix_caching", "phase", "concurrency"}


def test_dry_run_writes_null_reports_without_launching(tmp_path, no_launch):
    argv = ["--dry-run", "--output-dir", str(tmp_path), "--run-id", "dry", "--data", str(tmp_path / "missing.jsonl")]
    run_dir = benchmark.main([*argv, "--target-p95-ms", "1000", "--gpu-hourly-usd", "2"])

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert config["dry_run"] is True and config["generation"]["temperature"] == 0.0
    assert config["servers"]["vllm"]["cmd"][-1] == "--no-enable-prefix-caching"
    assert config["servers"]["vllm_prefix"]["cmd"][-1] == "--enable-prefix-caching"
    assert len(metrics["cells"]) == 10
    for cell in metrics["cells"].values():
        measured = {k: v for k, v in cell.items() if k not in HEADER_KEYS}
        assert set(all_leaves(measured)) == {None}, cell["cell_id"]
    assert metrics["slo"]["best_cell"] is None
    assert "DRY RUN" in summary and "## E3" in summary

    with pytest.raises(SystemExit, match="already exists"):
        benchmark.main(argv)


def test_missing_checkpoint_refuses_real_run(tmp_path, no_launch):
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"prompt": [{"role": "user", "content": "Q1"}], "gold_answer": "1"}) + "\n")
    argv = ["--output-dir", str(tmp_path / "out"), "--data", str(data), "--model", str(tmp_path / "nope")]
    with pytest.raises(SystemExit, match="no weights found"):
        benchmark.main(argv)
    assert not (tmp_path / "out").exists()


# ----------------------------------------------------------------------------------------- end-to-end with fakes


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def generate(self, messages, max_tokens, emit, should_stop):
        self.calls += 1
        pieces = answer_pieces(messages[-1]["content"])[:max_tokens]
        for piece in pieces:
            if should_stop():
                break
            emit(piece)
        return {"prompt_tokens": 20, "completion_tokens": len(pieces), "finish_reason": "stop"}

    def versions(self):
        return {"engine": "fake", "transformers": "0", "torch": "0"}


def fake_vllm_app(prefix_caching: bool) -> FastAPI:
    """Minimal OpenAI-compatible stand-in that exports vLLM-style prefix-cache counters."""
    app = FastAPI()
    state = {"seen": set(), "queries": 0, "hits": 0}

    @app.get("/health")
    async def health():
        return {}

    @app.get("/version")
    async def version():
        return {"version": "fake-vllm"}

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": MODEL}]}

    @app.post("/reset_prefix_cache")
    async def reset():
        state["seen"].clear()
        return {}

    @app.get("/metrics")
    async def metrics():
        text = "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 0\n"
        if prefix_caching:
            text += (
                "# TYPE vllm:prefix_cache_queries counter\n"
                f"vllm:prefix_cache_queries_total {state['queries']}\n"
                "# TYPE vllm:prefix_cache_hits counter\n"
                f"vllm:prefix_cache_hits_total {state['hits']}\n"
            )
        return Response(text, media_type="text/plain")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        question = body["messages"][-1]["content"]
        if prefix_caching:
            state["queries"] += 1
            state["hits"] += question in state["seen"]
            state["seen"].add(question)
        pieces = answer_pieces(question)

        async def stream():
            for p in pieces:
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': p}}]})}\n\n"
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            usage = {"prompt_tokens": 20, "completion_tokens": len(pieces)}
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def test_end_to_end_against_fake_servers(tmp_path, monkeypatch, no_launch):
    data = tmp_path / "test.jsonl"
    rows = [{"prompt": [{"role": "user", "content": f"Q{i}: what is {i}?"}], "gold_answer": str(i)} for i in range(8)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    engine = FakeEngine()
    apps = {
        "http://hf.test": create_hf_app(engine, MODEL),
        "http://vllm.test": fake_vllm_app(prefix_caching=False),
        "http://vllm-prefix.test": fake_vllm_app(prefix_caching=True),
    }
    real_client = httpx.AsyncClient

    def routed_client(*args, base_url, **kwargs):
        return real_client(*args, base_url=base_url, transport=httpx.ASGITransport(app=apps[base_url]), **kwargs)

    monkeypatch.setattr(benchmark.httpx, "AsyncClient", routed_client)

    run_dir = benchmark.main(
        [
            "--output-dir", str(tmp_path / "reports"), "--run-id", "e2e", "--data", str(data), "--limit", "6",
            "--served-model-name", MODEL, "--model", str(tmp_path / "unused-model"),
            "--concurrency", "1,4", "--e3-concurrency", "2", "--warmup-requests", "2",
            "--hf-url", "http://hf.test", "--vllm-url", "http://vllm.test",
            "--vllm-prefix-url", "http://vllm-prefix.test",
            "--sample-interval-s", "0.01", "--target-p95-ms", "60000", "--gpu-hourly-usd", "1.0",
        ]
    )  # fmt: skip

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cells = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["cells"]
    assert config["dataset"]["rows_used"] == 6 and config["dataset"]["rows_sha256"]
    assert config["servers"]["hf"]["warmup"] == {"requests": 2, "failures": 0}
    assert config["servers"]["vllm_prefix"]["prefix_cache_reset_after_warmup"] is True
    assert config["servers"]["vllm"]["prefix_cache_reset_after_warmup"] is None
    assert config["servers"]["vllm_prefix"]["version"] == {"version": "fake-vllm"}
    # 2 warm-up + 2 load cells x 6 prompts; warm-up requests are excluded from the measured cells.
    assert engine.calls == 2 + 2 * 6

    for cell_id in ("hf-load-c1", "hf-load-c4", "vllm-load-c1", "vllm-load-c4"):
        c = cells[cell_id]
        assert c["num_requests"] == 6 and c["failure_count"] == 0, cell_id
        assert c["strict_em"] == 1.0 and c["format_compliance"] == 1.0, cell_id
        assert c["output_tokens_total"] == 36 and c["output_tok_per_s"] > 0, cell_id
        assert c["ttft_ms"]["avg"] <= c["latency_ms"]["avg"], cell_id
        assert c["tpot_ms"]["avg"] is not None and c["itl_ms"]["p50"] is not None, cell_id
        assert c["peak_gpu_memory_mib"] is None  # external server -> not sampled, never 0
        assert c["cost"]["usd_per_1k_solves"] is not None

    assert cells["hf-load-c4"]["server_metrics"]["queue_time_mean_ms"] is not None  # from hf_server histograms
    assert cells["vllm-warm-c2"]["server_metrics"]["prefix_cache_hit_rate"] is None  # caching off: not exported
    assert cells["vllm_prefix-cold-c2"]["server_metrics"]["prefix_cache_hit_rate"] == 0.0
    assert cells["vllm_prefix-warm-c2"]["server_metrics"]["prefix_cache_hit_rate"] == 1.0

    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "best measured cell" in summary and "warm" not in summary.split("best measured cell")[1].splitlines()[0]
    assert "Prefix cache hit rate (c=2):** cold 0.0% -> warm 100.0%" in summary


# ----------------------------------------------------------------------------------------- hf_server


def test_hf_server_openai_contract():
    with TestClient(create_hf_app(FakeEngine(), MODEL)) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == MODEL
        msgs = [{"role": "user", "content": "Q5"}]
        assert client.post("/v1/chat/completions", json={"model": "other", "messages": msgs}).status_code == 404
        hot = {"model": MODEL, "messages": msgs, "temperature": 0.7}
        assert client.post("/v1/chat/completions", json=hot).status_code == 400

        body = client.post("/v1/chat/completions", json={"model": MODEL, "messages": msgs}).json()
        assert body["choices"][0]["message"]["content"] == "".join(answer_pieces("Q5"))
        assert body["usage"] == {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26}

        streamed = client.post(
            "/v1/chat/completions",
            json={"model": MODEL, "messages": msgs, "stream": True, "stream_options": {"include_usage": True}},
        ).text
        events = [json.loads(line[6:]) for line in streamed.splitlines() if line.startswith("data: {")]
        assert (
            "".join(c["choices"][0]["delta"].get("content", "") for c in events if c["choices"])
            == body["choices"][0]["message"]["content"]
        )
        assert events[-1]["usage"]["completion_tokens"] == 6
        assert streamed.rstrip().endswith("data: [DONE]")
        assert "hf_request_queue_time_seconds_count 2.0" in client.get("/metrics").text


# ----------------------------------------------------------------------------------------- export guard rails


def _adapter(path):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    return str(path)


def test_export_refuses_to_overwrite_non_empty_output(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    adapter = _adapter(tmp_path / "adapter")
    out = tmp_path / "final"
    assert validate_export_paths(str(base), [adapter], out) == out.resolve()  # missing output is fine
    out.mkdir()
    assert validate_export_paths(str(base), [adapter], out) == out.resolve()  # empty output is fine
    (out / "model.safetensors").write_bytes(b"existing export")
    with pytest.raises(ExportError, match="--overwrite"):
        validate_export_paths(str(base), [adapter], out)
    assert validate_export_paths(str(base), [adapter], out, overwrite=True) == out.resolve()
    assert (out / "model.safetensors").read_bytes() == b"existing export"  # validation never deletes


def test_export_rejects_bad_inputs(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    adapter = _adapter(tmp_path / "adapter")
    with pytest.raises(ExportError, match="overlaps"):
        validate_export_paths(str(base), [adapter], base / "merged", overwrite=True)
    with pytest.raises(ExportError, match="overlaps"):
        validate_export_paths(str(base), [adapter], tmp_path, overwrite=True)
    with pytest.raises(ExportError, match="adapter_config.json"):
        validate_export_paths(str(base), [str(tmp_path)], tmp_path / "out")
    with pytest.raises(ExportError, match="does not exist"):
        validate_export_paths(str(tmp_path / "missing"), [adapter], tmp_path / "out")
    with pytest.raises(ExportError, match="at least one"):
        validate_export_paths(str(base), [], tmp_path / "out")
