"""Serving benchmark: three experiments on one merged checkpoint and one GPU.

    # GPU-free plan check (no servers, no requests; every metric is null)
    uv run --extra gateway python -m src.serving.benchmark --dry-run --model ./checkpoints/qwen-gsm8k-final-merged

    # Real run on a single Linux CUDA GPU (servers are launched one at a time, then stopped)
    uv run --extra gateway python -m src.serving.benchmark --model ./checkpoints/qwen-gsm8k-final-merged \
        --limit 256 --target-p95-ms 8000 --gpu-hourly-usd 1.10 --vllm-cmd "$HOME/.venvs/vllm/bin/vllm serve"

Experiments (cells are de-duplicated, e.g. E1 reuses the E2 c=1 cells):
    E1 engine parity       HF Transformers (`src.serving.hf_server`) vs vLLM, both bfloat16, concurrency 1
    E2 continuous batching HF vs vLLM at concurrency 1, 16, 32 (closed loop: N workers, one request in flight each)
    E3 prefix caching      vLLM --no-enable-prefix-caching vs --enable-prefix-caching, cold pass then warm pass
                           (same prompts again) at --e3-concurrency; the cache is reset after warm-up when the
                           server allows it (VLLM_SERVER_DEV_MODE=1 -> POST /reset_prefix_cache)

Both engines are measured identically: same prompts (`build_prompt`), same greedy settings, same streaming HTTP
client (`src.serving.openai_stream`) and the same client-side clock. Warm-up requests use synthetic questions
outside the dataset and are excluded. Writes reports/serving/<run_id>/{config.json,metrics.json,summary.md}
(+ logs/ for launched servers). Metrics that were not measured are `null`, never 0.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from statistics import mean
from typing import Any

import httpx

from src.data.prepare_data import SYSTEM_PROMPT, build_prompt
from src.evaluation.metrics import aggregate_greedy, score_completion
from src.serving.export_merged import (
    HUB_ID_RE,
    MANIFEST_NAME,
    TOKENIZER_PATTERNS,
    WEIGHT_PATTERNS,
    fingerprint_dir,
)
from src.serving.openai_stream import GREEDY_SAMPLING, StreamResult, build_chat_payload, stream_chat_completion
from src.utils.io import read_jsonl, write_json

EXPERIMENTS = ("e1", "e2", "e3")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONCURRENCY = (1, 16, 32)
SERVER_ORDER = ("hf", "vllm", "vllm_prefix")
SERVER_LABELS = {
    "hf": "HF Transformers",
    "vllm": "vLLM (prefix caching off)",
    "vllm_prefix": "vLLM (prefix caching on)",
}
SLO_PHASES = ("load", "cold")  # warm-cache passes replay identical prompts, so they are not SLO candidates
KV_PRESSURE_THRESHOLD = 0.9
WARMUP_QUESTIONS = (
    "A baker makes 3 trays of 12 rolls and sells 20 rolls. How many rolls are left?",
    "Tom has 5 boxes with 8 pencils each. He gives away 9 pencils. How many pencils does he keep?",
    "A bus carries 42 people. At the first stop 15 get off and 7 get on. How many people are on the bus?",
    "Sara reads 14 pages a day for 6 days. How many pages does she read in total?",
)

# Candidate Prometheus names: current vLLM V1, legacy vLLM, then src.serving.hf_server.
METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "num_waiting": ("vllm:num_requests_waiting", "hf_num_requests_waiting"),
    "num_running": ("vllm:num_requests_running", "hf_num_requests_running"),
    "prefix_queries": ("vllm:prefix_cache_queries", "vllm:gpu_prefix_cache_queries"),
    "prefix_hits": ("vllm:prefix_cache_hits", "vllm:gpu_prefix_cache_hits"),
    "preemptions": ("vllm:num_preemptions",),
    "queue_time": ("vllm:request_queue_time_seconds", "hf_request_queue_time_seconds"),
    "prefill_time": ("vllm:request_prefill_time_seconds", "hf_request_prefill_time_seconds"),
    "decode_time": ("vllm:request_decode_time_seconds", "hf_request_decode_time_seconds"),
}


# --------------------------------------------------------------------------------------------- planning


@dataclass(frozen=True)
class Cell:
    cell_id: str
    server: str
    phase: str  # load | cold | warm
    concurrency: int
    experiments: tuple[str, ...]


def plan_cells(experiments: list[str], concurrencies: list[int], e3_concurrency: int) -> list[Cell]:
    cells: dict[str, Cell] = {}

    def add(server: str, phase: str, concurrency: int, experiment: str) -> None:
        cell_id = f"{server}-{phase}-c{concurrency}"
        previous = cells[cell_id].experiments if cell_id in cells else ()
        cells[cell_id] = Cell(cell_id, server, phase, concurrency, tuple(dict.fromkeys((*previous, experiment))))

    if "e1" in experiments:
        for server in ("hf", "vllm"):
            add(server, "load", 1, "e1")
    if "e2" in experiments:
        for server in ("hf", "vllm"):
            for c in concurrencies:
                add(server, "load", c, "e2")
    if "e3" in experiments:
        for server in ("vllm", "vllm_prefix"):
            for phase in ("cold", "warm"):
                add(server, phase, e3_concurrency, "e3")
    return sorted(cells.values(), key=lambda c: SERVER_ORDER.index(c.server))


def plan_servers(args: argparse.Namespace, cells: list[Cell]) -> dict[str, dict[str, Any]]:
    needed = [s for s in SERVER_ORDER if any(c.server == s for c in cells)]
    vllm_common = [
        *shlex.split(args.vllm_cmd),
        args.model,
        "--served-model-name", args.served_model_name,
        "--host", "127.0.0.1",
        "--dtype", args.dtype,
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--seed", str(args.seed),
        "--generation-config", "vllm",
    ]  # fmt: skip
    if args.max_num_seqs:
        vllm_common += ["--max-num-seqs", str(args.max_num_seqs)]
    if args.max_num_batched_tokens:
        vllm_common += ["--max-num-batched-tokens", str(args.max_num_batched_tokens)]
    vllm_common += shlex.split(args.vllm_extra_args)
    specs = {
        "hf": {
            "url": args.hf_url,
            "port": args.hf_port,
            "cmd": [
                sys.executable,
                "-m",
                "src.serving.hf_server",
                "--model",
                args.model,
                "--served-model-name",
                args.served_model_name,
                "--host",
                "127.0.0.1",
                "--port",
                str(args.hf_port),
                "--dtype",
                args.dtype,
                "--device",
                args.hf_device,
                "--max-new-tokens",
                str(args.max_new_tokens),
            ],  # fmt: skip
            "env": {},
            "prefix_caching": None,
        },
        "vllm": {
            "url": args.vllm_url,
            "port": args.vllm_port,
            "cmd": [*vllm_common, "--port", str(args.vllm_port), "--no-enable-prefix-caching"],
            "env": {"VLLM_SERVER_DEV_MODE": "1"},
            "prefix_caching": False,
        },
        "vllm_prefix": {
            "url": args.vllm_prefix_url,
            "port": args.vllm_prefix_port,
            "cmd": [*vllm_common, "--port", str(args.vllm_prefix_port), "--enable-prefix-caching"],
            "env": {"VLLM_SERVER_DEV_MODE": "1"},
            "prefix_caching": True,
        },
    }
    servers = {}
    for name in needed:
        spec = specs[name]
        managed = spec["url"] is None
        servers[name] = {
            "label": SERVER_LABELS[name],
            "managed": managed,
            "base_url": (spec["url"] or f"http://127.0.0.1:{spec['port']}").rstrip("/"),
            "cmd": spec["cmd"] if managed else None,
            "env": spec["env"] if managed else {},
            "prefix_caching": spec["prefix_caching"],
        }
    return servers


# --------------------------------------------------------------------------------------------- statistics


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default method); `None` for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000.0


def _dist_ms(seconds: list[float], qs: tuple[int, ...] = (50, 95, 99)) -> dict[str, float | None]:
    out: dict[str, float | None] = {"avg": _ms(mean(seconds)) if seconds else None}
    for q in qs:
        out[f"p{q}"] = _ms(percentile(seconds, q))
    return out


def cost_metrics(
    output_tok_per_s: float | None, requests_per_s: float | None, gpu_hourly_usd: float | None
) -> dict[str, float | None]:
    if gpu_hourly_usd is None:
        return {"usd_per_1m_output_tokens": None, "usd_per_1k_solves": None}
    usd_per_s = gpu_hourly_usd / 3600.0
    return {
        "usd_per_1m_output_tokens": usd_per_s / output_tok_per_s * 1e6 if output_tok_per_s else None,
        "usd_per_1k_solves": usd_per_s / requests_per_s * 1e3 if requests_per_s else None,
    }


def summarize_cell(
    results: list[StreamResult], golds: list[str], wall_s: float | None, gpu_hourly_usd: float | None = None
) -> dict[str, Any]:
    """Client-side metrics for one cell. Accuracy counts failed requests as incorrect (denominator = all prompts)."""
    ok = [r for r in results if r.ok]
    measured = bool(results)
    errors: dict[str, int] = {}
    for r in results:
        if not r.ok:
            key = (r.error or "unknown")[:120]
            errors[key] = errors.get(key, 0) + 1

    accuracy: dict[str, float | None] = {"strict_em": None, "flexible_em": None, "format_compliance": None}
    if ok:
        scored = [
            score_completion(
                r.text if r.ok else "", gold, r.completion_tokens or 0, clipped=r.finish_reason == "length"
            )
            for r, gold in zip(results, golds, strict=True)
        ]
        greedy = aggregate_greedy(scored)
        accuracy = {
            "strict_em": greedy["greedy_em_strict"],
            "flexible_em": greedy["greedy_em"],
            "format_compliance": greedy["format_compliance"],
        }

    token_counts = [r.completion_tokens for r in ok if r.completion_tokens is not None]
    tokens_known = bool(ok) and len(token_counts) == len(ok)
    total_out = sum(token_counts) if tokens_known else None
    chunks = sum(len(r.chunk_times) for r in ok)
    has_wall = wall_s is not None and wall_s > 0
    output_tok_per_s = total_out / wall_s if total_out is not None and has_wall else None
    requests_per_s = len(ok) / wall_s if ok and has_wall else None
    return {
        "num_requests": len(results) if measured else None,
        "num_success": len(ok) if measured else None,
        "failure_count": len(results) - len(ok) if measured else None,
        "errors": errors if measured else None,
        **accuracy,
        "latency_ms": _dist_ms([r.latency_s for r in ok if r.latency_s is not None]),
        "ttft_ms": _dist_ms([r.ttft_s for r in ok if r.ttft_s is not None]),
        "tpot_ms": _dist_ms([r.tpot_s for r in ok if r.tpot_s is not None]),
        "itl_ms": _dist_ms([gap for r in ok for gap in r.itl_s]),
        "output_tokens_total": total_out,
        "mean_output_tokens": total_out / len(ok) if total_out is not None else None,
        "tokens_per_chunk": total_out / chunks if total_out is not None and chunks else None,
        "output_tok_per_s": output_tok_per_s,
        "requests_per_s": requests_per_s,
        "wall_time_s": wall_s if measured else None,
        "cost": cost_metrics(output_tok_per_s, requests_per_s, gpu_hourly_usd),
    }


# --------------------------------------------------------------------------------------------- server metrics


def parse_prometheus(text: str) -> dict[str, float]:
    """Flatten an exposition to {sample_name: value}; counters/histograms are summed over labels, gauges maxed."""
    from prometheus_client.parser import text_string_to_metric_families

    flat: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name.endswith(("_bucket", "_created")):
                continue
            if family.type == "gauge":
                flat[sample.name] = max(flat.get(sample.name, float("-inf")), sample.value)
            else:
                flat[sample.name] = flat.get(sample.name, 0.0) + sample.value
    return flat


def _lookup(sample: dict[str, float] | None, key: str, suffixes: tuple[str, ...]) -> float | None:
    if sample is None:
        return None
    for name in METRIC_NAMES[key]:
        for suffix in suffixes:
            if name + suffix in sample:
                return sample[name + suffix]
    return None


def server_metrics_delta(
    before: dict[str, float] | None, after: dict[str, float] | None, gauge_samples: list[dict[str, float]]
) -> dict[str, Any]:
    def counter_delta(key: str) -> float | None:
        a, b = _lookup(after, key, ("_total", "")), _lookup(before, key, ("_total", ""))
        return None if a is None or b is None else a - b

    def hist_mean_ms(key: str) -> float | None:
        s1, c1 = _lookup(after, key, ("_sum",)), _lookup(after, key, ("_count",))
        s0, c0 = _lookup(before, key, ("_sum",)), _lookup(before, key, ("_count",))
        if None in (s1, c1, s0, c0) or c1 - c0 <= 0:
            return None
        return (s1 - s0) / (c1 - c0) * 1000.0

    def gauge_stats(key: str) -> list[float]:
        return [v for v in (_lookup(s, key, ("",)) for s in gauge_samples) if v is not None]

    queries, hits = counter_delta("prefix_queries"), counter_delta("prefix_hits")
    kv, waiting, running = gauge_stats("kv_cache_usage"), gauge_stats("num_waiting"), gauge_stats("num_running")
    return {
        "kv_cache_usage_max": max(kv) if kv else None,
        "kv_cache_usage_mean": mean(kv) if kv else None,
        "num_requests_waiting_max": max(waiting) if waiting else None,
        "num_requests_running_max": max(running) if running else None,
        "queue_time_mean_ms": hist_mean_ms("queue_time"),
        "prefill_time_mean_ms": hist_mean_ms("prefill_time"),
        "decode_time_mean_ms": hist_mean_ms("decode_time"),
        "prefix_cache_queries": queries,
        "prefix_cache_hits": hits,
        "prefix_cache_hit_rate": hits / queries if queries and hits is not None else None,
        "preemptions": counter_delta("preemptions"),
        "gauge_samples": len(gauge_samples) if (before or after or gauge_samples) else None,
    }


# --------------------------------------------------------------------------------------------- environment


def _run_quiet(cmd: list[str], timeout: float = 10.0) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def gpu_info(index: int) -> dict[str, Any] | None:
    out = _run_quiet(
        ["nvidia-smi", f"--id={index}", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    if not out:
        return None
    name, memory, driver = (part.strip() for part in out.splitlines()[0].split(","))
    return {"index": index, "name": name, "memory_total": memory, "driver_version": driver}


def gpu_memory_used_mib(index: int) -> float | None:
    out = _run_quiet(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=5.0
    )
    try:
        return float(out.splitlines()[0]) if out else None
    except ValueError:
        return None


def _package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def describe_model(model: str) -> dict[str, Any]:
    path = Path(model)
    if not path.is_dir():
        if HUB_ID_RE.match(model):
            return {
                "source": "hub",
                "id": model,
                "revision": None,
                "warning": "not a local directory; treated as an unpinned hub id - prefer a local export",
            }
        return {"source": "local", "path": model, "exists": False, "weights": None, "tokenizer": None}
    info: dict[str, Any] = {"source": "local", "path": str(path), "weights": fingerprint_dir(path, WEIGHT_PATTERNS)}
    info["tokenizer"] = fingerprint_dir(path, TOKENIZER_PATTERNS)
    for name, key in (("config.json", "config"), (MANIFEST_NAME, "export_manifest")):
        if (path / name).is_file():
            data = json.loads((path / name).read_text(encoding="utf-8"))
            if key == "config":
                data = {
                    k: data.get(k)
                    for k in (
                        "architectures",
                        "dtype",
                        "torch_dtype",
                        "transformers_version",
                        "_name_or_path",
                        "max_position_embeddings",
                    )
                }
            info[key] = data
    return info


def load_questions(path: str, limit: int | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_path = Path(path)
    if not data_path.is_file():
        return [], {"path": path, "exists": False}
    rows = read_jsonl(data_path, limit=limit)
    items = []
    for row in rows:
        question = next(m["content"] for m in row["prompt"] if m["role"] == "user")
        items.append({"question": question, "gold": str(row["gold_answer"])})
    canonical = json.dumps([[it["question"], it["gold"]] for it in items], ensure_ascii=False).encode()
    fingerprint = {
        "path": path,
        "exists": True,
        "file_sha256": _sha256_bytes(data_path.read_bytes()),
        "rows_used": len(items),
        "limit": limit,
        "rows_sha256": _sha256_bytes(canonical),
    }
    return items, fingerprint


# --------------------------------------------------------------------------------------------- execution


class ManagedServer:
    """Launches one inference server, waits for /health, and stops it (whole process group on POSIX)."""

    def __init__(self, name: str, spec: dict[str, Any], log_path: Path, startup_timeout_s: float) -> None:
        self.name, self.spec, self.log_path, self.startup_timeout_s = name, spec, log_path, startup_timeout_s
        self.proc: subprocess.Popen | None = None
        self._log = None

    async def start(self, client: httpx.AsyncClient) -> None:
        if self.spec["managed"]:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "w", encoding="utf-8")  # noqa: SIM115 - closed in stop()
            self.proc = subprocess.Popen(
                self.spec["cmd"],
                stdout=self._log,
                stderr=subprocess.STDOUT,
                env={**os.environ, **self.spec["env"]},
                cwd=REPO_ROOT,
                start_new_session=os.name != "nt",
            )
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                if (await client.get("/health", timeout=5.0)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2.0)
        raise TimeoutError(f"{self.name} not healthy after {self.startup_timeout_s:.0f}s; see {self.log_path}")

    def stop(self) -> None:
        try:
            self._terminate()
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None

    def _terminate(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if os.name != "nt":
            os.killpg(self.proc.pid, signal.SIGTERM)
        else:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                os.killpg(self.proc.pid, signal.SIGKILL)
            else:
                self.proc.kill()
            self.proc.wait(timeout=30)


async def scrape_metrics(client: httpx.AsyncClient) -> dict[str, float] | None:
    try:
        response = await client.get("/metrics", timeout=5.0)
        return parse_prometheus(response.text) if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


async def _get_json(client: httpx.AsyncClient, path: str) -> Any:
    try:
        response = await client.get(path, timeout=5.0)
        return response.json() if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


async def reset_prefix_cache(client: httpx.AsyncClient) -> bool:
    try:
        return (await client.post("/reset_prefix_cache", timeout=30.0)).status_code == 200
    except httpx.HTTPError:
        return False


async def run_load(
    client: httpx.AsyncClient, payloads: list[dict[str, Any]], concurrency: int
) -> tuple[list[StreamResult], float]:
    """Closed-loop load: `concurrency` workers, each keeps exactly one request in flight until prompts run out."""
    results: list[StreamResult | None] = [None] * len(payloads)
    cursor = iter(range(len(payloads)))

    async def worker() -> None:
        for i in cursor:
            results[i] = await stream_chat_completion(client, payloads[i])

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(max(1, min(concurrency, len(payloads))))))
    return [r for r in results if r is not None], time.perf_counter() - start


async def measure_cell(
    client: httpx.AsyncClient,
    cell: Cell,
    payloads: list[dict[str, Any]],
    golds: list[str],
    args: argparse.Namespace,
    sample_gpu: bool,
) -> dict[str, Any]:
    gauge_samples: list[dict[str, float]] = []
    gpu_samples: list[float] = []
    stop = asyncio.Event()

    async def sampler() -> None:
        while not stop.is_set():
            scraped = await scrape_metrics(client)
            if scraped is not None:
                gauge_samples.append(scraped)
            if sample_gpu:
                used = await asyncio.to_thread(gpu_memory_used_mib, args.gpu_index)
                if used is not None:
                    gpu_samples.append(used)
            try:
                await asyncio.wait_for(stop.wait(), timeout=args.sample_interval_s)
            except TimeoutError:
                pass

    before = await scrape_metrics(client)
    sampler_task = asyncio.create_task(sampler())
    results, wall = await run_load(client, payloads, cell.concurrency)
    stop.set()
    await sampler_task
    after = await scrape_metrics(client)
    print(f"[benchmark] {cell.cell_id}: {sum(r.ok for r in results)}/{len(results)} ok in {wall:.1f}s")
    return {
        **summarize_cell(results, golds, wall, args.gpu_hourly_usd),
        "peak_gpu_memory_mib": max(gpu_samples) if gpu_samples else None,
        "server_metrics": server_metrics_delta(before, after, gauge_samples),
    }


async def run_benchmark(
    args: argparse.Namespace,
    cells: list[Cell],
    servers: dict[str, dict[str, Any]],
    items: list[dict[str, Any]],
    run_dir: Path,
) -> dict[str, dict[str, Any]]:
    payloads = [
        build_chat_payload(args.served_model_name, build_prompt(it["question"]), args.max_new_tokens, args.seed)
        for it in items
    ]
    golds = [it["gold"] for it in items]
    warmup = [
        build_chat_payload(args.served_model_name, build_prompt(q), args.max_new_tokens, args.seed)
        for q in WARMUP_QUESTIONS[: args.warmup_requests]
    ]
    max_c = max(c.concurrency for c in cells)
    limits = httpx.Limits(max_connections=max_c + 4, max_keepalive_connections=max_c + 4)
    measured: dict[str, dict[str, Any]] = {}

    for name, spec in servers.items():
        server_cells = [c for c in cells if c.server == name]
        spec["gpu_memory_used_mib_before_launch"] = gpu_memory_used_mib(args.gpu_index) if spec["managed"] else None
        server = ManagedServer(name, spec, run_dir / "logs" / f"{name}.log", args.server_startup_timeout_s)
        async with httpx.AsyncClient(
            base_url=spec["base_url"], timeout=args.request_timeout_s, limits=limits
        ) as client:
            try:
                print(f"[benchmark] starting {name} ({'launched' if spec['managed'] else 'external'})")
                await server.start(client)
                spec["version"] = await _get_json(client, "/version")
                models = await _get_json(client, "/v1/models") or {}
                spec["served_models"] = [m.get("id") for m in models.get("data", [])]
                warm_results, _ = await run_load(client, warmup, 1)
                spec["warmup"] = {"requests": len(warm_results), "failures": sum(not r.ok for r in warm_results)}
                spec["prefix_cache_reset_after_warmup"] = (
                    await reset_prefix_cache(client) if spec["prefix_caching"] else None
                )
                for cell in server_cells:
                    measured[cell.cell_id] = await measure_cell(client, cell, payloads, golds, args, spec["managed"])
            except (RuntimeError, TimeoutError, httpx.HTTPError, OSError) as exc:
                spec["error"] = f"{type(exc).__name__}: {exc}"
                print(f"[benchmark] ERROR on {name}: {spec['error']} (its cells stay null)")
            finally:
                server.stop()
                if spec["managed"]:
                    await asyncio.sleep(args.cooldown_s)
    return measured


# --------------------------------------------------------------------------------------------- reporting


def cell_header(cell: Cell, servers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "cell_id": cell.cell_id,
        "experiments": list(cell.experiments),
        "server": cell.server,
        "engine": "hf-transformers" if cell.server == "hf" else "vllm",
        "prefix_caching": servers[cell.server]["prefix_caching"],
        "phase": cell.phase,
        "concurrency": cell.concurrency,
    }


def null_cell_metrics() -> dict[str, Any]:
    return {
        **summarize_cell([], [], None),
        "peak_gpu_memory_mib": None,
        "server_metrics": server_metrics_delta(None, None, []),
    }


def select_slo(cells: dict[str, dict[str, Any]], target_p95_ms: float | None) -> dict[str, Any]:
    """Highest measured output tok/s whose p95 latency meets the target (load/cold cells, zero failures)."""
    if target_p95_ms is None:
        return {"target_p95_ms": None, "best_cell": None, "reason": "no --target-p95-ms given"}
    eligible, rejected = [], {}
    for cell_id, c in cells.items():
        p95, tput = c["latency_ms"]["p95"], c["output_tok_per_s"]
        if c["phase"] not in SLO_PHASES:
            rejected[cell_id] = "warm-cache replay (not a serving configuration)"
        elif p95 is None or tput is None:
            rejected[cell_id] = "not measured"
        elif c["failure_count"]:
            rejected[cell_id] = f"{c['failure_count']} failed requests"
        elif p95 > target_p95_ms:
            rejected[cell_id] = f"p95 {p95:.0f} ms > target"
        else:
            eligible.append(c)
    if not eligible:
        measured_any = any(reason != "not measured" for reason in rejected.values() if "warm-cache" not in reason)
        return {
            "target_p95_ms": target_p95_ms,
            "best_cell": None,
            "reason": "no measured cell met the SLO" if measured_any else "no cells were measured",
            "rejected": rejected,
        }
    best = max(eligible, key=lambda c: (c["output_tok_per_s"], c["requests_per_s"] or 0.0))
    return {
        "target_p95_ms": target_p95_ms,
        "best_cell": best["cell_id"],
        "output_tok_per_s": best["output_tok_per_s"],
        "requests_per_s": best["requests_per_s"],
        "p95_latency_ms": best["latency_ms"]["p95"],
        "meeting_slo": sorted(c["cell_id"] for c in eligible),
        "rejected": rejected,
    }


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def bottleneck_notes(cells: dict[str, dict[str, Any]], concurrencies: list[int], e3_concurrency: int) -> list[str]:
    """Measurement-backed observations only; a comparison is skipped when either side is missing."""
    notes: list[str] = []
    c_lo, c_hi = min(concurrencies), max(concurrencies)
    hf1, vl1 = cells.get("hf-load-c1"), cells.get("vllm-load-c1")
    if hf1 and vl1:
        r = _ratio(vl1["output_tok_per_s"], hf1["output_tok_per_s"])
        if r is not None:
            notes.append(
                f"**Engine parity (c=1):** vLLM {_fmt(vl1['output_tok_per_s'])} vs HF "
                f"{_fmt(hf1['output_tok_per_s'])} output tok/s ({r:.2f}x); TPOT avg "
                f"{_fmt(vl1['tpot_ms']['avg'], 2)} vs {_fmt(hf1['tpot_ms']['avg'], 2)} ms."
            )
    for engine, label in (("hf", "HF"), ("vllm", "vLLM")):
        lo, hi = cells.get(f"{engine}-load-c{c_lo}"), cells.get(f"{engine}-load-c{c_hi}")
        if not lo or not hi or c_lo == c_hi:
            continue
        scale = _ratio(hi["output_tok_per_s"], lo["output_tok_per_s"])
        if scale is not None and lo["ttft_ms"]["avg"] is not None and hi["ttft_ms"]["avg"] is not None:
            notes.append(
                f"**{label} batching (c={c_lo}->{c_hi}):** output tok/s {_fmt(lo['output_tok_per_s'])} -> "
                f"{_fmt(hi['output_tok_per_s'])} ({scale:.2f}x); TTFT avg {_fmt(lo['ttft_ms']['avg'])} -> "
                f"{_fmt(hi['ttft_ms']['avg'])} ms."
            )
        sm = hi["server_metrics"]
        parts = {
            "queueing": sm["queue_time_mean_ms"],
            "prefill": sm["prefill_time_mean_ms"],
            "decode": sm["decode_time_mean_ms"],
        }
        if all(v is not None for v in parts.values()):
            dominant = max(parts, key=parts.get)
            notes.append(
                f"**{label} latency split at c={c_hi} (server-side means):** queue "
                f"{_fmt(parts['queueing'])} / prefill {_fmt(parts['prefill'])} / decode "
                f"{_fmt(parts['decode'])} ms -> dominated by {dominant}."
            )
        elif hi["ttft_ms"]["avg"] is not None and hi["latency_ms"]["avg"] is not None:
            pre, dec = hi["ttft_ms"]["avg"], hi["latency_ms"]["avg"] - hi["ttft_ms"]["avg"]
            dominant = "queueing+prefill (TTFT)" if pre > dec else "decode"
            notes.append(
                f"**{label} latency split at c={c_hi} (client-side):** TTFT {_fmt(pre)} ms vs "
                f"post-first-token {_fmt(dec)} ms -> dominated by {dominant}."
            )
        kv = sm["kv_cache_usage_max"]
        if kv is not None:
            state = "near capacity (preemption risk)" if kv >= KV_PRESSURE_THRESHOLD else "headroom remains"
            preempt = sm["preemptions"]
            notes.append(
                f"**{label} KV cache at c={c_hi}:** peak usage {_pct(kv)} - {state}"
                + (f"; {preempt:.0f} preemptions." if preempt is not None else ".")
            )
    off_w, on_c, on_w = (
        cells.get(f"{s}-c{e3_concurrency}") for s in ("vllm-warm", "vllm_prefix-cold", "vllm_prefix-warm")
    )
    if on_c and on_w:
        hit_c, hit_w = on_c["server_metrics"]["prefix_cache_hit_rate"], on_w["server_metrics"]["prefix_cache_hit_rate"]
        if hit_c is not None or hit_w is not None:
            notes.append(f"**Prefix cache hit rate (c={e3_concurrency}):** cold {_pct(hit_c)} -> warm {_pct(hit_w)}.")
    if off_w and on_w and off_w["ttft_ms"]["avg"] is not None and on_w["ttft_ms"]["avg"] is not None:
        ratio = _ratio(on_w["ttft_ms"]["avg"], off_w["ttft_ms"]["avg"])
        notes.append(
            f"**Prefix caching TTFT (warm pass):** on {_fmt(on_w['ttft_ms']['avg'])} ms vs off "
            f"{_fmt(off_w['ttft_ms']['avg'])} ms" + (f" ({ratio:.2f}x)." if ratio is not None else ".")
        )
    return notes or ["Insufficient measurements for a bottleneck/tradeoff summary (all relevant metrics are null)."]


_LOAD_HEADER = (
    "| Engine | c | Strict EM | Avg lat ms | p95 lat ms | TTFT avg / p95 ms | TPOT avg ms | ITL p50 / p95 ms "
    "| Out tok/s | Req/s | Fail | Peak GPU MiB | KV max | Queue avg ms | $/1M tok | $/1K solves |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)


def _load_row(c: dict[str, Any]) -> str:
    sm, cost = c["server_metrics"], c["cost"]
    return (
        f"| {SERVER_LABELS[c['server']]} | {c['concurrency']} | {_pct(c['strict_em'])} "
        f"| {_fmt(c['latency_ms']['avg'])} | {_fmt(c['latency_ms']['p95'])} "
        f"| {_fmt(c['ttft_ms']['avg'])} / {_fmt(c['ttft_ms']['p95'])} "
        f"| {_fmt(c['tpot_ms']['avg'], 2)} | {_fmt(c['itl_ms']['p50'], 2)} / {_fmt(c['itl_ms']['p95'], 2)} "
        f"| {_fmt(c['output_tok_per_s'])} | {_fmt(c['requests_per_s'], 2)} "
        f"| {'n/a' if c['failure_count'] is None else c['failure_count']} | {_fmt(c['peak_gpu_memory_mib'], 0)} "
        f"| {_pct(sm['kv_cache_usage_max'])} | {_fmt(sm['queue_time_mean_ms'])} "
        f"| {_fmt(cost['usd_per_1m_output_tokens'], 3)} | {_fmt(cost['usd_per_1k_solves'], 3)} |"
    )


def _version_str(version: Any) -> str:
    if not isinstance(version, dict) or not version:
        return "n/a"
    if "version" in version:
        return str(version["version"])
    return ", ".join(f"{k} {version[k]}" for k in ("transformers", "torch", "cuda") if version.get(k))


def render_summary(config: dict[str, Any], metrics: dict[str, Any]) -> str:
    cells = metrics["cells"]
    model, gen = config["model"], config["generation"]
    weights = (model.get("weights") or {}).get("sha256")
    gpu = config["hardware"]["gpu"]
    servers = config["servers"]
    vllm_version = _version_str((servers.get("vllm") or servers.get("vllm_prefix") or {}).get("version"))
    lines = [f"# Serving benchmark - `{config['run_id']}`", ""]
    if config["dry_run"]:
        lines += ["> **DRY RUN** - no servers were launched and no requests were sent. All metrics are `null`.", ""]
    for name, spec in servers.items():
        if spec.get("error"):
            lines += [f"> **{SERVER_LABELS[name]} failed:** {spec['error']} - its cells are `null`.", ""]
    gpu_text = f"{gpu['name']} ({gpu['memory_total']}, driver {gpu['driver_version']})" if gpu else "not detected"
    lines += [
        f"- **Model:** `{model.get('path') or model.get('id')}` (weights sha256 "
        f"`{weights[:16] + '...' if weights else 'n/a'}`), served as `{config['served_model_name']}`, "
        f"dtype `{config['dtype']}`",
        f"- **GPU:** {gpu_text}",
        f"- **Engines:** HF {_version_str((servers.get('hf') or {}).get('version'))}; vLLM {vllm_version}",
        f"- **Workload:** {config['dataset'].get('rows_used', 0)} prompts from `{config['dataset']['path']}`, greedy "
        f"(T={gen['temperature']}), max_tokens={gen['max_tokens']}, closed-loop; "
        f"{config['load']['warmup_requests']} warm-up requests per server excluded",
        "",
    ]
    load_cells = [c for c in cells.values() if c["phase"] == "load"]
    if any("e1" in c["experiments"] for c in load_cells):
        lines += ["## E1 - Engine parity (bfloat16, c=1)", "", _LOAD_HEADER]
        lines += [_load_row(c) for c in load_cells if "e1" in c["experiments"]] + [""]
    if any("e2" in c["experiments"] for c in load_cells):
        lines += ["## E2 - Continuous batching (concurrency sweep)", "", _LOAD_HEADER]
        lines += [_load_row(c) for c in load_cells if "e2" in c["experiments"]] + [""]
    e3 = [c for c in cells.values() if "e3" in c["experiments"]]
    if e3:
        lines += [
            f"## E3 - Prefix caching (c={config['load']['e3_concurrency']})", "",
            "| Prefix caching | Cache state | TTFT avg ms | TTFT p95 ms | Hit rate | Avg lat ms "
            "| Out tok/s | Strict EM | Fail |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]  # fmt: skip
        for c in e3:
            lines.append(
                f"| {'on' if c['prefix_caching'] else 'off'} | {c['phase']} | {_fmt(c['ttft_ms']['avg'])} "
                f"| {_fmt(c['ttft_ms']['p95'])} | {_pct(c['server_metrics']['prefix_cache_hit_rate'])} "
                f"| {_fmt(c['latency_ms']['avg'])} | {_fmt(c['output_tok_per_s'])} | {_pct(c['strict_em'])} "
                f"| {'n/a' if c['failure_count'] is None else c['failure_count']} |"
            )
        reset = config["servers"].get("vllm_prefix", {}).get("prefix_cache_reset_after_warmup")
        lines += ["", f"Prefix cache reset after warm-up: `{json.dumps(reset)}` (`null` = not attempted/not run).", ""]
    slo = metrics["slo"]
    lines += ["## Throughput under the p95 latency SLO", ""]
    if slo["target_p95_ms"] is None:
        lines.append("No `--target-p95-ms` given.")
    elif slo["best_cell"] is None:
        lines.append(f"Target p95 <= {_fmt(slo['target_p95_ms'], 0)} ms: {slo['reason']}.")
    else:
        lines.append(
            f"Target p95 <= {_fmt(slo['target_p95_ms'], 0)} ms: best measured cell **`{slo['best_cell']}`** "
            f"at {_fmt(slo['output_tok_per_s'])} output tok/s, {_fmt(slo['requests_per_s'], 2)} req/s, "
            f"p95 {_fmt(slo['p95_latency_ms'])} ms."
        )
    lines += ["", "## Bottlenecks and tradeoffs", ""]
    lines += [f"- {note}" for note in metrics["bottlenecks"]]
    lines += [
        "", "## Metric definitions", "",
        "- Client-side, streaming: TTFT = send -> first non-empty content chunk; latency = send -> end of stream.",
        "- TPOT = (latency - TTFT) / (completion_tokens - 1) per request; ITL = gap between consecutive content "
        "chunks (per token when `tokens_per_chunk` ~= 1, see metrics.json).",
        "- Out tok/s and Req/s = successful output tokens / requests over the cell's wall time. Strict EM counts "
        "failed requests as incorrect.",
        "- KV max, queue/prefill/decode and prefix-cache hit rate come from the server's `/metrics` "
        "(deltas over the cell; gauges sampled every interval). Peak GPU memory is `nvidia-smi` memory.used "
        "(vLLM pre-allocates `--gpu-memory-utilization`, so it reflects the reservation).",
        "- `n/a` / `null` = not measured or not reported by the engine; it never means zero.",
        "",
    ]  # fmt: skip
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- CLI


def _int_list(text: str) -> list[int]:
    values = [int(v) for v in text.split(",") if v.strip()]
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError(f"expected comma-separated positive integers, got {text!r}")
    return values


def _experiments(text: str) -> list[str]:
    values = [v.strip().lower() for v in text.split(",") if v.strip()]
    unknown = sorted(set(values) - set(EXPERIMENTS))
    if not values or unknown:
        raise argparse.ArgumentTypeError(f"experiments must be a subset of {EXPERIMENTS}, got {text!r}")
    return [e for e in EXPERIMENTS if e in values]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="./checkpoints/qwen-gsm8k-final-merged", help="Merged checkpoint directory.")
    p.add_argument("--served-model-name", default="qwen-gsm8k")
    p.add_argument("--data", default="data/processed/test.jsonl")
    p.add_argument("--limit", type=int, default=None, help="Use only the first N prompts (smoke tests).")
    p.add_argument("--experiments", type=_experiments, default=list(EXPERIMENTS), help="Subset of e1,e2,e3.")
    p.add_argument(
        "--concurrency", type=_int_list, default=list(DEFAULT_CONCURRENCY), help="E2 sweep (default 1,16,32)."
    )
    p.add_argument("--e3-concurrency", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--warmup-requests", type=int, default=len(WARMUP_QUESTIONS), choices=range(len(WARMUP_QUESTIONS) + 1)
    )
    p.add_argument("--target-p95-ms", type=float, default=None, help="p95 end-to-end latency SLO for the summary.")
    p.add_argument("--gpu-hourly-usd", type=float, default=None, help="GPU price for $/1M tokens and $/1K solves.")
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--hf-device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--vllm-cmd", default="vllm serve", help="Command prefix that starts vLLM (e.g. a separate venv).")
    p.add_argument("--vllm-extra-args", default="", help="Extra flags appended to both vLLM launches.")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=None, help="vLLM scheduler cap (default: vLLM's).")
    p.add_argument("--max-num-batched-tokens", type=int, default=None, help="vLLM per-step token budget.")
    p.add_argument("--hf-url", default=None, help="Use an already running HF server instead of launching one.")
    p.add_argument("--vllm-url", default=None, help="Already running vLLM with prefix caching OFF.")
    p.add_argument("--vllm-prefix-url", default=None, help="Already running vLLM with prefix caching ON.")
    p.add_argument("--hf-port", type=int, default=8100)
    p.add_argument("--vllm-port", type=int, default=8200)
    p.add_argument("--vllm-prefix-port", type=int, default=8300)
    p.add_argument("--server-startup-timeout-s", type=float, default=900.0)
    p.add_argument("--request-timeout-s", type=float, default=600.0)
    p.add_argument("--sample-interval-s", type=float, default=1.0, help="/metrics and nvidia-smi sampling period.")
    p.add_argument("--cooldown-s", type=float, default=5.0, help="Pause after stopping a server (GPU memory release).")
    p.add_argument("--output-dir", default="reports/serving")
    p.add_argument("--run-id", default=None)
    p.add_argument(
        "--dry-run", action="store_true", help="Write the plan and null metrics; no GPU, servers or requests."
    )
    return p


def build_config(
    args: argparse.Namespace,
    run_id: str,
    cells: list[Cell],
    servers: dict[str, dict[str, Any]],
    dataset: dict[str, Any],
    argv: list[str],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "dry_run": args.dry_run,
        "argv": argv,
        "experiments": args.experiments,
        "model": describe_model(args.model),
        "served_model_name": args.served_model_name,
        "dtype": args.dtype,
        "dataset": dataset,
        "generation": {
            **GREEDY_SAMPLING,
            "max_tokens": args.max_new_tokens,
            "seed": args.seed,
            "stream": True,
            "chat_template": "checkpoint tokenizer (applied server-side)",
            "system_prompt": SYSTEM_PROMPT,
            "vllm_generation_config": "vllm (checkpoint generation_config.json defaults ignored)",
        },
        "load": {
            "pattern": "closed-loop",
            "concurrency_sweep": args.concurrency,
            "e3_concurrency": args.e3_concurrency,
            "warmup_requests": args.warmup_requests,
            "warmup_prompts": "synthetic questions outside the dataset",
            "request_timeout_s": args.request_timeout_s,
            "sample_interval_s": args.sample_interval_s,
            "measurement_boundary": "client-side HTTP streaming (src/serving/openai_stream.py) for every engine",
        },
        "vllm_scheduler": {
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "extra_args": args.vllm_extra_args,
        },
        "cells": [cell_header(c, servers) for c in cells],
        "servers": servers,
        "hardware": {"gpu": gpu_info(args.gpu_index), "host": platform.platform(), "python": platform.python_version()},
        "client_versions": _package_versions(
            ("httpx", "fastapi", "prometheus-client", "transformers", "torch", "vllm")
        ),
        "slo": {"target_p95_ms": args.target_p95_ms},
        "cost": {"gpu_hourly_usd": args.gpu_hourly_usd},
    }


def main(argv: list[str] | None = None) -> Path:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.e3_concurrency < 1:
        raise SystemExit("--e3-concurrency must be >= 1")
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ("-dryrun" if args.dry_run else "")
    run_dir = Path(args.output_dir) / run_id
    if run_dir.exists():
        raise SystemExit(
            f"[benchmark] {run_dir} already exists; choose another --run-id (reports are never overwritten)"
        )

    items, dataset = load_questions(args.data, args.limit)
    if not items and not args.dry_run:
        raise SystemExit(f"[benchmark] no prompts loaded from {args.data}")
    if not dataset["exists"]:
        print(f"[benchmark] WARNING: {args.data} not found; dataset fingerprint is null")
    cells = plan_cells(args.experiments, args.concurrency, args.e3_concurrency)
    servers = plan_servers(args, cells)
    config = build_config(args, run_id, cells, servers, dataset, argv)
    model_info = config["model"]
    launches = any(spec["managed"] for spec in servers.values())
    if not args.dry_run and launches and model_info["source"] == "local" and not model_info.get("weights"):
        raise SystemExit(f"[benchmark] no weights found at {args.model}; run src.serving.export_merged first")
    run_dir.mkdir(parents=True)
    write_json(config, run_dir / "config.json")

    if args.dry_run:
        measured = {c.cell_id: null_cell_metrics() for c in cells}
    else:
        measured = asyncio.run(run_benchmark(args, cells, servers, items, run_dir))
        write_json(config, run_dir / "config.json")  # now includes server versions / warm-up / cache-reset results

    cell_metrics = {
        c.cell_id: {**cell_header(c, servers), **measured.get(c.cell_id, null_cell_metrics())} for c in cells
    }
    metrics = {
        "run_id": run_id,
        "dry_run": args.dry_run,
        "cells": cell_metrics,
        "slo": select_slo(cell_metrics, args.target_p95_ms),
        "bottlenecks": bottleneck_notes(cell_metrics, args.concurrency, args.e3_concurrency),
    }
    write_json(metrics, run_dir / "metrics.json")
    (run_dir / "summary.md").write_text(render_summary(config, metrics), encoding="utf-8")
    print(f"[benchmark] wrote {run_dir / 'config.json'}, metrics.json, summary.md")
    return run_dir


if __name__ == "__main__":
    main()
