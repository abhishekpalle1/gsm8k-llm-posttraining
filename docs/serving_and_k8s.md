# Serving, Benchmarking, Kubernetes, and Argo CD

This runbook covers the serving layer for the final GSM8K checkpoint: merged-checkpoint export, a vLLM server behind a small FastAPI gateway, a 3-experiment serving benchmark, container images, Kustomize manifests, and Argo CD rollout/rollback. Everything here is additive. Training, evaluation, data, and `configs/` are unchanged, and the serving code reuses `build_prompt`, `format_reward`, and the strict-XML scoring from `src/evaluation/metrics.py`.

> **No results are reported here.** Numbers only exist in `reports/serving/<run_id>/` after you run the benchmark on a GPU. A metric that wasn't measured is `null` (`n/a` in `summary.md`), never `0`.

| Piece | Path |
| :--- | :--- |
| Merged export CLI | `src/serving/export_merged.py` |
| Gateway (`/v1/solve`, `/health`, `/ready`, `/metrics`) | `src/serving/gateway.py` |
| Shared streaming client + timing definitions | `src/serving/openai_stream.py` |
| HF Transformers baseline server (OpenAI-compatible) | `src/serving/hf_server.py` |
| Benchmark (E1-E3) | `src/serving/benchmark.py` |
| Images | `docker/Dockerfile.vllm`, `docker/Dockerfile.gateway`, `.dockerignore` |
| Manifests | `deploy/base`, `deploy/components/{hpa,servicemonitor}`, `deploy/overlays/{rft,grpo-v1,local-kind}` |
| Argo CD | `deploy/argocd/application-{rft,grpo-v1}.yaml` |

## 1. Concepts in 5 minutes

- **Prefill.** The engine runs the whole prompt through the model in one parallel forward pass and writes each token's attention keys/values into the KV cache. Prefill is compute-bound (large matmuls) and sets **TTFT** (time to first token), together with any time spent queueing.
- **Decode.** The engine then generates one token per step per sequence, reading the KV cache each time. Decode is memory-bandwidth-bound: each step streams all weights plus the sequence's KV for very little compute. Its speed is **TPOT** (average time per output token after the first) and its per-token jitter is **ITL** (inter-token latency, the gap between consecutive streamed tokens).
- **KV cache.** Past keys/values are kept so decode doesn't recompute the prompt. vLLM's PagedAttention stores them in fixed-size blocks inside a memory pool reserved up front by `--gpu-memory-utilization`. KV usage near 100% means new requests wait in the queue, or running ones get **preempted** and recomputed later.
- **Continuous batching.** HF `generate()` serves one request (or one static batch) at a time: arrivals wait until the batch finishes, and finished sequences leave empty slots. vLLM re-forms the batch at *every* step: finished sequences leave immediately, and waiting requests join as soon as KV blocks are free. One weight read is amortized over many sequences, so throughput climbs with concurrency while per-request latency rises gently. E2 measures this.
- **Prefix caching.** If a new prompt shares a block-aligned prefix with a cached one (same system prompt or chat template, or a replayed prompt), vLLM reuses those KV blocks and skips their prefill. It helps TTFT and prefill compute. It does nothing for decode. E3 measures it.
- **Scheduler knobs (tradeoffs):**
  - `--max-num-seqs` caps how many sequences decode together. Higher values give more throughput and more KV pressure, and raise TPOT once bandwidth saturates.
  - `--max-num-batched-tokens` is the per-step token budget. With chunked prefill (on by default in vLLM V1), long prompts are split so decode steps aren't stalled. A **larger** budget speeds prefill (better TTFT under bursts) but makes the decode steps that share the batch slower (worse ITL/TPOT). A **smaller** budget protects ITL at the cost of TTFT.
  - `--gpu-memory-utilization` and `--max-model-len` size the KV pool and the longest sequence it must fit.
  - Neither default is universally best. Sweep them with `--max-num-seqs` / `--max-num-batched-tokens` on the benchmark CLI and compare runs.

## 2. Measurement design (benchmark hygiene)

- **Same boundary for both engines.** HF and vLLM are both measured as OpenAI-compatible HTTP servers through the same async streaming client (`openai_stream.py`), with identical payloads:
  - `build_prompt` messages;
  - greedy sampling: `temperature=0`, `top_p=1`, `top_k=-1`, `repetition_penalty=1`;
  - the same `max_tokens` and `seed`.

  vLLM is started with `--generation-config vllm`, so the checkpoint's `generation_config.json` sampling defaults never apply. `hf_server.py` exists only so HF is measured across the same HTTP/streaming boundary instead of in-process.
- **Same model, same GPU.** Every server loads the same `--model` directory with the same `--dtype` (bfloat16). The servers run one at a time on the same `--gpu-index`, with a cool-down between them.
- **Warm-up is separate.** Each server first handles `--warmup-requests` synthetic questions that are not in the dataset (CUDA graphs, allocator, tokenizer). Warm-up is excluded from every metric and its outcome is recorded in `config.json`. On the prefix-caching server the cache is reset after warm-up via `POST /reset_prefix_cache`, which requires `VLLM_SERVER_DEV_MODE=1`; the benchmark sets this for the servers it launches. The result is recorded as `prefix_cache_reset_after_warmup`.
- **Load model.** Closed loop: `c` workers, each keeping exactly one request in flight until the prompt list is exhausted. Every cell sends the same prompts in the same order.
- **Metrics per cell:**
  - Accuracy: strict-XML EM (failures count as wrong).
  - Latency: avg/p50/p95/p99, plus TTFT (streaming), TPOT, and ITL.
  - Throughput and cost: output tok/s, requests/s, failure count, optional `$/1M output tokens` and `$/1K solves` via `--gpu-hourly-usd`.
  - Memory: peak GPU memory (`nvidia-smi`, sampled).
  - Server-side deltas scraped from `/metrics`: KV-cache usage (max/mean), queue time, prefill and decode time, running/waiting requests, prefix-cache queries/hits/hit rate, and preemptions.
- **Provenance (`config.json`):**
  - model path plus a sha256 over the weights and config, and a separate tokenizer sha256;
  - the `serving_export.json` manifest, which includes adapter lineage and torch/transformers/peft versions;
  - GPU name, memory, and driver;
  - engine versions (`/version` of each server) and client package versions;
  - exact server command lines, generation settings, and scheduler knobs;
  - the dataset file sha256 plus a sha256 of the exact `(question, gold)` rows used.
- **Honest nulls.**
  - A server that doesn't export a metric (e.g. HF has no KV cache or prefix cache) reports `null`.
  - A cell whose server failed to start is `null`, with the error in `config.json`.
  - `--dry-run` writes all-`null` reports without touching a GPU.
  - Comparisons in the "Bottlenecks and tradeoffs" section are only emitted when both sides were measured.

### Experiments (and nothing else)

| ID | Question | Cells |
| :--- | :--- | :--- |
| **E1** Engine parity | HF Transformers vs vLLM at c=1, bfloat16 | `hf-load-c1`, `vllm-load-c1` (shared with E2) |
| **E2** Continuous batching | Throughput/latency at concurrency **1, 16, 32** on both engines | `{hf,vllm}-load-c{1,16,32}` |
| **E3** Prefix caching | `--no-enable-prefix-caching` vs `--enable-prefix-caching`, cold pass then warm replay of the same prompts | `vllm-{cold,warm}-c16`, `vllm_prefix-{cold,warm}-c16` |

- E1 and E2 use the vLLM server with prefix caching **off**. vLLM V1 enables it by default, so it is disabled explicitly to keep the engine comparison clean.
- In E3 the "cold" pass of the caching-on server can still hit on the shared system-prompt prefix, which is real production behavior. The warm pass replays identical prompts.
- `--target-p95-ms` makes `summary.md` name the highest-throughput cell (load or cold phase, zero failures) whose measured p95 end-to-end latency meets the SLO. Warm replays are never eligible.

## 3. Local validation (no GPU)

The serving tests are CPU-only and use mocks: an `httpx.MockTransport` stands in for vLLM, and a fake engine drives `hf_server.py` through `httpx.ASGITransport`. To run them without changing `uv.lock`:

```bash
# in the project env (gateway deps added ephemerally with --with; uv.lock is not touched)
uv run --frozen --with fastapi --with uvicorn --with httpx --with prometheus-client \
    pytest tests/test_serving_gateway.py tests/test_serving_benchmark.py

# GPU-free benchmark plumbing check: writes all-null config/metrics/summary
uv run --frozen --with httpx --with prometheus-client \
    python -m src.serving.benchmark --dry-run --output-dir /tmp/serving-dry --target-p95-ms 4000

# Export guard rails only (no torch import): validates paths, refuses a non-empty output without --overwrite
uv run --frozen python -m src.serving.export_merged --dry-run

# Manifests
kubectl kustomize deploy/overlays/rft
kubectl kustomize deploy/overlays/grpo-v1
kubectl kustomize deploy/overlays/local-kind
```

CPU-only kind cluster (gateway only, `ENABLE_VLLM=false`, no vLLM pod):

```bash
kind create cluster
docker build -f docker/Dockerfile.gateway -t gsm8k-gateway:dev .
kind load docker-image gsm8k-gateway:dev
kubectl apply -k deploy/overlays/local-kind
kubectl -n gsm8k-serving port-forward svc/gateway 8080:80 &
curl -s localhost:8080/health                                    # {"status":"ok","vllm_enabled":false}
curl -s -XPOST localhost:8080/v1/solve -H 'content-type: application/json' -d '{"question":"2+2?"}'   # 503
```

## 4. GPU runbook (single Linux GPU)

**Prerequisites:**
- Linux x86_64 with one NVIDIA GPU. A 1.5B model in bf16 needs about 3.5 GB for weights; the rest of `--gpu-memory-utilization` becomes KV cache. Use Ampere or newer for bf16.
- A recent NVIDIA driver and CUDA runtime matching the vLLM wheel.
- `nvidia-smi` on `PATH`.
- For containers: the NVIDIA Container Toolkit. For Kubernetes: the NVIDIA device plugin (or GPU Operator) so pods can request `nvidia.com/gpu: 1`.

**Keep vLLM out of the training lock.** `vllm` is declared only in the optional `serving` extra. It pins its own torch, so install it into a **separate** venv and point the benchmark at it, rather than running `uv sync --extra serving` in the training environment:

```bash
uv venv ~/.venvs/vllm --python 3.12
uv pip install --python ~/.venvs/vllm/bin/python "vllm==0.11.0"    # pin the version you benchmark
```

> `pyproject.toml` gained `[project.optional-dependencies]` (`gateway`, `serving`) but `uv.lock` was intentionally not regenerated. Use `uv run --frozen` / `uv sync --frozen` for training. When you deliberately re-lock, review the diff to make sure base training pins (torch/transformers/trl/peft) did not move.

**Step 1 - export the final checkpoint.** This merges `qwen-gsm8k-rft-merged` with the `qwen-gsm8k-rft-grpo` adapter. It refuses to overwrite an existing export unless `--overwrite` is passed, and writes via a temp dir plus an atomic rename.

```bash
uv run --frozen python -m src.serving.export_merged --dry-run
uv run --frozen python -m src.serving.export_merged \
    --base ./checkpoints/qwen-gsm8k-rft-merged \
    --adapter ./checkpoints/qwen-gsm8k-rft-grpo \
    --output-dir ./checkpoints/qwen-gsm8k-final-merged
cat ./checkpoints/qwen-gsm8k-final-merged/serving_export.json     # lineage + hashes + versions
```

**Step 2 - smoke test (about 20 prompts per cell).**

```bash
uv run --frozen --with fastapi --with uvicorn --with httpx --with prometheus-client \
  python -m src.serving.benchmark \
    --model ./checkpoints/qwen-gsm8k-final-merged \
    --vllm-cmd "$HOME/.venvs/vllm/bin/vllm serve" \
    --limit 20 --experiments e1 --run-id smoke-$(date +%Y%m%d)
```

**Step 3 - E1-E3.** HF runs are sequential, so the full 1,319-prompt test set takes hours on the HF cells. A fixed `--limit`, for example 200, keeps the run tractable and identical across engines.

```bash
uv run --frozen --with fastapi --with uvicorn --with httpx --with prometheus-client \
  python -m src.serving.benchmark \
    --model ./checkpoints/qwen-gsm8k-final-merged \
    --vllm-cmd "$HOME/.venvs/vllm/bin/vllm serve" \
    --data data/processed/test.jsonl --limit 200 \
    --experiments e1,e2,e3 --concurrency 1,16,32 --e3-concurrency 16 \
    --max-new-tokens 512 --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 2048 \
    --target-p95-ms 4000 --gpu-hourly-usd 1.20
# -> reports/serving/<run_id>/{config.json,metrics.json,summary.md,logs/*.log}
```

- Reports are never overwritten: an existing `--run-id` aborts the run.
- The benchmark launches, health-checks, and stops each server itself.
- To benchmark servers you started yourself (e.g. the Docker image), pass `--hf-url`, `--vllm-url` (prefix caching off), and/or `--vllm-prefix-url` (on). Start your vLLM servers with `--generation-config vllm`, and with `VLLM_SERVER_DEV_MODE=1` if the cache reset should work.
- Server-side metric names differ across vLLM releases. The benchmark tries the V1 names (`vllm:kv_cache_usage_perc`, `vllm:prefix_cache_{queries,hits}`, `vllm:request_{queue,prefill,decode}_time_seconds`) and then the legacy `vllm:gpu_*` names. Anything missing stays `null`.

**Step 4 (optional) - cross-check with vLLM's own load generator.** This uses synthetic prompts, so compare trends, not absolute numbers:

```bash
~/.venvs/vllm/bin/vllm serve ./checkpoints/qwen-gsm8k-final-merged --served-model-name qwen-gsm8k \
    --dtype bfloat16 --generation-config vllm --no-enable-prefix-caching --port 8200 &
~/.venvs/vllm/bin/vllm bench serve --backend openai-chat --base-url http://127.0.0.1:8200 \
    --endpoint /v1/chat/completions --model qwen-gsm8k --tokenizer ./checkpoints/qwen-gsm8k-final-merged \
    --dataset-name random --random-input-len 160 --random-output-len 256 \
    --num-prompts 200 --max-concurrency 16 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99
kill %1
```

**Reading `summary.md`:**
- E1/E2 tables hold measured values, or `n/a`.
- The SLO line names the best cell under `--target-p95-ms`.
- "Bottlenecks and tradeoffs" shows, for the highest concurrency:
  - the queue/prefill/decode split, from server histograms when available and otherwise from client TTFT vs post-TTFT time;
  - KV-cache pressure and preemptions;
  - the prefix-cache hit rate and TTFT effect.
- Interpretation guide:
  - TTFT growing much faster than TPOT with concurrency means queueing or prefill dominates. Try a larger `--max-num-batched-tokens`, or more replicas.
  - TPOT/ITL growing means decode is bandwidth-bound at that batch size.
  - KV ≥ 90% with preemptions means the KV pool, not compute, is the limit. Raise `--gpu-memory-utilization`, lower `--max-model-len`, or cap `--max-num-seqs`.

## 5. Containers

```bash
# vLLM image with the weights baked in, so the image tag identifies the model version
docker buildx build -f docker/Dockerfile.vllm \
  --build-context model=./checkpoints/qwen-gsm8k-final-merged \
  --build-arg MODEL_DIRNAME=qwen-gsm8k-final-merged --build-arg SERVED_MODEL_NAME=qwen-gsm8k-grpo-v1 \
  -t ghcr.io/abhishekpalle1/gsm8k-vllm:grpo-v1 .
docker buildx build -f docker/Dockerfile.vllm \
  --build-context model=./checkpoints/qwen-gsm8k-rft-merged \
  --build-arg MODEL_DIRNAME=qwen-gsm8k-rft-merged --build-arg SERVED_MODEL_NAME=qwen-gsm8k-rft \
  -t ghcr.io/abhishekpalle1/gsm8k-vllm:rft .
docker build -f docker/Dockerfile.gateway -t ghcr.io/abhishekpalle1/gsm8k-gateway:v0.1.0 .

docker run --rm --gpus all -p 8000:8000 -e ENABLE_PREFIX_CACHING=true -e GPU_MEMORY_UTILIZATION=0.85 \
  ghcr.io/abhishekpalle1/gsm8k-vllm:grpo-v1 --max-num-seqs 64      # trailing args go to `vllm serve`
```

- **vLLM image.** `docker/vllm-entrypoint.sh` builds the `vllm serve` command from these env vars:
  - `MODEL_PATH`, `SERVED_MODEL_NAME`, `DTYPE`;
  - `ENABLE_PREFIX_CACHING` (`true`/`false`), `GPU_MEMORY_UTILIZATION`, `MAX_MODEL_LEN`;
  - optional `MAX_NUM_SEQS`, `MAX_NUM_BATCHED_TOKENS`, `VLLM_EXTRA_ARGS`.
  
  Pin the base image with `--build-arg VLLM_IMAGE=vllm/vllm-openai:<tag>`.
- **Gateway image.** It is torch-free, runs as non-root uid 10001, and defaults to `ENABLE_VLLM=false`.

## 6. Kubernetes (Kustomize)

- **`deploy/base`:**
  - **vLLM `Deployment`:** `nvidia.com/gpu: 1`, GPU toleration, `Recreate` strategy (one GPU, no surge pod), startup/readiness/liveness probes on `/health`, Prometheus scrape annotations, and `/dev/shm` as a memory `emptyDir`.
  - **Gateway `Deployment`:** readiness on `/ready`, which checks that vLLM is up *and* serving `SERVED_MODEL_NAME`; liveness on `/health`; hardened `securityContext`.
  - **Services:** ClusterIP for both.
  - **`serving-config` ConfigMap:** model identity and knobs, with `ENABLE_VLLM=false` by default.
- **`deploy/components/hpa` and `deploy/components/servicemonitor`** are optional Kustomize **Components**. They need metrics-server and the Prometheus Operator CRDs respectively, and are *not* included by default, so plain clusters deploy cleanly. To enable them, uncomment the `components:` block in an overlay.
- **Overlays:**
  - `rft/` and `grpo-v1/` differ only in `MODEL_PATH`, `SERVED_MODEL_NAME`, and the vLLM image tag. Both opt in with `ENABLE_VLLM=true`.
  - `local-kind/` is the CPU-only stub: 0 vLLM replicas, a local gateway image, and readiness on `/health`.

```bash
kubectl apply -k deploy/overlays/grpo-v1     # direct apply (without Argo CD)
kubectl -n gsm8k-serving rollout status deploy/vllm --timeout=20m
kubectl -n gsm8k-serving port-forward svc/gateway 8080:80 &
curl -s localhost:8080/ready
curl -s -XPOST localhost:8080/v1/solve -H 'content-type: application/json' \
  -d '{"question":"Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"}'
```

## 7. Argo CD rollout and rollback

Both Application manifests define the **same** app, `gsm8k-serving`, and differ only in `source.path`. Applying one file repoints the live app to that overlay:
- automated sync is on, with `prune` and `selfHeal`;
- the vLLM `Deployment` uses `Recreate`, so expect a short gap while the new model loads;
- the gateway reports not-ready (503 on `/ready`) until the new model is served.

```bash
# Rollout: RFT -> GRPO v1
kubectl apply -n argocd -f deploy/argocd/application-grpo-v1.yaml
argocd app wait gsm8k-serving --sync --health --timeout 1800
kubectl -n gsm8k-serving get cm -l app.kubernetes.io/part-of=gsm8k-serving -o yaml | grep SERVED_MODEL_NAME

# Declarative rollback: GRPO v1 -> RFT (Git stays the source of truth)
kubectl apply -n argocd -f deploy/argocd/application-rft.yaml
argocd app wait gsm8k-serving --sync --health --timeout 1800

# Alternative: history-based rollback (auto-sync must be disabled first, or Argo re-syncs to the target)
argocd app set gsm8k-serving --sync-policy none
argocd app history gsm8k-serving
argocd app rollback gsm8k-serving <HISTORY_ID>
```

## 8. What is and is not verified

- **Verified without a GPU:**
  - the unit tests above (gateway contract, benchmark statistics, null handling, SLO selection, the end-to-end benchmark loop against fake OpenAI servers, the HF server's streaming contract, and the export guard rails);
  - `--dry-run` output;
  - `kustomize build` of all overlays, plus an overlay with both components enabled.
- **Requires a GPU or cluster and has not been run here:**
  - the actual export;
  - HF/vLLM server launches and every benchmark number;
  - vLLM flag and metric-name compatibility with the pinned vLLM version;
  - image builds;
  - Kubernetes/Argo CD deployment.
