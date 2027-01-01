#!/usr/bin/env bash
# vLLM OpenAI-compatible server configured via env vars (set by docker/Dockerfile.vllm and the K8s ConfigMap).
# Extra CLI args are appended verbatim: `docker run ... gsm8k-vllm:grpo-v1 --max-num-seqs 64`.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?MODEL_PATH must point at a merged checkpoint directory}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen-gsm8k}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "[vllm-entrypoint] ${MODEL_PATH}/config.json not found - bake the model in (--build-context model=...)" \
         "or mount it at MODEL_PATH" >&2
    exit 1
fi

args=(
    "${MODEL_PATH}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --host 0.0.0.0
    --port "${PORT}"
    --dtype "${DTYPE}"
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    # Ignore the checkpoint's generation_config.json sampling defaults; clients send explicit params.
    --generation-config vllm
)

case "${ENABLE_PREFIX_CACHING,,}" in
    true|1|yes) args+=(--enable-prefix-caching) ;;
    false|0|no) args+=(--no-enable-prefix-caching) ;;
    *) echo "[vllm-entrypoint] invalid ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING}" >&2; exit 1 ;;
esac

if [[ -n "${MAX_NUM_SEQS:-}" ]]; then args+=(--max-num-seqs "${MAX_NUM_SEQS}"); fi
if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then args+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"); fi

# VLLM_EXTRA_ARGS is intentionally word-split (simple flags only, no quoted values).
# shellcheck disable=SC2206
extra=(${VLLM_EXTRA_ARGS:-})

echo "[vllm-entrypoint] vllm serve ${args[*]} ${extra[*]} $*"
exec vllm serve "${args[@]}" "${extra[@]}" "$@"
