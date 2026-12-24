# gsm8k-llm-posttraining

This project post-trains `Qwen/Qwen2.5-1.5B-Instruct` on GSM8K in two stages:

1. **SFT** with standard LoRA (teacher forcing on cleaned worked solutions).
2. **GRPO** with deterministic math rewards (on-policy rollouts graded by Python verifiers).

The project measures whether each stage improves format compliance and math accuracy against an unmodified
baseline. The target hardware is a single **32 GB Apple Silicon Mac (MPS)**. The stack is plain PyTorch +
Transformers + TRL + PEFT. It deliberately does **not** use QLoRA, bitsandbytes, unsloth, vLLM, or multi-node
RL orchestration.

> **`docs/reference_spec.md` is a read-only, build-time snapshot** of the engineering plan this repo was
> scaffolded from. It is not kept in sync with the code. Where the code intentionally differs (mostly because of
> current TRL/Transformers APIs), see [Deviations from the reference spec](#deviations-from-the-reference-spec).

| Checkpoint | Artifact |
| :--- | :--- |
| Base | `Qwen/Qwen2.5-1.5B-Instruct` (HF cache) |
| SFT | LoRA adapter `./checkpoints/qwen-gsm8k-sft` (+ temporary merged copy `./checkpoints/qwen-gsm8k-sft-merged`) |
| GRPO | LoRA adapter `./checkpoints/qwen-gsm8k-grpo`, trained on top of the merged SFT weights |

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management:

- **Dependencies:** declared in `pyproject.toml`, with exact versions locked in `uv.lock`. `uv.lock` is tracked
  in git, and there is no `requirements.txt`.
- **Python:** `.python-version` pins Python 3.12 (`requires-python = ">=3.11,<3.14"`).

```bash
uv sync                              # create .venv and install the exact locked dependencies
uv run pytest                        # unit tests
uv run ruff check .                  # lint
uv run python -m src.utils.runtime   # smoke check: device (mps/cuda/cpu), dtype, MPS env, library versions
uv run wandb login                   # optional; then pass --report-to wandb to the training scripts
```

The unit tests run fast and offline. They mock Hugging Face Hub and model loading, and they don't need a GPU or
MPS.

## Repository layout

```
configs/            model_config.yaml (shared LoRA block), sft_config.yaml, grpo_config.yaml
data/raw/           raw GSM8K snapshot (gitignored)
data/processed/     val / sft_train / grpo_train / test .jsonl + split_ledger.json (gitignored)
src/utils/          runtime.py (MPS env, device + dtype resolution), io.py
src/data/           prepare_data.py
src/evaluation/     answer_extractor.py, metrics.py, generation.py, evaluate.py, compare.py
src/rewards/        format_reward.py, accuracy_reward.py
src/training/       train_sft.py, sft_audit.py, train_grpo.py, common.py
tests/              offline unit tests (fake tokenizer + fake dataset loader)
reports/            *_summary.json, audits and train summaries (tracked); *.jsonl per-example dumps (ignored)
checkpoints/        adapters and merged weights (gitignored)
```

`data/raw/`, `data/processed/` and `checkpoints/` are intentionally gitignored, so the repo carries no datasets or
model weights. You rebuild the data locally with `uv run python -m src.data.prepare_data` (see Phase 1). The
checkpoints are produced by the training scripts.

## Precision and MPS guardrails

- **Device:** `resolve_device()` picks `mps`, then `cuda`, then `cpu`, so every CLI degrades gracefully off
  Apple Silicon.
- **Default dtype:** `torch.bfloat16 if torch.cuda.is_available() else torch.float32`, so local MPS runs in
  FP32.
- **fp16 is off by default.** `bf16` is set to `torch.cuda.is_available()`, which overrides TRL 1.x's "bf16 on
  by default".
- **OOM recovery:** `train_grpo.py --dtype {float32,float16,bfloat16}` changes the weight dtype only. AMP stays
  off.
- **MPS watermarks:** every entry point sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` and
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.0` *before* importing torch. It uses `setdefault`, so values you export
  yourself win.
- **Data loading:** `dataloader_num_workers=0` and `dataloader_pin_memory=False` are set for both trainers.

## Pipeline

### Phase 1: data and split ledger

```bash
uv run python -m src.data.prepare_data
```

This loads `openai/gsm8k` (`main`) and shuffles `train` with `seed=42`. It then writes disjoint splits:
`val.jsonl` [0:300], `sft_train.jsonl` [300:2300] and `grpo_train.jsonl` [2300:7473]. `test.jsonl` holds the
untouched 1,319 test rows. The resulting split counts (also recorded in `data/processed/split_ledger.json`):

| Split | Rows |
| :--- | ---: |
| `val` | 300 |
| `sft_train` | 2,000 |
| `grpo_train` | 5,173 |
| `test` | 1,319 |

The script also strips `<<...>>` calculator markers and takes `gold_answer` from after `####` (commas
removed). Every record uses the shared `<think></think>` / `<answer></answer>` system prompt. Record schemas:

- SFT: `{"messages": [system, user, assistant]}`
- val / grpo_train / test: `{"prompt": [system, user], "gold_answer": "..."}`

The script fails if any question appears in two training splits.

### Phase 2: baseline evaluation

```bash
uv run python -m src.evaluation.evaluate --name baseline_smoke --limit 20 --no-sampling   # quick check first
uv run python -m src.evaluation.evaluate --name baseline              # -> reports/baseline_eval.jsonl + baseline_summary.json
```

Metrics:

- Greedy EM at T=0.0 (flexible parse, plus a strict-format variant).
- Pass@1 and Pass@4 from 4 samples at T=0.7 (unbiased estimator). Sampling uses plain temperature, so Qwen's
  default top_p, top_k and repetition_penalty don't affect it.
- Format compliance %, conditional accuracy and the format-valid-but-wrong rate.
- Mean completion length (overall, correct and incorrect) and `clipped_ratio`.
- Wall time and peak memory.

### Phase 3: Stage 1 SFT

```bash
uv run python -m src.training.train_sft --audit-only    # hard gate: -100 prompt masking + <|im_end|> after </answer>
uv run python -m src.training.train_sft                 # audit -> train -> save adapter -> merge -> 10-row sanity check
uv run python -m src.evaluation.evaluate --name sft_val --data data/processed/val.jsonl \
    --adapter ./checkpoints/qwen-gsm8k-sft --no-sampling --min-format-compliance 0.9   # phase exit gate
```

- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on q/k/v/o/gate/up/down projections.
- **SFTConfig:** `max_length=1024`, `learning_rate=2e-4` (cosine), 2 epochs, batch 4 × grad-accum 4.
  `bf16=torch.cuda.is_available()`, `output_dir=./checkpoints/qwen-gsm8k-sft`.
- **Trainer:** `SFTTrainer(train_dataset=..., processing_class=tokenizer, peft_config=...)`.
- **Label masking:** each `messages` record is tokenized in [sft_audit.py](src/training/sft_audit.py). Prompt
  tokens get the label `-100`; the assistant turn and its `<|im_end|>` keep active labels.
- **Audit:** before training, the audit decodes the first real dataloader batch. It fails if prompt tokens are
  not masked, if no labels are active, or if `<|im_end|>` is missing, masked, or not directly after
  `</answer>`. The result is written to `reports/sft_label_audit.json`.
- **Merge:** `merge_and_unload()` writes `./checkpoints/qwen-gsm8k-sft-merged`. Then 10 `val.jsonl` prompts are
  greedy-decoded with the unmerged adapter and with the merged checkpoint. The script exits non-zero if format
  validity or extracted answers differ (see `reports/sft_merge_sanity.json`).
- **Other modes:** `--merge-only` re-merges an existing adapter, and `--sanity-only` re-runs only the check.

### Phase 4: Stage 2 GRPO

```bash
uv run python -m src.training.train_grpo --max-steps 20   # smoke test: no OOM + non-zero group reward variance
uv run python -m src.training.train_grpo                  # full run, max_steps=300
```

Optional ablation (not required before Phase 5): a reference-free run (`beta=0.0` / `ref_model=None`). Give it
its own `--output-dir` so it doesn't overwrite the main GRPO adapter. Its summary goes to
`reports/qwen-gsm8k-grpo-reference-free_train_summary.json`.

```bash
uv run python -m src.training.train_grpo --reference-free --output-dir ./checkpoints/qwen-gsm8k-grpo-reference-free
```

- **Policy:** `./checkpoints/qwen-gsm8k-sft-merged` plus a fresh LoRA adapter with the same settings as SFT.
- **Rewards:**
  - `format_reward`: +0.2 for a valid, non-empty `<think>…</think><answer>…</answer>`.
  - `accuracy_reward`: +1.0 via `math_verify`, with a `|pred − gold| < 1e-5` fallback.
- **GRPOConfig:** `learning_rate=1e-6`, batch 1 × grad-accum 4, `num_generations=4`,
  `max_completion_length=512`, `beta=0.04`, `logging_steps=10`, `save_steps=50`, `scale_rewards="group"`,
  `loss_type="dapo"`, `epsilon=0.2`,
  `output_dir=./checkpoints/qwen-gsm8k-grpo`.
- **Prompt length:** `max_prompt_length=512` is enforced by dropping longer prompts, because TRL 1.x removed the
  config field.
- **Reward variance monitor:** a callback warns when `frac_reward_zero_std` is ≥ 0.9. The run exits non-zero if
  every logged group had zero reward variance. A summary goes to `reports/grpo_train_summary.json`.

### Phase 5: final evaluation and comparison

```bash
uv run python -m src.evaluation.evaluate --name sft  --adapter ./checkpoints/qwen-gsm8k-sft
uv run python -m src.evaluation.evaluate --name grpo --model ./checkpoints/qwen-gsm8k-sft-merged \
    --adapter ./checkpoints/qwen-gsm8k-grpo
uv run python -m src.evaluation.compare diff reports/sft_eval.jsonl reports/grpo_eval.jsonl --labels SFT GRPO \
    --output reports/sft_vs_grpo_changes.jsonl
uv run python -m src.evaluation.compare table reports/baseline_summary.json reports/sft_summary.json \
    reports/grpo_summary.json --labels Base SFT GRPO
```

**Post-cleanup reproduction (not part of the main path):** after `./checkpoints/qwen-gsm8k-sft-merged` has been
deleted (see [Safe cleanup order](#safe-cleanup-order)), you can still evaluate GRPO. The base model plus both
adapters, merged in order, rebuild the same weights:

```bash
uv run python -m src.evaluation.evaluate --name grpo --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter ./checkpoints/qwen-gsm8k-sft --adapter ./checkpoints/qwen-gsm8k-grpo
```

## Results & Timing

All evaluations run locally on **32 GB Apple Silicon (MPS, FP32 by default; note `dtype` in summaries if overridden)** using `Qwen/Qwen2.5-1.5B-Instruct` (`uv run python -m src.evaluation.evaluate`). Evaluation summaries are isolated by `--name` under `reports/<name>_summary.json`. Training summaries are written to `reports/sft_train_summary.json` and `reports/grpo_train_summary.json` (`train_sft.py` uses a fixed path that smoke/ablation runs can overwrite). Saved metric rates are fractions in `[0, 1]`; multiply by 100 for percentages.

- **Baseline:** `Qwen/Qwen2.5-1.5B-Instruct` (greedy T=0 + 4 samples T=0.7) · `reports/baseline_summary.json`
- **SFT:** LoRA `r=16, alpha=32` (2K GSM8K, 2 epochs; eval on test 1,319) · `reports/sft_summary.json` + `sft_train_summary.json`
- **GRPO:** `beta=0.04`, `G=4`, `loss_type=dapo`, `epsilon=0.2`, `scale_rewards=group`, `lr=1e-6`, fresh LoRA `r=16` (300 steps) · `reports/grpo_summary.json` + `grpo_train_summary.json`

### Accuracy & Format Compliance

| Metric | JSON Key | Baseline | SFT | GRPO |
| :--- | :--- | :---: | :---: | :---: |
| Greedy EM (Flexible) | `greedy.greedy_em` | — | — | — |
| Greedy EM (Strict XML) | `greedy.greedy_em_strict` | — | — | — |
| Pass@1 (T=0.7, Flex) | `sampled.pass@1` | — | — | — |
| Pass@4 (T=0.7, Flex) | `sampled.pass@4` | — | — | — |
| Format Compliance | `greedy.format_compliance` | — | — | — |
| Cond. Acc. / Valid | `greedy.conditional_accuracy` | — | — | — |
| Valid Format, Wrong / All* | `greedy.format_valid_but_wrong_rate` | — | — | — |

### Length, Truncation, Memory & Wall Time

| Metric | Source / Key | Baseline | SFT | GRPO |
| :--- | :--- | :---: | :---: | :---: |
| Avg Tokens All | `greedy.mean_completion_length` | — | — | — |
| Avg Tokens Correct (Flex)* | `greedy.mean_length_correct` | — | — | — |
| Avg Tokens Incorrect (Flex)* | `greedy.mean_length_incorrect` | — | — | — |
| Clipped Ratio (512 new tokens) | `greedy.clipped_ratio` | — | — | — |
| End-of-Run MPS Mem (GB)* | `run.peak_memory_gb` / `peak_memory_gb` | — | — | — |
| Eval Wall Time (incl. load)* | `run.wall_time_sec` | — | — | — |
| Train Wall Time (`trainer.train()`) | `wall_time_sec` (`*_train_summary.json`) | N/A | — | — |

*\*Footnotes: (1) `Valid Format, Wrong / All` uses all test questions as the denominator, not only format-valid ones. (2) `Avg Tokens Correct/Incorrect` use flexible correctness on greedy completions only. (3) MPS memory is a single end-of-run `driver_allocated_memory()` reading (not a true high-water mark). (4) Eval wall time includes model loading and adapter merging (greedy + 4x sampled over 1,319 test questions); train wall time covers `trainer.train()` only.*

### Reproducing & Populating This Table

See [Pipeline](#pipeline) for the smoke checks and gates to run before each full job.

```bash
# Phase 1: Data
uv run python -m src.data.prepare_data

# Phase 2: Baseline (test set)
uv run python -m src.evaluation.evaluate --name baseline

# Phase 3: LoRA SFT (audit -> train -> merge -> sanity check) + val gate (not a table row)
uv run python -m src.training.train_sft --config configs/sft_config.yaml
uv run python -m src.evaluation.evaluate --name sft_val --data data/processed/val.jsonl \
    --adapter ./checkpoints/qwen-gsm8k-sft --no-sampling --min-format-compliance 0.9

# Phase 4: GRPO
uv run python -m src.training.train_grpo --config configs/grpo_config.yaml

# Phase 5: Final test-set evals (these populate the tables)
uv run python -m src.evaluation.evaluate --name sft --adapter ./checkpoints/qwen-gsm8k-sft
uv run python -m src.evaluation.evaluate --name grpo --model ./checkpoints/qwen-gsm8k-sft-merged \
    --adapter ./checkpoints/qwen-gsm8k-grpo
```

## Safe cleanup order

1. **First,** prune the intermediate `checkpoint-*` folders inside `./checkpoints/qwen-gsm8k-sft/` and
   `./checkpoints/qwen-gsm8k-grpo/`. These come from `save_strategy=epoch` / `save_steps=50`. Keep the final
   adapter files at the top level of each directory.
2. **Only after** GRPO has finished *and* the final `test.jsonl` metrics are logged
   (`reports/{baseline,sft,grpo}_summary.json` committed, W&B synced), do the following:
   - Re-run `uv run python -m src.training.train_sft --sanity-only`.
   - Then delete `./checkpoints/qwen-gsm8k-sft-merged`.
3. **Keep** the cached base model, `./checkpoints/qwen-gsm8k-sft` and `./checkpoints/qwen-gsm8k-grpo`. Together
   they fully reconstruct every checkpoint (see the stacked `--adapter` command above).

## Deviations from the reference spec

- **Packaging:** `pyproject.toml` + `uv` instead of `requirements.txt`. Checkpoints use the spec's
  `./checkpoints/qwen-gsm8k-*` names rather than `checkpoints/sft|grpo/`.
- **SFT masking:** labels are built explicitly (prompt = `-100`) instead of relying on TRL's
  `assistant_only_loss`. Qwen2.5's chat template has no generation markers, so `assistant_only_loss` cannot be
  used here. TRL 1.x keeps a provided `labels` column as-is.
- **`processing_class`:** this is a `SFTTrainer` / `GRPOTrainer` argument in TRL, not an `SFTConfig` field, so
  it is passed to the trainers.
- **GRPO `ref_model`:** TRL 1.x's `GRPOTrainer` has no `ref_model` argument. With PEFT and `beta=0.04`, the
  frozen reference is the SFT-merged model with the adapter disabled. That is the same weights as the spec's
  reference copy, without allocating a second model. `--reference-free` (`beta=0.0`) loads no reference model.
- **GRPO `max_prompt_length`:** removed from `GRPOConfig` in TRL 1.x, so it is enforced by filtering the dataset.
- **Model loading:** Transformers 5 uses `from_pretrained(..., dtype=...)` instead of `torch_dtype=`.
- **`math_verify` argument order:** `math_verify.verify` is called as `verify(gold, pred)`, the order its
  documentation specifies.
- **Answer correctness:** reported in two modes, *flexible* (fair to the unformatted base model) and *strict*
  (requires valid format; this matches the GRPO reward).
