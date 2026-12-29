# gsm8k-llm-posttraining

This project post-trains `Qwen/Qwen2.5-1.5B-Instruct` on GSM8K using four building blocks:

- **Baseline:** the unmodified `Qwen/Qwen2.5-1.5B-Instruct` model, evaluated as-is.
- **SFT (Supervised Fine-Tuning):** standard LoRA with teacher forcing on cleaned, human-written GSM8K worked solutions.
- **RFT (Rejection-sampling Fine-Tuning):** standard LoRA with teacher forcing on the base model's own sampled
  solutions, keeping only those with valid XML and a correct answer.
- **GRPO (Group Relative Policy Optimization):** reinforcement learning with deterministic math rewards (on-policy
  rollouts graded by Python verifiers).

It compares three iterations, with a fourth planned as future work:

1. **Baseline → SFT → GRPO** (completed): GRPO on top of the merged SFT weights.
2. **Baseline → RFT → GRPO** (GRPO v1 complete; GRPO v2 pending): GRPO on top of the merged RFT weights.
3. **Baseline → GRPO** (planned): GRPO directly on the base model, with no supervised warm-start.
4. **Scaled-up GRPO on a CUDA GPU** (future work, out of scope): larger rollout groups and batches in `bfloat16`.

The project measures whether each stage improves format compliance and math accuracy against an unmodified
baseline. The target hardware is a single **32 GB Apple Silicon Mac (MPS)**. The stack is plain PyTorch +
Transformers + TRL + PEFT. It deliberately does **not** use QLoRA, bitsandbytes, unsloth, vLLM, or multi-node
RL orchestration.

| Checkpoint | Artifact |
| :--- | :--- |
| Baseline | `Qwen/Qwen2.5-1.5B-Instruct` (HF cache) |
| SFT | LoRA adapter `./checkpoints/qwen-gsm8k-sft` (+ temporary merged copy `./checkpoints/qwen-gsm8k-sft-merged`) |
| GRPO | LoRA adapter `./checkpoints/qwen-gsm8k-grpo`, trained on top of the merged SFT weights |
| RFT | LoRA adapter `./checkpoints/qwen-gsm8k-rft` (+ merged `./checkpoints/qwen-gsm8k-rft-merged`), trained on 1,703 rejection-sampled long-trace examples (mean ~146 tokens) |
| RFT-GRPO v1 | LoRA adapter `./checkpoints/qwen-gsm8k-rft-grpo`, trained on top of `./checkpoints/qwen-gsm8k-rft-merged` |
| RFT-GRPO v2 (pending) | LoRA adapter `./checkpoints/qwen-gsm8k-rft-grpo-v2` (`configs/grpo_v2_config.yaml`), trained on top of `./checkpoints/qwen-gsm8k-rft-merged` |
| Baseline-GRPO (planned) | Not yet trained (GRPO with a fresh LoRA directly on `Qwen/Qwen2.5-1.5B-Instruct`) |

## Results

All evaluations run locally on **32 GB Apple Silicon (MPS, FP32 by default; note `dtype` in summaries if overridden)** using `Qwen/Qwen2.5-1.5B-Instruct` (`uv run python -m src.evaluation.evaluate`). Evaluation summaries are isolated by `--name` under `reports/<name>_summary.json`. Training summaries are written to `reports/sft_train_summary.json` and `reports/grpo_train_summary.json` (`train_sft.py` uses a fixed path that RFT, smoke and ablation runs can overwrite; see the Iteration 2 commands under [Reproducing & Populating These Tables](#reproducing--populating-these-tables)). Saved metric rates are fractions in `[0, 1]`; multiply by 100 for percentages.

Results are organized into iterations that share the same baseline, evaluation protocol, and metric definitions. Iterations 3 and 4 have no results yet.

### Iteration 1: Baseline → SFT → GRPO (Completed)

- **Baseline:** `Qwen/Qwen2.5-1.5B-Instruct` (greedy T=0 + 4 samples T=0.7) · `reports/baseline_summary.json`
- **SFT:** LoRA `r=16, alpha=32` (2K GSM8K, 2 epochs; eval on test 1,319) · `reports/sft_summary.json` + `sft_train_summary.json`
- **GRPO:** `beta=0.04`, `G=4`, `loss_type=dapo`, `epsilon=0.2`, `scale_rewards=group`, `lr=1e-6`, fresh LoRA `r=16` (300 steps), trained before the accuracy reward was format-gated · `reports/grpo_summary.json` + `grpo_train_summary.json`

#### Summary Table

| Metric | Baseline | SFT | GRPO |
| :--- | :---: | :---: | :---: |
| Greedy Exact Match (Flexible) | 66.6% | 58.8% | 58.6% |
| Greedy Exact Match (Strict XML) | 58.6% | 58.8% | 58.6% |
| Format Compliance | 87.5% | 99.8% | 99.8% |
| Conditional Accuracy | 67.0% | 59.0% | 58.7% |
| Format-Valid but Wrong* | 28.9% | 40.9% | 41.2% |
| Pass@1 (T=0.7, Flex) | 60.5% | 50.9% | 50.9% |
| Pass@4 (T=0.7, Flex) | 84.6% | 77.6% | 77.0% |
| Avg Tokens (All) | 155.0 | 99.5 | 100.0 |
| Clipped Ratio (512 new tokens) | 0.5% | 0.2% | 0.2% |
| End-of-Run MPS Memory (GB)* | 9.8 | 9.8 | 9.8 |
| Train Wall Time (h)* | N/A | 1.60 | 1.28 |
| Eval Wall Time (h)* | 3.48 | 2.40 | 2.50 |

*\*Footnotes: (1) `Format-Valid but Wrong` uses all test prompts as the denominator, not only format-valid ones. (2) MPS memory is a single end-of-run `driver_allocated_memory()` reading (not a true high-water mark). (3) Train wall time covers `trainer.train()` only; eval wall time includes model loading and adapter merging (greedy + 4x sampled over 1,319 test questions).*

#### Takeaway (SFT vs GRPO)

- **Format improved, Greedy Exact Match stayed flat:** SFT and GRPO pushed Format Compliance from 87.5% to 99.8%, but Greedy Exact Match (Strict XML) barely moved (58.6% → 58.8% → 58.6%).
- **GRPO was a near-no-op over SFT:** a per-question greedy diff (`reports/sft_vs_grpo_changes.jsonl`) found 5 fixes vs. 8 regressions across 1,319 prompts (net −3).
- **Likely causes (to be tested, not yet proven):**
  1. **The "terse data trap" in SFT:** short human-written rationales cut outputs from 155.0 to 99.5 tokens. This pushed the model into an off-policy, compressed style, and flexible Greedy Exact Match fell from 66.6% to 58.6%.
  2. **Conservative GRPO step size:** `lr=1e-6` over 300 steps left the policy close to SFT.

### Iteration 2: Baseline → RFT → GRPO (GRPO v1 Complete; GRPO v2 Pending)

- **Baseline:** shared with Iteration 1 · `reports/baseline_summary.json`
- **RFT:** the base model answered each of the 2,000 SFT training questions 4 times (T=0.7), and the first answer with valid XML and the correct result was kept. This gave 1,703 examples in the model's own style (~146 tokens on average, longer than the human-written solutions), which trained a LoRA adapter with the same SFT config (`r=16, alpha=32`, 2 epochs).
- **GRPO v1:** same GRPO hyperparameters as Iteration 1 but with the format-gated accuracy reward, using a fresh LoRA on top of `./checkpoints/qwen-gsm8k-rft-merged` (300 steps) · `reports/rft_grpo_summary.json` + `rft_grpo_train_summary.json`
- **GRPO v2 — Pending (overnight run):** `configs/grpo_v2_config.yaml` raises `lr` 5× to `5e-6`, lowers `beta` to `0.01` and extends training to `max_steps=800` (DAPO, `G=4` unchanged), with a fresh LoRA on top of `./checkpoints/qwen-gsm8k-rft-merged` → `./checkpoints/qwen-gsm8k-rft-grpo-v2`

#### Summary Table

| Metric | Baseline | RFT | GRPO v1 (DAPO, lr=1e-6, beta=0.04, max_steps=300) | GRPO v2 (DAPO, lr=5e-6, beta=0.01, max_steps=800) |
| :--- | :---: | :---: | :---: | :---: |
| Greedy Exact Match (Flexible) | 66.6% | 68.2% | 68.9% | Pending |
| Greedy Exact Match (Strict XML) | 58.6% | 68.2% | 68.9% | Pending |
| Format Compliance | 87.5% | 99.4% | 99.5% | Pending |
| Conditional Accuracy | 67.0% | 68.6% | 69.2% | Pending |
| Format-Valid but Wrong* | 28.9% | 31.2% | 30.6% | Pending |
| Pass@1 (T=0.7, Flex) | 60.5% | 67.3% | 67.3% | Pending |
| Pass@4 (T=0.7, Flex) | 84.6% | 85.7% | 84.6% | Pending |
| Avg Tokens (All) | 155.0 | 156.0 | 157.7 | Pending |
| Clipped Ratio (512 new tokens) | 0.5% | 0.6% | 0.5% | Pending |
| End-of-Run MPS Memory (GB)* | 9.8 | 9.8 | 9.8 | Pending |
| Train Wall Time (h)* | N/A | 1.66 | 2.00 | Pending |
| Eval Wall Time (h)* | 3.48 | 3.59 | 3.55 | Pending |

*\*Footnotes (1)–(3) from Iteration 1 apply. RFT training: 5,991.9 s, 2 epochs / 214 steps, final `train_loss` 0.1609, `mean_token_accuracy` 0.9521. GRPO v1 training: 7,204.0 s, 300 steps.*

- **RFT lifted strict accuracy without compressing outputs:** strict Greedy Exact Match rose from 58.6% to 68.2% (flexible and strict both round to 68.2%: `0.6823` vs `0.6816`, one prompt apart). Format Compliance reached 99.4% while completions stayed at the base model's natural length (~156 tokens), consistent with the terse-data hypothesis from Iteration 1.
- **GRPO v1 did not meaningfully improve on the RFT-merged starting point:** strict Greedy Exact Match moved 68.2% → 68.9% (899 → 909 of 1,319 prompts), and flexible Pass@4 slipped 85.7% → 84.6%. GRPO v2 tests whether the conservative v1 step size (`lr=1e-6`, `beta=0.04`, 300 steps) was the bottleneck.
- **Strict sampled companions (Baseline → RFT → GRPO v1):** `pass@1_strict` 41.9% → 67.1% → 67.1%, `pass@4_strict` 75.4% → 85.6% → 84.6%, `sampled_format_compliance` 66.8% → 99.1% → 99.2%.

### Iteration 3: Baseline → GRPO (Planned)

GRPO with a fresh LoRA directly on `Qwen/Qwen2.5-1.5B-Instruct` (no supervised warm-start), using the same GRPO hyperparameters and format-gated rewards as Iteration 2. Not yet run; no results.

### Iteration 4: Scaled-Up GRPO on CUDA (Future Work, Out of Scope)

A higher-scale GRPO configuration is planned as a next-stage experiment. It has **not** been run in this repository, and no results are claimed for it:

- **GRPO config:** `loss_type=dapo`, `num_generations=16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `num_train_epochs=4`, `learning_rate=5e-6`, LoRA `r=32`.
- **Compute upgrade:** a dedicated CUDA GPU (e.g. A100 or L40S) running in `bfloat16`, instead of the 32 GB MacBook Air's MPS in `float32`. This makes 16 rollouts per prompt and many more optimizer updates practical within a reasonable wall-clock budget.
- **Why:** with `G=4`, GRPO v1 often produced groups where every rollout got the same reward, which leaves no learning signal (`frac_reward_zero_std` in `reports/rft_grpo_train_summary.json` ranged from 0.2 to 0.9 across the 30 logged steps, median 0.6). A 4× larger group makes such all-same-reward groups much less likely. Together with more steps, this is expected to materially improve results over the MPS-scale runs above.

### Evaluation Protocol (1 Greedy + 4 Sampled)

For each of the 1,319 GSM8K test prompts, the evaluator runs 5 generations in total (1,319 × 5 = 6,595 model generations per full eval):

- **1 Greedy Pass (`T=0.0`):** Deterministic decoding that always picks the highest-probability next token at each step. Used for the headline, reproducible metrics (Greedy Exact Match and greedy format compliance).
- **4 Sampled Rollouts (`T=0.7`):** Stochastic decoding with moderate randomness that produces 4 independent reasoning paths per prompt. Used to measure output consistency/variance, upper-bound reasoning (Pass@k), and format fragility under sampling (e.g., baseline format compliance drops from 87.5% greedy to 66.8% sampled).

`--no-sampling` skips the 4 sampled rollouts and runs only the 1× greedy pass. It is used for quick validation gates such as `sft_val`.

### Metric Definitions

1. **Greedy Exact Match (Flexible) (`greedy.greedy_em`)**
   * **What it measures:** Out of all 1,319 test questions, what percentage of the model's single deterministic (greedy, T=0.0) answers match the ground truth when using a flexible fallback extractor (credits the right math answer even if the surrounding XML formatting isn't textbook)?
   * **Formula:**
     $$\text{Greedy Exact Match (Flexible)} = \frac{\text{Right Answer (Any Format)}}{\text{Total Test Questions (1,319)}}$$
   * **Baseline (1,319 questions):** **66.6%**.
     *This tells you: "Ignoring strict formatting rules, the model gets the right math answer on ~66.6% of problems on its first greedy shot."*

2. **Greedy Exact Match (Strict XML) (`greedy.greedy_em_strict`)**
   * **What it measures:** Out of all 1,319 test questions, what percentage of the model's greedy (T=0.0) answers both followed the exact required XML format and gave the right math answer?
   * **Formula:**
     $$\text{Greedy Exact Match (Strict XML)} = \frac{\text{Valid Format AND Right Answer}}{\text{Total Test Questions (1,319)}}$$
   * **Baseline (1,319 questions):** **58.6%**.
     *This tells you: "The ~8-point drop from Greedy Exact Match (Flexible) shows some completions got the right math answer without strictly adhering to the required schema."*

3. **Format Compliance (`greedy.format_compliance`)**
   * **What it measures:** Out of all 1,319 test questions, what percentage of the model's greedy completions successfully followed the required XML output structure—regardless of whether the math answer was right or wrong?
   * **Formula:**
     $$\text{Format Compliance} = \frac{\text{All Valid Format Responses}}{\text{Total Test Questions (1,319)}}$$
   * **Baseline (1,319 questions):** **87.5%**.
     *This tells you: "About 87.5% of the model's deterministic outputs followed the required schema."*

4. **Conditional Accuracy (`greedy.conditional_accuracy`)**
   * **What it measures:** Out of **only the responses that followed the valid XML format**, what percentage got the math answer right?
   * **Formula:**
     $$\text{Conditional Accuracy} = \frac{\text{Valid Format AND Right Answer}}{\text{All Valid Format Responses}} = \frac{\text{Greedy Exact Match (Strict XML)}}{\text{Format Compliance}}$$
   * **Baseline (1,319 questions):** 58.6% / 87.5% = **67.0%**.
     *This tells you: "When the model obeys the schema, it gets the right answer ~67% of the time."*

5. **Format-Valid but Wrong (`greedy.format_valid_but_wrong_rate`)**
   * **What it measures:** Out of **all 1,319 test prompts** (not just the format-valid ones), what percentage followed the valid XML format perfectly, *yet still gave the wrong math answer*?
   * **Formula:** `valid_xml_and_wrong / total_prompts`
     $$\text{Format-Valid but Wrong} = \frac{\text{Valid XML AND Wrong Answer}}{\text{Total Test Prompts (1,319)}}$$
     This equals `format_compliance - greedy_em_strict` (Format Compliance − Greedy Exact Match (Strict XML)) only because strict exact matches are a subset of valid-XML outputs. The shortcut does **not** hold for Greedy Exact Match (Flexible), which also credits outputs with broken XML.
   * **Baseline (1,319 prompts):** 87.5% − 58.6% = **28.9%**.
     *This tells you: "Roughly 29% of the test set are math/reasoning errors rather than formatting failures."*

6. **Pass@1 (T=0.7, Flex) (`sampled.pass@1`)**
   * **What it measures:** When sampling 4 candidate completions per prompt at temperature `0.7`, the unbiased estimated probability that a single sampled completion gets the right answer (flexible parse).
   * **Formula:**
     $$\text{Pass@1} = \mathbb{E}\left[1 - \frac{\binom{n - c}{1}}{\binom{n}{1}}\right] = \frac{c}{n} \quad (n = 4)$$
   * **Baseline (1,319 questions):** **60.5%**.
     *This tells you: "A single stochastic sample at T=0.7 is slightly less accurate than greedy decoding (66.6%)."*

7. **Pass@4 (T=0.7, Flex) (`sampled.pass@4`)**
   * **What it measures:** When sampling 4 candidate completions per prompt at temperature `0.7`, the percentage of test questions where **at least one** of the 4 samples gets the right answer (flexible parse).
   * **Formula:**
     $$\text{Pass@4} = \mathbb{E}\left[1 - \frac{\binom{n - c}{4}}{\binom{n}{4}}\right] \quad (n = 4)$$
   * **Baseline (1,319 questions):** **84.6%**.
     *This tells you: "The jump from 60.5% (Pass@1) to 84.6% (Pass@4) suggests the base model has latent reasoning headroom that RL methods such as GRPO aim to exploit."*

### Metric Behavior Examples (GSM8K Gold = 42)

**Prompt:** *A store has 50 apples, sells 15, and receives a shipment of 7. How many apples does it have now?*
**Ground Truth:** `42`

- **Case 1 — Valid XML + right answer:** `<think>50 - 15 = 35 apples left. Then 35 + 7 = 42 apples.</think><answer>42</answer>`
  Passes **Greedy Exact Match (Flexible)**, **Greedy Exact Match (Strict XML)**, and **Format Compliance**.
- **Case 2 — Valid XML + wrong answer:** `<think>50 - 15 = 34. Then 34 + 7 = 41.</think><answer>41</answer>`
  Passes **Format Compliance**, fails both **Greedy Exact Match (Flexible)** and **Greedy Exact Match (Strict XML)**, and counts toward **Format-Valid but Wrong**.
- **Case 3 — Missing/broken XML + right answer:** `First, 50 - 15 = 35. Then 35 + 7 = 42. Therefore, the store has 42 apples.`
  Passes **Greedy Exact Match (Flexible)** (fallback extractor pulls `42`), but fails **Greedy Exact Match (Strict XML)** and **Format Compliance**.
- **Case 4 — Missing/broken XML + wrong answer:** `First, 50 - 15 = 34. Then 34 + 7 = 41. Therefore, the store has 41 apples.`
  Fails **Greedy Exact Match (Flexible)**, **Greedy Exact Match (Strict XML)**, and **Format Compliance**. Excluded from **Conditional Accuracy** and does not count toward **Format-Valid but Wrong**.

| Metric | Valid XML + right answer (`<answer>42</answer>`) | Valid XML + wrong answer (`<answer>41</answer>`) | Missing/broken XML + right answer (`...42 apples.`) | Missing/broken XML + wrong answer (`...41 apples.`) |
| :--- | :---: | :---: | :---: | :---: |
| Greedy Exact Match (Flexible) | **PASS** | FAIL | **PASS** | FAIL |
| Greedy Exact Match (Strict XML) | **PASS** | FAIL | FAIL | FAIL |
| Format Compliance | **PASS** | **PASS** | FAIL | FAIL |
| Conditional Accuracy | Contributes to numerator | Contributes to denominator | Excluded (not format-valid) | Excluded (not format-valid) |
| Format-Valid but Wrong | No | **YES** | No | No |
| Pass@1 (T=0.7, Flex) | Counts as a correct sample | Counts as an incorrect sample | Counts as a correct sample | Counts as an incorrect sample |
| Pass@4 (T=0.7, Flex) | Prompt passes | Passes only if another sample is right | Prompt passes | Passes only if another sample is right |

### Reproducing & Populating These Tables

See [Pipeline](#pipeline) for the smoke checks and gates to run before each full job.

```bash
# Iteration 1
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

# Iteration 2: RFT data -> RFT (LoRA SFT on rft_train.jsonl) -> RFT eval
uv run python -m src.data.build_rft_data
uv run python -m src.training.train_sft --train-file data/processed/rft_train.jsonl \
    --output-dir ./checkpoints/qwen-gsm8k-rft --merged-dir ./checkpoints/qwen-gsm8k-rft-merged
# train_sft.py writes fixed sft_* report paths: save them as rft_* and restore the Iteration 1 SFT summary
cp reports/sft_train_summary.json reports/rft_train_summary.json
cp reports/sft_label_audit.json reports/rft_label_audit.json
cp reports/sft_merge_sanity.json reports/rft_merge_sanity.json
git checkout HEAD -- reports/sft_train_summary.json
uv run python -m src.evaluation.evaluate --name rft --adapter ./checkpoints/qwen-gsm8k-rft

# Iteration 2: GRPO v1 on top of merged RFT weights -> RFT-GRPO eval
# (train_grpo.py names its summary after the output dir; rename it to reports/rft_grpo_train_summary.json,
#  or rft_grpo_v2_train_summary.json for v2)
uv run python -m src.training.train_grpo --model-path ./checkpoints/qwen-gsm8k-rft-merged \
    --output-dir ./checkpoints/qwen-gsm8k-rft-grpo
uv run python -m src.evaluation.evaluate --name rft_grpo --model ./checkpoints/qwen-gsm8k-rft-merged \
    --adapter ./checkpoints/qwen-gsm8k-rft-grpo

# Iteration 2: GRPO v2 (output_dir comes from the config) -> RFT-GRPO v2 eval
uv run python -m src.training.train_grpo --config configs/grpo_v2_config.yaml \
    --model-path ./checkpoints/qwen-gsm8k-rft-merged
uv run python -m src.evaluation.evaluate --name rft_grpo_v2 --model ./checkpoints/qwen-gsm8k-rft-merged \
    --adapter ./checkpoints/qwen-gsm8k-rft-grpo-v2
```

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

- Greedy Exact Match at T=0.0 (flexible parse, plus a strict-format variant).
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
- **RFT variant (Iteration 2):** `uv run python -m src.data.build_rft_data` samples 4 completions per
  `sft_train.jsonl` prompt from the base model at T=0.7. It keeps the first strict winner per prompt (valid XML,
  correct answer, not clipped) and writes `data/processed/rft_train.jsonl` + `reports/rft_data_summary.json`.
  The same `train_sft.py` then trains on it with `--train-file data/processed/rft_train.jsonl --output-dir
  ./checkpoints/qwen-gsm8k-rft --merged-dir ./checkpoints/qwen-gsm8k-rft-merged`.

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
  Iteration 2 passes `--model-path ./checkpoints/qwen-gsm8k-rft-merged --output-dir ./checkpoints/qwen-gsm8k-rft-grpo`
  instead (GRPO v2 adds `--config configs/grpo_v2_config.yaml` and takes its `output_dir` from that file).
- **Rewards:**
  - `format_reward`: +0.2 for a valid, non-empty `<think>…</think><answer>…</answer>`.
  - `accuracy_reward`: +1.0 via `math_verify`, with a `|pred − gold| < 1e-5` fallback (only when XML format is valid; returns `0.0` otherwise).

  | Outcome | `format_reward` | `accuracy_reward` | Total |
  | :--- | :---: | :---: | :---: |
  | Valid XML + right answer | `+0.2` | `+1.0` | **`1.2`** |
  | Valid XML + wrong answer | `+0.2` | `0.0` | **`0.2`** |
  | Invalid XML (right or wrong) | `0.0` | `0.0` | **`0.0`** |

  The format gate on `accuracy_reward` was added after Iteration 1. That GRPO run credited a correct answer with
  `+1.0` even when the XML was invalid.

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
    reports/grpo_summary.json --labels Baseline SFT GRPO
```

**Post-cleanup reproduction (not part of the main path):** after `./checkpoints/qwen-gsm8k-sft-merged` has been
deleted (see [Safe cleanup order](#safe-cleanup-order)), you can still evaluate GRPO. The base model plus both
adapters, merged in order, rebuild the same weights:

```bash
uv run python -m src.evaluation.evaluate --name grpo --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter ./checkpoints/qwen-gsm8k-sft --adapter ./checkpoints/qwen-gsm8k-grpo
# Iteration 2 equivalent (after ./checkpoints/qwen-gsm8k-rft-merged is deleted)
uv run python -m src.evaluation.evaluate --name rft_grpo --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter ./checkpoints/qwen-gsm8k-rft --adapter ./checkpoints/qwen-gsm8k-rft-grpo
```

## Repository layout

```
configs/            model_config.yaml (shared LoRA block), sft_config.yaml, grpo_config.yaml, grpo_v2_config.yaml
data/raw/           raw GSM8K snapshot (gitignored)
data/processed/     val / sft_train / grpo_train / test / rft_train .jsonl + split_ledger.json (gitignored)
src/utils/          runtime.py (MPS env, device + dtype resolution), io.py
src/data/           prepare_data.py, build_rft_data.py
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

## Safe cleanup order

1. **First,** prune the intermediate `checkpoint-*` folders inside each adapter directory
   (`./checkpoints/qwen-gsm8k-{sft,grpo,rft,rft-grpo,rft-grpo-v2}/`). These come from `save_strategy=epoch` /
   `save_steps` (50, or 200 for GRPO v2).
   Keep the final adapter files at the top level of each directory.
2. **Only after** GRPO has finished *and* the final `test.jsonl` metrics are logged
   (`reports/{baseline,sft,grpo}_summary.json` committed, W&B synced), do the following:
   - Re-run `uv run python -m src.training.train_sft --sanity-only`.
   - Then delete `./checkpoints/qwen-gsm8k-sft-merged`.

   The same rule applies to Iteration 2: delete `./checkpoints/qwen-gsm8k-rft-merged` only after both RFT-GRPO runs
   have finished and `reports/rft_grpo_summary.json` / `reports/rft_grpo_v2_summary.json` are committed.
3. **Keep** the cached base model and every final adapter directory
   (`./checkpoints/qwen-gsm8k-{sft,grpo,rft,rft-grpo,rft-grpo-v2}`).
   Together they fully reconstruct every checkpoint (see the stacked `--adapter` command above).

## Deviations from the reference spec

- **Packaging:** `pyproject.toml` + `uv` instead of `requirements.txt`. Checkpoints use the spec's
  `./checkpoints/qwen-gsm8k-*` names rather than `checkpoints/sft|grpo/`.
- **SFT masking:** labels are built explicitly (prompt = `-100`) instead of relying on TRL's
  `assistant_only_loss`. Qwen2.5's chat template has no generation markers, so `assistant_only_loss` cannot be
  used here. TRL 1.x keeps a provided `labels` column as-is.
- **`processing_class`:** this is a `SFTTrainer` / `GRPOTrainer` argument in TRL, not an `SFTConfig` field, so
  it is passed to the trainers.
- **GRPO `ref_model`:** TRL 1.x's `GRPOTrainer` has no `ref_model` argument. With PEFT and `beta=0.04`, the
  frozen reference is the merged starting model (SFT or RFT) with the adapter disabled. That is the same weights as the spec's
  reference copy, without allocating a second model. `--reference-free` (`beta=0.0`) loads no reference model.
- **GRPO `max_prompt_length`:** removed from `GRPOConfig` in TRL 1.x, so it is enforced by filtering the dataset.
- **Model loading:** Transformers 5 uses `from_pretrained(..., dtype=...)` instead of `torch_dtype=`.
- **`math_verify` argument order:** `math_verify.verify` is called as `verify(gold, pred)`, the order its
  documentation specifies.
- **Answer correctness:** reported in two modes, *flexible* (fair to the unformatted base model) and *strict*
  (requires valid format; this matches the GRPO reward).
