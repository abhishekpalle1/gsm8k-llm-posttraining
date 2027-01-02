# GSM8K LLM Post-Training

Investigated how supervised fine-tuning, rejection sampling, and reinforcement learning affect mathematical reasoning and structured output in `Qwen/Qwen2.5-1.5B-Instruct`.

The pipelines use four building blocks:

- **Base Model:** the unmodified `Qwen/Qwen2.5-1.5B-Instruct` model, evaluated as-is.
- **Supervised Fine-Tuning (SFT):** standard LoRA with teacher forcing on cleaned, human-written GSM8K worked solutions.
- **Rejection-sampling Fine-Tuning (RFT):** standard LoRA with teacher forcing on the base model's own sampled solutions, keeping only those with valid XML and a correct answer.
- **Group Relative Policy Optimization (GRPO):** reinforcement learning with deterministic math rewards (on-policy rollouts graded by Python verifiers).

All completed experiments ran on a single **32 GB Apple Silicon Mac** using PyTorch, Transformers, TRL, and PEFT. The implementation includes deterministic reward verification, training-data audits, checkpoint merge validation, and reproducible evaluation.

Standard SFT raised format compliance from **87.5% to 99.8%** but reduced flexible math accuracy from **66.6% to 58.8%**. Training on the model’s own verified solutions through RFT reversed that decline (**+9.6 pp** strict exact match), and GRPO v2 on top of RFT added another **+4.4 pp**. The final RFT → GRPO v2 pipeline achieved **72.6% strict exact match (+14.0 pp)**, **72.6% flexible exact match (+6.0 pp)**, and **98.9% format compliance** on the held-out 1,319-question GSM8K test set.

**How stages chain (`Base → SFT/RFT → GRPO`):** each supervised stage trains a LoRA adapter on the unmodified base model and merges it back into the base weights; GRPO then trains a **fresh LoRA adapter** on top of that merged model. Each iteration starts fresh from the base model.

## Results

All results below are on the untouched 1,319-question GSM8K test set (`data/processed/test.jsonl`). See [Metrics](#metrics) for the evaluation protocol and metric definitions.

### Headline Comparison (Endpoints vs. Base Model)

| Branch | Greedy Exact Match (Strict XML) | Greedy Exact Match (Flexible) | Format Compliance | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: |
| **Base Model** (`Qwen/Qwen2.5-1.5B-Instruct`) | 58.6% | 66.6% | 87.5% | 155.0 |
| **Iteration 1:** Base → SFT → GRPO | 58.6%<br>(0.0 pp) | 58.6%<br>(−8.0 pp) | 99.8%<br>(+12.3 pp) | 100.0 |
| **Iteration 2:** Base → RFT → GRPO v2 | **72.6%<br>(+14.0 pp)** | **72.6%<br>(+6.0 pp)** | **98.9%<br>(+11.4 pp)** | 173.7 |

### Iteration 1: Base → SFT → GRPO (Completed)

Each delta in parentheses shows the change **from the immediately preceding stage** (SFT vs. Base; GRPO vs. SFT).

- **SFT:** LoRA `r=16, alpha=32` on 2,000 cleaned human-written GSM8K solutions (2 epochs) · `reports/sft_summary.json` + `sft_train_summary.json`
- **GRPO:** `beta=0.04`, `G=4`, `loss_type=dapo`, `epsilon=0.2`, `scale_rewards=group`, `lr=1e-6`, fresh LoRA `r=16` (300 steps), trained before the accuracy reward was format-gated · `reports/grpo_summary.json` + `grpo_train_summary.json`

| Metric | Base Model | SFT *(Δ vs. Base)* | GRPO *(Δ vs. SFT)* |
| :--- | :---: | :---: | :---: |
| Greedy Exact Match (Strict XML) | 58.6% | 58.8% (+0.2 pp) | 58.6% (−0.2 pp) |
| Greedy Exact Match (Flexible) | 66.6% | 58.8% (−7.8 pp) | 58.6% (−0.2 pp) |
| Format Compliance | 87.5% | 99.8% (+12.3 pp) | 99.8% (0.0 pp) |
| Conditional Accuracy | 67.0% | 59.0% (−8.0 pp) | 58.7% (−0.3 pp) |
| Format-Valid but Wrong* | 28.9% | 40.9% (+12.0 pp) | 41.2% (+0.3 pp) |
| Pass@1 (T=0.7, Flex) | 60.5% | 50.9% (−9.6 pp) | 50.9% (0.0 pp) |
| Pass@4 (T=0.7, Flex) | 84.6% | 77.6% (−7.0 pp) | 77.0% (−0.6 pp) |
| Avg Tokens (All) | 155.0 | 99.5 (−55.5) | 100.0 (+0.5) |
| Clipped Ratio (512 new tokens) | 0.5% | 0.2% | 0.2% |
| Train Wall Time (h)* | N/A | 1.60 | 1.28 |
| Eval Wall Time (h)* | 3.48 | 2.40 | 2.50 |

*\*Footnotes: (1) `Format-Valid but Wrong` uses all 1,319 test prompts as the denominator, not only format-valid ones. (2) Train wall time covers `trainer.train()` only; eval wall time includes model loading and adapter merging (greedy + 4× sampled over 1,319 test questions).*

- **Format jumped, accuracy stalled:** SFT pushed Format Compliance from 87.5% to 99.8%, but strict Greedy Exact Match barely moved (58.6% → 58.8% → 58.6%).
- **GRPO was a near-no-op over SFT:** a per-question greedy diff (`reports/sft_vs_grpo_changes.jsonl`) found 5 fixes vs. 8 regressions across 1,319 prompts (net −3).
- **Diagnosis:**
  1. **Training-data distribution mismatch (hypothesis):** after SFT on short human-written rationales, average output length fell from 155.0 to 99.5 tokens and flexible Greedy Exact Match dropped from 66.6% to 58.8% (−7.8 pp). Response length may contribute to the regression, but the experiment does not isolate its effect.
  2. **Conservative GRPO step size (hypothesis):** `lr=1e-6` over 300 steps may have limited the gain over SFT.

### Iteration 2: Base → RFT → GRPO (Completed)

To test the terse-data hypothesis, Iteration 2 starts fresh from the base model—**not** on top of Iteration 1. Each delta in parentheses shows the change **from the immediately preceding stage** (RFT vs. Base; GRPO v1 and GRPO v2 each vs. RFT, since both train on top of the same merged RFT weights).

- **RFT:** sampled 4 responses (T=0.7) from the base model on each of the 2,000 `sft_train` prompts and kept the first valid-XML correct solution. This yielded 1,703 model-generated training examples (~146 tokens mean), trained with the same LoRA SFT config (`r=16, alpha=32`, 2 epochs).
- **GRPO v1:** `loss_type=dapo`, `lr=1e-6`, `beta=0.04`, `max_steps=300` (matching Iteration 1, with format-gated accuracy reward—wrong-XML right answers score `0.0`). Trained as a fresh LoRA on top of the merged RFT weights.
- **GRPO v2:** `loss_type=dapo`, `lr=5e-6`, `beta=0.01`, `max_steps=800` (`configs/grpo_v2_config.yaml`). Compared with v1, it uses a 5× higher learning rate, a 4× weaker KL penalty, and 2.7× more steps; group size (`G=4`), rewards, and training prompts are unchanged. Also trained as a fresh LoRA on top of the same merged RFT weights.

| Metric | Base Model | RFT *(Δ vs. Base)* | GRPO v1 *(Δ vs. RFT)* | GRPO v2 *(Δ vs. RFT)* |
| :--- | :---: | :---: | :---: | :---: |
| Greedy Exact Match (Strict XML) | 58.6% | 68.2% (+9.6 pp) | 68.9% (+0.7 pp) | **72.6% (+4.4 pp)** |
| Greedy Exact Match (Flexible) | 66.6% | 68.2% (+1.6 pp) | 68.9% (+0.7 pp) | **72.6% (+4.4 pp)** |
| Format Compliance | 87.5% | 99.4% (+11.9 pp) | 99.5% (+0.1 pp) | 98.9% (−0.5 pp) |
| Conditional Accuracy | 67.0% | 68.6% (+1.6 pp) | 69.2% (+0.6 pp) | 73.5% (+4.9 pp) |
| Format-Valid but Wrong* | 28.9% | 31.2% (+2.3 pp) | 30.6% (−0.6 pp) | 26.2% (−5.0 pp) |
| Pass@1 (T=0.7, Flex) | 60.5% | 67.3% (+6.8 pp) | 67.3% (0.0 pp) | 70.2% (+2.9 pp) |
| Pass@4 (T=0.7, Flex) | 84.6% | 85.7% (+1.1 pp) | 84.6% (−1.1 pp) | 86.1% (+0.4 pp) |
| Avg Tokens (All) | 155.0 | 156.0 (+1.0) | 157.7 (+1.7) | 173.7 (+17.7) |
| Clipped Ratio (512 new tokens) | 0.5% | 0.6% | 0.5% | 1.1% |
| Train Wall Time (h)* | N/A | 1.66 | 2.00 | 5.90 |
| Eval Wall Time (h)* | 3.48 | 3.59 | 3.55 | 4.13 |

*\*Footnotes (1)–(2) from Iteration 1 apply. RFT training: 5,991.9 s, 2 epochs / 214 steps, final `train_loss` 0.1609, `mean_token_accuracy` 0.9521. GRPO v1 training: 7,204.0 s, 300 steps. GRPO v2 training: 21,228.8 s, 800 steps (~15% of one epoch over the 5,173 `grpo_train` prompts), final KL 0.003.*

- **RFT lifted accuracy without compressing outputs:** strict Greedy Exact Match jumped **+9.6 pp** (58.6% → 68.2%; flexible and strict round identically: `0.6823` vs. `0.6816`, one prompt apart), Format Compliance hit 99.4%, and output length stayed natural (~156 tokens)—supporting the terse-data hypothesis from Iteration 1.
- **GRPO v1 added a small gain (+0.7 pp):** strict Greedy Exact Match moved 68.2% → 68.9% (899 → 909 of 1,319 prompts), while flexible Pass@4 dipped 85.7% → 84.6%. Possible bottlenecks include conservative step size (`lr=1e-6`, `beta=0.04`, 300 steps) and small rollout groups (`G=4`), where `frac_reward_zero_std` in `reports/rft_grpo_train_summary.json` ranged from 0.2 to 0.9 across the 30 logged steps (median 0.6), giving those groups zero within-group reward advantage. These diagnostics do not establish how much either factor limited accuracy.
- **GRPO v2 turned RL into a real gain (+4.4 pp):** strict Greedy Exact Match rose 68.2% → 72.6% (899 → 958 of 1,319 prompts, vs. 909 for v1). The gain came from reasoning, not formatting: Conditional Accuracy rose +4.9 pp and Format-Valid but Wrong fell −5.0 pp, while Format Compliance stayed ~99%. Pass@1 rose +2.9 pp but Pass@4 barely moved (+0.4 pp), so GRPO mainly made the model pick answers it could already reach in 4 samples more reliably, rather than solving new problems. This supports the conservative-step-size hypothesis; because v2 changed learning rate, KL penalty, and step count together, the gain cannot be attributed to any single setting.
- **Costs of v2:** outputs grew ~18 tokens (156.0 → 173.7), the clipped ratio roughly doubled (0.6% → 1.1%), and Format Compliance dipped 0.5 pp. `frac_reward_zero_std` still ranged from 0.2 to 1.0 across the 80 logged steps (median 0.6), so small groups (`G=4`) remain a bottleneck (`reports/rft_grpo_v2_train_summary.json`).
- **Strict sampled metrics (Base → RFT → GRPO v1 / GRPO v2):** `pass@1_strict` 41.9% → 67.1% → 67.1% / 70.1%, `pass@4_strict` 75.4% → 85.6% → 84.6% / 86.1%, `sampled_format_compliance` 66.8% → 99.1% → 99.2% / 99.0%.

### Future Work (Not Yet Run)

- **Iteration 3 — Base → GRPO (future work):** Fresh LoRA trained directly on `Qwen/Qwen2.5-1.5B-Instruct` with no supervised warm-start, using the GRPO v2 hyperparameters (`configs/grpo_v2_config.yaml`) and format-gated rewards, to measure how much of Iteration 2's 72.6% depends on the RFT warm-start.
- **Iteration 4 — Scaled-Up GRPO on CUDA (future work):** `loss_type=dapo`, `num_generations=16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `num_train_epochs=4`, `learning_rate=5e-6`, LoRA `r=32` on a dedicated CUDA GPU (e.g., A100 or L40S) in `bfloat16`. A 4× larger group sharply reduces all-same-reward groups compared with `G=4`.

## Pipeline

### Iteration Flow

All iterations build on the same data splits, base model (`Qwen/Qwen2.5-1.5B-Instruct`), and evaluation pipeline by composing the building blocks below:

| Iteration | Warm-Start | RL Stage | Status |
| :--- | :--- | :--- | :--- |
| **Iteration&nbsp;1** | SFT (human-written solutions) | GRPO (`lr=1e-6`, `beta=0.04`, 300 steps, pre-format-gate) | Completed |
| **Iteration&nbsp;2** | RFT (base-model rejection sampling) | GRPO v1 (format-gated) & GRPO v2 (`lr=5e-6`, `beta=0.01`, 800 steps) | Completed |
| **Iteration&nbsp;3** | None (base model directly) | GRPO v2 settings (format-gated) | Future&nbsp;work |
| **Iteration&nbsp;4** | TBD | Scaled-up GRPO (`G=16`, CUDA `bfloat16`) | Future&nbsp;work |

### Shared Foundations (Data & Evaluation)

- **Data & split ledger (`src/data/prepare_data.py`):** Loads `openai/gsm8k` (`main`), shuffles `train` with `seed=42`, and writes disjoint splits (`data/processed/split_ledger.json`). Strips `<<...>>` calculator markers, extracts `gold_answer` after `####` (commas removed), applies the shared `<think></think>` / `<answer></answer>` system prompt, and fails on any question overlap between training splits.
  - **SFT schema:** `{"messages": [system, user, assistant]}`
  - **val / grpo_train / test schema:** `{"prompt": [system, user], "gold_answer": "..."}`

  | Split | Range | Rows |
  | :--- | :--- | ---: |
  | `val` | `[0:300]` | 300 |
  | `sft_train` | `[300:2300]` | 2,000 |
  | `grpo_train` | `[2300:7473]` | 5,173 |
  | `test` | untouched | 1,319 |

- **Evaluation (`src/evaluation/evaluate.py`):** Evaluates the base model or any adapter checkpoint (`reports/<name>_summary.json`, plus `--limit 20 --no-sampling` for smoke checks). Tracks Greedy Exact Match (flexible and strict XML), Pass@1 and Pass@4 from 4 samples at T=0.7 (plain temperature so Qwen's default `top_p`, `top_k`, and `repetition_penalty` don't apply), format compliance %, conditional accuracy, format-valid-but-wrong rate, mean completion length (overall, correct, incorrect), `clipped_ratio`, wall time, and the recorded end-of-run MPS memory reading.
- **Comparison & post-cleanup evaluation (`src/evaluation/compare.py`):** Produces per-question greedy diffs (`diff`, e.g. `reports/sft_vs_grpo_changes.jsonl`) and side-by-side summary tables (`table`). If merged checkpoints are deleted later, GRPO and RFT-GRPO can still be evaluated from `Qwen/Qwen2.5-1.5B-Instruct` by passing both `--adapter` flags in order (SFT/RFT first, then GRPO).
- **Offline unit tests (`tests/`):** Mocked tests (`uv run pytest`) verify data prep, reward logic, label masking, and evaluation metrics without requiring a GPU or MPS before running multi-hour jobs.

### Building Blocks

- **SFT (`src/training/train_sft.py`):** Runs audit → train → save adapter → merge → 10-row sanity check, followed by the `sft_val` validation gate (`--no-sampling --min-format-compliance 0.9`).
  - **LoRA & config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on q/k/v/o/gate/up/down projections; `max_length=1024`, `learning_rate=2e-4` (cosine), 2 epochs, batch 4 × grad-accum 4, `bf16=torch.cuda.is_available()`, `output_dir=./checkpoints/qwen-gsm8k-sft`, via `SFTTrainer(train_dataset=..., processing_class=tokenizer, peft_config=...)`.
  - **Label masking & audit:** [sft_audit.py](src/training/sft_audit.py) masks prompt tokens to `-100` and keeps the assistant turn and `<|im_end|>` active. Before training, it decodes the first dataloader batch and fails if prompt tokens aren't masked, no labels are active, or `<|im_end|>` is missing, masked, or not directly after `</answer>` (`reports/sft_label_audit.json`).
  - **Merge & sanity check:** `merge_and_unload()` writes `./checkpoints/qwen-gsm8k-sft-merged`, then greedy-decodes 10 `val.jsonl` prompts with both unmerged and merged weights, exiting non-zero on any format or answer mismatch (`reports/sft_merge_sanity.json`). Supports `--audit-only`, `--merge-only`, and `--sanity-only`.

- **RFT (`src/data/build_rft_data.py` + `train_sft.py`):** Samples 4 completions per `sft_train.jsonl` prompt from the base model at T=0.7 and keeps the first strict winner (valid XML, correct answer, not clipped) in `data/processed/rft_train.jsonl` + `reports/rft_data_summary.json`. Reuses `train_sft.py` with the same config to output `./checkpoints/qwen-gsm8k-rft` and `./checkpoints/qwen-gsm8k-rft-merged`.

- **GRPO (`src/training/train_grpo.py`):** Trains a fresh LoRA adapter on top of the iteration's starting model (merged SFT for Iteration 1; merged RFT for Iteration 2; base model for Iteration 3). Smoke-test with `--max-steps 20`; an optional `--reference-free` ablation (`beta=0.0` / `ref_model=None`) writes to its own `--output-dir` and `reports/qwen-gsm8k-grpo-reference-free_train_summary.json`.
  - **Rewards:** `format_reward` gives `+0.2` for a valid, non-empty `<think>…</think><answer>…</answer>`. `accuracy_reward` gives `+1.0` via `math_verify` (with `|pred − gold| < 1e-5` fallback) **only** when XML format is valid (`0.0` otherwise). The format gate was added after Iteration 1, which credited correct answers even with invalid XML.

    | Outcome | `format_reward` | `accuracy_reward` | Total |
    | :--- | :---: | :---: | :---: |
    | Valid XML + right answer | `+0.2` | `+1.0` | **`1.2`** |
    | Valid XML + wrong answer | `+0.2` | `0.0` | **`0.2`** |
    | Invalid XML (right or wrong) | `0.0` | `0.0` | **`0.0`** |

  - **Config:** `learning_rate=1e-6`, batch 1 × grad-accum 4, `num_generations=4`, `max_completion_length=512`, `beta=0.04`, `logging_steps=10`, `save_steps=50`, `scale_rewards="group"`, `loss_type="dapo"`, `epsilon=0.2`, `output_dir=./checkpoints/qwen-gsm8k-grpo` (GRPO v2 overrides via `configs/grpo_v2_config.yaml`).
  - **Prompt filtering & variance monitor:** `max_prompt_length=512` is enforced by dropping longer prompts (TRL 1.x removed the config field). A callback warns when `frac_reward_zero_std` ≥ 0.9, exits non-zero if every logged group has zero variance, and logs a summary to `reports/grpo_train_summary.json`.

## Metrics

### Evaluation Protocol (1 Greedy + 4 Sampled)

For each of the 1,319 GSM8K test prompts, the evaluator runs 5 generations in total (1,319 × 5 = 6,595 model generations per full eval):

- **1 Greedy Pass (`T=0.0`):** Deterministic decoding that always picks the highest-probability next token at each step. Used for the headline, reproducible metrics (Greedy Exact Match and greedy format compliance).
- **4 Sampled Rollouts (`T=0.7`):** Stochastic decoding with moderate randomness that produces 4 independent reasoning paths per prompt. Used to measure output consistency/variance, upper-bound reasoning (Pass@k), and format fragility under sampling (e.g., baseline format compliance drops from 87.5% greedy to 66.8% sampled).

`--no-sampling` skips the 4 sampled rollouts and runs only the 1× greedy pass. It is used for quick validation gates such as `sft_val`.

### Metric Definitions

1. **Greedy Exact Match (Strict XML) (`greedy.greedy_em_strict`)**
   * **What it measures:** Out of all 1,319 test questions, what percentage of the model's greedy (T=0.0) answers both followed the exact required XML format and gave the right math answer?
   * **Formula:**
     $$\text{Greedy Exact Match (Strict XML)} = \frac{\text{Valid Format AND Right Answer}}{\text{Total Test Questions (1,319)}}$$
   * **Why it matters:** The headline metric. An answer only counts if a downstream parser could actually read it.

2. **Greedy Exact Match (Flexible) (`greedy.greedy_em`)**
   * **What it measures:** Out of all 1,319 test questions, what percentage of the model's single deterministic (greedy, T=0.0) answers match the ground truth when using a flexible fallback extractor (credits the right math answer even if the surrounding XML formatting isn't textbook)?
   * **Formula:**
     $$\text{Greedy Exact Match (Flexible)} = \frac{\text{Right Answer (Any Format)}}{\text{Total Test Questions (1,319)}}$$
   * **How the answer is extracted:** The extractor picks **one** predicted answer, using the first of these that succeeds. It does not search the output for the ground truth.
     1. The text inside the first `<answer>…</answer>` block, even if the rest of the XML is invalid.
     2. Otherwise, the first number after the last `####` (GSM8K style).
     3. Otherwise, the last number in the output, with commas removed.

     That single answer is then checked against the ground truth numerically (`math_verify`, with a `|pred − gold| < 1e-5` fallback). If no answer is found, the response counts as wrong.
   * **Why it matters:** Measures math ability on its own. The gap between Flexible and Strict XML is the share of right answers lost to broken formatting.

3. **Format Compliance (`greedy.format_compliance`)**
   * **What it measures:** Out of all 1,319 test questions, what percentage of the model's greedy completions successfully followed the required XML output structure—regardless of whether the math answer was right or wrong?
   * **Formula:**
     $$\text{Format Compliance} = \frac{\text{All Valid Format Responses}}{\text{Total Test Questions (1,319)}}$$
   * **Why it matters:** Shows whether the model learned the output format, separately from whether it solved the problem.

4. **Conditional Accuracy (`greedy.conditional_accuracy`)**
   * **What it measures:** Out of **only the responses that followed the valid XML format**, what percentage got the math answer right?
   * **Formula:**
     $$\text{Conditional Accuracy} = \frac{\text{Valid Format AND Right Answer}}{\text{All Valid Format Responses}} = \frac{\text{Greedy Exact Match (Strict XML)}}{\text{Format Compliance}}$$
   * **Why it matters:** Separates reasoning from formatting. If Format Compliance rises while Conditional Accuracy falls, training taught the format at the expense of the math.

5. **Format-Valid but Wrong (`greedy.format_valid_but_wrong_rate`)**
   * **What it measures:** Out of **all 1,319 test prompts** (not just the format-valid ones), what percentage followed the valid XML format perfectly, *yet still gave the wrong math answer*?
   * **Formula:** `valid_xml_and_wrong / total_prompts`
     $$\text{Format-Valid but Wrong} = \frac{\text{Valid XML AND Wrong Answer}}{\text{Total Test Prompts (1,319)}}$$
     This equals `format_compliance - greedy_em_strict` only because strict exact matches are a subset of valid-XML outputs. The shortcut does **not** hold for Greedy Exact Match (Flexible).
   * **Why it matters:** Counts math mistakes that better formatting alone can never fix.

6. **Pass@1 (T=0.7, Flex) (`sampled.pass@1`)**
   * **What it measures:** When sampling 4 candidate completions per prompt at temperature `0.7`, the unbiased estimated probability that a single sampled completion gets the right answer (flexible parse).
   * **Formula:**
     $$\text{Pass@1} = \mathbb{E}\left[1 - \frac{\binom{n - c}{1}}{\binom{n}{1}}\right] = \frac{c}{n} \quad (n = 4)$$
   * **Why it matters:** The average accuracy of a single sampled answer. Compared with greedy accuracy, it shows how well the model holds up when decoding is random.

7. **Pass@4 (T=0.7, Flex) (`sampled.pass@4`)**
   * **What it measures:** When sampling 4 candidate completions per prompt at temperature `0.7`, the percentage of test questions where **at least one** of the 4 samples gets the right answer (flexible parse).
   * **Formula:**
     $$\text{Pass@4} = \mathbb{E}\left[1 - \frac{\binom{n - c}{4}}{\binom{n}{4}}\right] \quad (n = 4)$$
   * **Why it matters:** Whether the model can solve the problem at all within 4 tries. A large gap above Pass@1 means correct answers already appear in the model's samples, which is the signal RL methods such as GRPO try to turn into greedy accuracy.

### Metric Behavior Examples (GSM8K Gold = 42)

**Prompt:** *A store has 50 apples, sells 15, and receives a shipment of 7. How many apples does it have now?*
**Ground Truth:** `42`

- **Case 1 — Valid XML + right answer:** `<think>50 - 15 = 35 apples left. Then 35 + 7 = 42 apples.</think><answer>42</answer>`
- **Case 2 — Valid XML + wrong answer:** `<think>50 - 15 = 34. Then 34 + 7 = 41.</think><answer>41</answer>`
- **Case 3 — Missing/broken XML + right answer:** `First, 50 - 15 = 35. Then 35 + 7 = 42. Therefore, the store has 42 apples.`
- **Case 4 — Missing/broken XML + wrong answer:** `First, 50 - 15 = 34. Then 34 + 7 = 41. Therefore, the store has 41 apples.`

| Metric | Valid XML + right (`<answer>42</answer>`) | Valid XML + wrong (`<answer>41</answer>`) | Broken XML + right (`...42 apples.`) | Broken XML + wrong (`...41 apples.`) |
| :--- | :---: | :---: | :---: | :---: |
| Greedy Exact Match (Strict XML) | **PASS** | FAIL | FAIL | FAIL |
| Greedy Exact Match (Flexible) | **PASS** | FAIL | **PASS** | FAIL |
| Format Compliance | **PASS** | **PASS** | FAIL | FAIL |
| Conditional Accuracy | Numerator | Denominator | Excluded | Excluded |
| Format-Valid but Wrong | No | **YES** | No | No |
| Pass@1 (T=0.7, Flex) | Correct sample | Incorrect sample | Correct sample | Incorrect sample |
| Pass@4 (T=0.7, Flex) | Prompt passes | Only if another passes | Prompt passes | Only if another passes |

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management:

- **Dependencies:** declared in `pyproject.toml`, locked in `uv.lock` (tracked in git; no `requirements.txt`).
- **Python:** `.python-version` pins Python 3.12 (`requires-python = ">=3.11,<3.14"`).

```bash
uv sync                              # create .venv and install the exact locked dependencies
uv run pytest                        # fast, offline unit tests (mocked HF Hub & model loading)
uv run ruff check .                  # lint
uv run python -m src.utils.runtime   # smoke check: device (mps/cuda/cpu), dtype, MPS env, library versions
uv run wandb login                   # optional; then pass --report-to wandb to the training scripts
```

## Commands Run

### Phase 1: Data Preparation

```bash
uv run python -m src.data.prepare_data
```

### Iteration 1: Base → SFT → GRPO

```bash
# Baseline (test set)
uv run python -m src.evaluation.evaluate --name baseline

# LoRA SFT (audit -> train -> merge -> sanity check) + val gate (not a table row)
uv run python -m src.training.train_sft --config configs/sft_config.yaml
uv run python -m src.evaluation.evaluate --name sft_val --data data/processed/val.jsonl \
    --adapter ./checkpoints/qwen-gsm8k-sft --no-sampling --min-format-compliance 0.9

# GRPO
uv run python -m src.training.train_grpo --config configs/grpo_config.yaml

# Final test-set evals
uv run python -m src.evaluation.evaluate --name sft --adapter ./checkpoints/qwen-gsm8k-sft
uv run python -m src.evaluation.evaluate --name grpo --model ./checkpoints/qwen-gsm8k-sft-merged \
    --adapter ./checkpoints/qwen-gsm8k-grpo
```

### Iteration 2: Base → RFT → GRPO

```bash
# RFT data -> RFT (LoRA SFT on rft_train.jsonl) -> RFT eval
uv run python -m src.data.build_rft_data
uv run python -m src.training.train_sft --train-file data/processed/rft_train.jsonl \
    --output-dir ./checkpoints/qwen-gsm8k-rft --merged-dir ./checkpoints/qwen-gsm8k-rft-merged
# train_sft.py writes fixed sft_* report paths: save them as rft_* and restore the Iteration 1 SFT summary
cp reports/sft_train_summary.json reports/rft_train_summary.json
cp reports/sft_label_audit.json reports/rft_label_audit.json
cp reports/sft_merge_sanity.json reports/rft_merge_sanity.json
git checkout HEAD -- reports/sft_train_summary.json
uv run python -m src.evaluation.evaluate --name rft --adapter ./checkpoints/qwen-gsm8k-rft

# GRPO v1 on top of merged RFT weights -> RFT-GRPO eval
# (train_grpo.py names its summary after the output dir; rename it to reports/rft_grpo_train_summary.json,
#  or rft_grpo_v2_train_summary.json for v2)
uv run python -m src.training.train_grpo --model-path ./checkpoints/qwen-gsm8k-rft-merged \
    --output-dir ./checkpoints/qwen-gsm8k-rft-grpo
uv run python -m src.evaluation.evaluate --name rft_grpo --model ./checkpoints/qwen-gsm8k-rft-merged \
    --adapter ./checkpoints/qwen-gsm8k-rft-grpo

# GRPO v2 (output_dir comes from the config) -> RFT-GRPO v2 eval
uv run python -m src.training.train_grpo --config configs/grpo_v2_config.yaml \
    --model-path ./checkpoints/qwen-gsm8k-rft-merged
uv run python -m src.evaluation.evaluate --name rft_grpo_v2 --model ./checkpoints/qwen-gsm8k-rft-merged \
    --adapter ./checkpoints/qwen-gsm8k-rft-grpo-v2
```

## Repository Layout & Checkpoints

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

`data/raw/`, `data/processed/`, and `checkpoints/` are gitignored—rebuild data locally with `uv run python -m src.data.prepare_data` and produce checkpoints with the training scripts above.

| Checkpoint | Artifact |
| :--- | :--- |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` (HF cache) |
| SFT | LoRA adapter `./checkpoints/qwen-gsm8k-sft` (+ temporary merged copy `./checkpoints/qwen-gsm8k-sft-merged`) |
| GRPO | LoRA adapter `./checkpoints/qwen-gsm8k-grpo`, trained on top of the merged SFT weights |
| RFT | LoRA adapter `./checkpoints/qwen-gsm8k-rft` (+ merged `./checkpoints/qwen-gsm8k-rft-merged`), trained on 1,703 rejection-sampled long-trace examples (mean ~146 tokens) |
| RFT-GRPO v1 | LoRA adapter `./checkpoints/qwen-gsm8k-rft-grpo`, trained on top of `./checkpoints/qwen-gsm8k-rft-merged` |
| RFT-GRPO v2 | LoRA adapter `./checkpoints/qwen-gsm8k-rft-grpo-v2` (`configs/grpo_v2_config.yaml`), trained on top of `./checkpoints/qwen-gsm8k-rft-merged` |
| Base-GRPO (future work) | Not yet trained (GRPO with a fresh LoRA directly on `Qwen/Qwen2.5-1.5B-Instruct`) |
