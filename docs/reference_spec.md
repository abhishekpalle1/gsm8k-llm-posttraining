# **LLM Post-Training Engineering Plan: SFT & GRPO on GSM8K (Qwen2.5-1.5B-Instruct)**

**Goal:** Build a reproducible, interview-ready LLM post-training engineering project (not just a fine-tuning notebook) that takes a pretrained instruct model, establishes a clean baseline, performs Supervised Fine-Tuning (SFT) using standard LoRA (FP32 on MPS; BF16 on CUDA where applicable) as the primary default across local MPS, applies Reinforcement Learning via Group Relative Policy Optimization (GRPO) with verifiable math rewards, and quantitatively demonstrates whether each stage improves mathematical reasoning.

## **Three Core Checkpoints**

* **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (unmodified baseline)  
* **SFT Checkpoint:** Base model fine-tuned on GSM8K worked solutions (teacher forcing)  
* **GRPO Checkpoint:** SFT model further optimized via on-policy rollouts and deterministic math rewards

## **Key Questions This Project Must Answer**

1. Did SFT improve format compliance and mathematical accuracy over Base?  
2. Did GRPO improve exact-match accuracy beyond SFT?  
3. Did the model learn better step-by-step reasoning (or just memorize)?  
4. How much compute, VRAM, and wall-clock time did each stage require?  
5. Do improvements generalize to unseen problems and slightly harder benchmarks?

## **Table of Contents**

* **1\. Theory of Post-Training Techniques**  
  * 1.1 Supervised Fine-Tuning (SFT)  
  * 1.2 Reinforcement Learning Techniques for LLMs  
* **2\. Dataset Guide & Verification Theory**  
  * 2.1 Dataset & Split Ledger  
  * 2.2 SFT vs. GRPO Data Mechanics & Worked Example  
  * 2.3 GRPO Reward Functions, Rollout Scoring & Advantage Calculation  
* **3\. Recommended Repository Structure**  
* **4\. Step-by-Step Implementation Plan (Copilot Execution Spec)**  
  * Phase 1: Environment & Data Preparation  
  * Phase 2: Baseline Evaluation & Metrics Harness  
  * Phase 3: Stage 1 — Supervised Fine-Tuning  
  * Phase 4: Stage 2 — Reinforcement Learning via GRPO  
  * Phase 5: Final Evaluation, Error Analysis & Reporting  
* **5\. Observability, Telemetry & Metrics Guide**  
  * 5.1 Evaluation & Telemetry Metrics Definitions  
  * 5.2 Post-Training Telemetry Dashboard Structure  
* **6\. Final Comparison Table Template**

# **1\. Theory of Post-Training Techniques**

## **1.1 Supervised Fine-Tuning (SFT)**

* **Intuition & Analogy:** Think of SFT like a student learning to solve math problems by copying worked solutions directly from an answer key line by line. The student doesn't invent new problem-solving methods yet; they strictly practice matching the teacher's step-by-step layout, tone, and final formatting.  
* **Mechanism & Label Masking:** During training, the prompt and the worked solution are packed into a single sequence (e.g., Prompt: `"What is 12 * 3 + 4?"` → Solution: `"<think>12 * 3 = 36; 36 + 4 = 40</think><answer>40</answer>"`). To ensure the model is graded only on what it writes rather than what it was handed, all prompt tokens are masked out using index `-100` (like covering the question with paper). Gradients are computed strictly across the assistant's generated tokens and the terminal stop token.  
* **Limitation:** SFT is pure supervised imitation. The model memorizes one specific prose trajectory from the human demonstrator. It cannot easily explore alternative valid reasoning paths, discover a smarter computational shortcut, or correct an arithmetic misstep on its own if it deviates from the memorized template.

## **1.2 Reinforcement Learning Techniques for LLMs**

* **GRPO (Group Relative Policy Optimization):** Eliminates the separate critic network entirely to save substantial memory. In reinforcement learning, the “policy” is simply the LLM's current decision-making rule—its probability distribution (governed by the model weights at that stage) deciding which token comes next given the prompt and text written so far. In this project, your SFT checkpoint (`Qwen/Qwen2.5-1.5B-Instruct` \+ LoRA adapter) is the policy. Instead of estimating absolute step-by-step values with a critic, GRPO samples a group of \$G\$ independent rollouts (e.g., \$G \= 4\$) from this policy for each question, grades the group on a curve, and nudges the policy's weights so reasoning paths leading to verified answers become more likely while flawed attempts become less likely. Relative advantages are normalized within the group:

`A_i = (r_i - mean(r)) / (std(r) + ε)`

* **Concrete Group Grading Example:** Suppose the model produces 4 candidate rollouts for a math problem. Three rollouts make arithmetic blunders (reward \= 0.0) and one rollout reaches the verified correct answer (reward \= \+1.0). The average group score is 0.25; the solitary successful rollout achieves a high positive relative advantage (\$A\_i \> 0\$), amplifying its reasoning path, while the failed rollouts receive negative relative advantages without needing an expensive critic network.

# **2\. Dataset Guide & Verification Theory**

## **2.1 Dataset & Split Ledger**

* **Source & Volume:** `openai/gsm8k` (`main` configuration, MIT License), comprising 7,473 raw training examples and 1,319 evaluation instances.  
* **Raw Fields:** `question` (natural language word problem) and `answer` (annotated reasoning trace containing inline `<<expr=res>>` calculator markers, concluded by `#### <final_value>`).  
* **Partitioning Scheme:** Deterministically partitioned (`seed=42`) to prevent evaluation leakage and maintain RL exploration variance:  
  * `sft_train.jsonl` (2,000 instances): Dedicated supervised training partition for format grounding and reasoning trace warm-up.  
  * `grpo_train.jsonl` (5,173 instances): Disjoint partition utilized exclusively for policy rollout generation and reinforcement learning updates.  
  * `val.jsonl` (300 instances): Validation subset reserved for hyperparameter tuning, prompt formatting verification, and checkpoint early stopping.  
  * `test.jsonl` (1,319 instances): Held-out evaluation benchmark. Strictly isolated from gradient updates and intermediate model selection.  
* **Standardized Verifier Key:** Across all processed records, the extracted ground-truth reference number is standardized strictly under the dictionary key `gold_answer` to ensure end-to-end alignment across Phase 1 dataset serialization, Phase 4 reward functions, and Phase 2/5 evaluation metrics.

## **2.2 SFT vs. GRPO Data Mechanics & Worked Example**

**Core Contrast:** SFT treats the ground-truth reasoning prose as a fixed teacher-forced target (imitation learning). In contrast, GRPO discards the reference prose entirely during training, presents the question as a bare prompt, samples a group of parallel rollouts, and evaluates each candidate trajectory against the extracted `#### <gold>` verifier key.

### **Raw GSM8K Row (Same Source Data)**

```json
{
  "question": "Katy drinks coffee in a ratio of 7 parts hot brew to 13 parts iced brew. If she consumed 120 ounces total, how many ounces of hot brew did she drink?",
  "answer": "The ratio parts total <<7+13=20>>20 parts. Hot brew is 7/20 of the total, so she drank <<7/20*120=42>>42 ounces. #### 42"
}
```

### **1\. How SFT Uses It (Teacher Forcing on Question \+ Full Solution)**

**Data Transformation:** Formatted as a multi-turn chat sequence where system instructions and user input are masked out (set to `-100` in the label tensor), restricting cross-entropy gradient updates exclusively to the assistant reasoning trace and terminal answer tags.

```json
{
  "messages": [
    {"role": "system", "content": "Solve the math problem step by step. Put your reasoning inside <think></think> tags and only the final numeric answer inside <answer></answer> tags."},
    {"role": "user", "content": "Katy drinks coffee in a ratio of 7 parts hot brew to 13 parts iced brew. If she consumed 120 ounces total, how many ounces of hot brew did she drink?"},
    {"role": "assistant", "content": "<think>\nTotal parts = 7 + 13 = 20.\nEach part = 120 / 20 = 6 oz.\nHot brew = 7 * 6 = 42 oz.\n</think>\n<answer>42</answer>"}
  ]
}
```

**Labels Masking:** \[`-100, -100, ..., -100, <think>, ..., </answer>, <|im_end|>`\]  
**What It Teaches:** Strict schema grounding (`<think>`, `<answer>`), stop token cadence, and imitation of canonical step-by-step reasoning structure.

### **2\. How RL / GRPO Uses It (Rollouts \+ Verifier on Question \+ Gold Number)**

**Data Mechanics:** In GRPO, the trainer does not backpropagate cross-entropy loss against the dataset's prose solution. Instead, for one question (say, Row \#500):

1. **1\. Prompt goes in:** Only the question (plus your system/format instruction).

```json
{
  "prompt": [
    {"role": "system", "content": "Solve the math problem step by step. Put your reasoning inside <think></think> tags and only the final numeric answer inside <answer></answer> tags."},
    {"role": "user", "content": "Katy drinks coffee in a ratio of 7 parts hot brew to 13 parts iced brew. If she consumed 120 ounces total, how many ounces of hot brew did she drink?"}
  ],
  "gold_answer": "42"
}
```

2. **2\. Group of rollouts comes out:** The policy generates a group of independent rollouts (e.g., `num_generations = 4`) sampled from the current checkpoint.  
3. **3\. Relative advantage & update:** GRPO normalizes rewards across the group and shifts policy weights toward trajectories that reach the correct numeric result in valid XML format (see Section 2.3 below for the complete Row \#500 Rollouts A–D scores, group statistics, and relative advantage calculations).

### **3\. Comparison & Split Rules**

| Dimension | Supervised Fine-Tuning (SFT) | Group Relative Policy Optimization (GRPO) |
| :---- | :---- | :---- |
| **Prompt / Input** | Tokenized into `input_ids`; labels masked to `-100` | Fed as generation prefix to sample \$G\$ rollouts |
| **Reference Solution** | Teacher-forced target for token cross-entropy loss | Discarded; policy explores candidate trajectories |
| **Verifier Target Key** | Implicit inside target completion | Explicit metadata key (`gold_answer`) consumed by verifiers |
| **Optimization Job** | Next-token teacher forcing across completion tokens | Advantage-weighted policy gradient over generated rollouts |

**Split Discipline:** Hold out the 1,319 test examples strictly untouched. For the 7,473 training examples, maintain disjoint partitions (\~2,000 for SFT, \~5,173 for GRPO) or filter SFT prompts to unsolved/hard subsets prior to reinforcement learning to ensure persistent rollout reward variance.

## **2.3 GRPO Reward Functions, Rollout Scoring & Advantage Calculation**

* **Reward Functions Implemented (Deterministic Python Verifiers):** In mathematical reasoning, syntactic conformance is decoupled from logical accuracy. Deterministic Python verifiers assign raw reward `r_i = format_reward + accuracy_reward` (evaluating to 1.2, 0.2, or 0.0):  
  * **Format Reward (`format_reward`):** Trims completion whitespace and checks for well-formed `<think>...</think>` and `<answer>...</answer>` tags. Returns \+0.2 if valid and non-empty; 0.0 otherwise.  
  * **Accuracy Reward (`accuracy_reward`):** Extracts the value inside `<answer>...</answer>` and checks numeric equivalence against `gold_answer` via `math-verify` with a float tolerance fallback (\|pred \- gold\| \< 1e-5). Returns \+1.0 on match; 0.0 otherwise.  
* **Step-by-Step Pipeline (Who Computes What):**  
  * **Step 1 — Per-Rollout Raw Rewards (`r_i`):** Your reward functions in `src/rewards/` score each candidate rollout independently.  
  * **Step 2 — Group Statistics (mean and std):** TRL's `GRPOTrainer` groups completions by prompt (`num_generations = G = 4`) and computes group statistics.  
  * **Step 3 — Relative Advantage (`A_i`):** TRL's `GRPOTrainer` computes `A_i = (r_i - mean(r)) / (std(r) + eps)` and scales the policy gradient update without a critic network.  
  * **Edge-Case Behavior:** When `std == 0` (zero-variance group), `A_i = 0` and the gradient update is skipped. On hard prompts where all rollouts miss accuracy, valid XML formatting (r \= 0.2) still beats malformed rollouts (r \= 0.0).  
* **Worked Numerical Example (Row \#500 Rollouts A–D):** For prompt \#500 with `gold_answer = 42` and group size `G = 4`:  
  * **Rollout A (Correct and Valid XML):** Valid tags \+ answer 42 \-\> `r_A = 0.2 + 1.0 = 1.2`  
  * **Rollout B (Format-Valid but Wrong):** Valid tags \+ answer 36 \-\> `r_B = 0.2 + 0.0 = 0.2`  
  * **Rollout C (Malformed Formatting):** Missing `<answer>` tag \+ wrong value \-\> `r_C = 0.0 + 0.0 = 0.0`  
  * **Rollout D (Total Failure):** Unstructured prose \-\> `r_D = 0.0 + 0.0 = 0.0`  
  * **Group Statistics and Advantage Normalization:** Raw rewards are `[1.2, 0.2, 0.0, 0.0]`, with `mean(r) = 0.35` and `std(r) ≈ 0.502`. Using `A_i = (r_i - mean(r)) / (std(r) + eps)`, `A_A ≈ +1.69`, `A_B ≈ -0.30`, and `A_C = A_D ≈ -0.70`. Rollout B still ranks above C and D for keeping valid formatting.  
  * **Zero-Variance Group Edge Case:** If all 4 rollouts tie (e.g., all 0.0 or all 1.2), `std(r) = 0`, so `A_i = 0` for all completions and no update is applied for that batch.

# **3\. Recommended Repository Structure**

```
gsm8k-llm-posttraining/
├── configs/
│   ├── model_config.yaml
│   ├── sft_config.yaml
│   └── grpo_config.yaml
├── data/
│   ├── raw/
│   └── processed/          # sft_train.jsonl, grpo_train.jsonl, val.jsonl, test.jsonl
├── src/
│   ├── data/
│   │   └── prepare_data.py
│   ├── training/
│   │   ├── train_sft.py
│   │   └── train_grpo.py
│   ├── rewards/
│   │   ├── accuracy_reward.py
│   │   └── format_reward.py
│   └── evaluation/
│       ├── evaluate.py
│       ├── metrics.py
│       └── answer_extractor.py
├── checkpoints/            # gitignored
│   ├── sft/
│   └── grpo/
├── requirements.txt
└── README.md
```

# **4\. Step-by-Step Implementation Plan (Copilot Execution Spec)**

## **Phase 1: Environment & Data Preparation (`src/data/prepare_data.py`)**

1. Initialize local and remote repository scaffolds; configure Weights & Biases workspace authentication; generate dependency tracking locks.  
2. Ingest `openai/gsm8k` (`main` configuration) via Hugging Face `datasets`.  
3. Deterministically shuffle raw `train` (`seed=42`) and slice disjoint splits:  
   * `val.jsonl` (300 records, indices 0:300)  
   * `sft_train.jsonl` (2,000 records, indices 300:2300)  
   * `grpo_train.jsonl` (5,173 records, indices 2300:7473)  
   * Retain `test.jsonl` (1,319 records from `dataset["test"]`) untouched.  
4. Execute regex parsing across answer strings: `re.sub(r"<<.*?>>", "", ...)` to excise internal calculation markers.  
5. Parse the target numeric entity following the `####` delimiter, clearing formatting whitespace and commas to establish the canonical `gold_answer`.  
6. Enforce a shared system instruction across all operational stages:  
   `"Solve the math problem step by step. Put your reasoning inside <think></think> tags and only the final numeric answer inside <answer></answer> tags."`  
7. Serialize `sft_train.jsonl` utilizing standard chat completion schemas:  
   `{"messages": [{"role": "system", "content": ...}, {"role": "user", "content": ...}, {"role": "assistant", "content": "<think>\n{clean_thought}\n</think>\n<answer>{gold_answer}</answer>"}]}`  
8. Serialize `grpo_train.jsonl` using prompt-completion pairs with explicit verifier target metadata:  
   `{"prompt": [{"role": "system", "content": ...}, {"role": "user", "content": ...}], "gold_answer": gold_answer}`

```py
import json
from pathlib import Path
import re
from datasets import load_dataset

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put your reasoning inside <think></think> tags "
    "and only the final numeric answer inside <answer></answer> tags."
)

def _parse_record(ex):
    q = ex["question"].strip()
    raw_ans = ex["answer"]
    thought_part = raw_ans.split("####")[0]
    clean_thought = re.sub(r"<<.*?>>", "", thought_part).strip()
    gold_ans = raw_ans.split("####")[1].replace(",", "").strip()
    assistant_content = (
        f"<think>\n{clean_thought}\n</think>\n"
        f"<answer>{gold_ans}</answer>"
    )
    sft_record = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": assistant_content},
        ]
    }
    grpo_record = {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ],
        "gold_answer": gold_ans,
    }
    return sft_record, grpo_record

def _write_jsonl(records, filepath):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

def prepare_dataset(output_dir="data/processed", seed=42):
    out_path = Path(output_dir)
    dataset = load_dataset("openai/gsm8k", "main")
    train_data = dataset["train"].shuffle(seed=seed)
    test_data = dataset["test"]

    val_split = train_data.select(range(0, 300))
    sft_split = train_data.select(range(300, 2300))
    grpo_split = train_data.select(range(2300, len(train_data)))

    sft_records = [_parse_record(ex)[0] for ex in sft_split]
    grpo_records = [_parse_record(ex)[1] for ex in grpo_split]
    val_records = [_parse_record(ex)[1] for ex in val_split]
    test_records = [_parse_record(ex)[1] for ex in test_data]

    _write_jsonl(sft_records, out_path / "sft_train.jsonl")
    _write_jsonl(grpo_records, out_path / "grpo_train.jsonl")
    _write_jsonl(val_records, out_path / "val.jsonl")
    _write_jsonl(test_records, out_path / "test.jsonl")
```

## **Phase 2: Baseline Evaluation & Metrics Harness (`src/evaluation/`)**

1. Implement `answer_extractor.py` containing:  
   * `extract_strict_answer(text)`: Isolates inner text bounded by `<answer>...</answer>`.  
   * `extract_flexible_answer(text)`: Fallback parser using regular expressions to capture the terminal numeric value or tokens following `####`.  
2. Implement `metrics.py`: Provides standard evaluation scoring including normalized numerical equivalence via `math-verify`, Greedy Exact Match (T=0), and schema format compliance checkers.

```py
import re
from math_verify import parse, verify

def extract_strict_answer(text: str) -> str:
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else ""

def extract_flexible_answer(text: str) -> str:
    strict = extract_strict_answer(text)
    if strict:
        return strict
    # Fallback to tokens following #### or last numeric value
    if "####" in text:
        return text.split("####")[-1].replace(",", "").strip()
    numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", text)
    return numbers[-1] if numbers else ""

def is_correct(pred: str, gold: str) -> bool:
    if not pred:
        return False
    try:
        candidate = parse(pred)
        target = parse(gold)
        if verify(candidate, target):
            return True
    except Exception:
        pass
    # Robust numeric tolerance fallback
    try:
        return abs(float(pred.replace(",", "")) - float(gold.replace(",", ""))) < 1e-5
    except ValueError:
        return pred.strip().lower() == gold.strip().lower()
```

3. Implement `evaluate.py` to ingest arbitrary model configurations (Base, SFT, or GRPO checkpoints), generate predictions over `test.jsonl`, and export per-example predictions and failure metadata to `reports/baseline_eval.jsonl`.  
4. Execute the evaluation harness over `Qwen/Qwen2.5-1.5B-Instruct` to establish baseline reference metrics.

## **Phase 3: Stage 1 — Supervised Fine-Tuning (`src/training/train_sft.py`)**

1. **LoRA Setup:** Instantiate `Qwen/Qwen2.5-1.5B-Instruct` with `peft.LoraConfig` (r=16, lora\_alpha=32, `lora_dropout=0.05`, targeting all linear projection blocks: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). *Note:* The implementation snippet loads `torch.float32` on non-CUDA/MPS environments (including Apple Silicon MPS) for numerical stability, while FP16 is reserved strictly as an optional memory-saving fallback for GRPO if OOM occurs.  
2. **Hard Acceptance Gate (Loss Masking & EOS Audit):**  
   * **1\. Loss Masking (Label Masking)**  
     * **What it is:** During SFT, the prompt (system \+ user question) and the target response (assistant reasoning \+ final answer) are packed into one token sequence, and prompt positions are set to `-100` in the labels tensor so cross-entropy loss ignores them.  
     * **What the audit checks:** Decode at least one formatted batch from the dataloader and confirm:  
       * Prompt tokens are masked (`label == -100`).  
       * Only assistant completion tokens have active (non--100) labels.  
     * **Why it matters:** If prompt tokens aren't masked, the model wastes capacity memorizing questions instead of learning responses; if completion tokens are accidentally masked, training collapses or stalls.  
   * **2\. EOS (End-of-Sequence) Audit**  
     * **What it is:** Verifying that the model's stop token—in your Qwen2.5 ChatML setup, `<|im_end|>`—is present at the end of the assistant target and not masked out or stripped by tokenization/truncation.  
     * **What the audit checks:** Inspect the tail of the tokenized sequence and labels to confirm `<|im_end|>` sits right after `</answer>` with an active label.  
     * **Why it matters:** If `<|im_end|>` is masked or omitted, the model never gets a strong gradient signal to stop, so it can ramble past `</answer>` during evaluation and GRPO rollouts (hurting format rewards and inflating truncation/length).  
3. **SFTTrainer & SFTConfig Execution:** Configure `trl.SFTTrainer` using current TRL API conventions (passing tokenizer as `processing_class` and configuring `SFTConfig` with `max_length=1024`) for 2 epochs using a cosine learning rate peaked at `2e-4`, standard LoRA, and an effective batch size of 16 (`per_device_train_batch_size=4`, `gradient_accumulation_steps=4`). *Note:* The snippet sets `bf16=torch.cuda.is_available()`, intentionally leaving `fp16` false on MPS for stability while enabling BF16 on CUDA.  
4. **Artifact Retention:** Persist the trained LoRA adapter weights to `./checkpoints/qwen-gsm8k-sft`. Retain this adapter directory as the primary reproducible SFT artifact alongside the cached base model `Qwen/Qwen2.5-1.5B-Instruct`.  
5. **Phase Exit Gate:** Execute evaluation over `val.jsonl` and verify that format compliance exceeds 90% before initiating reinforcement learning via GRPO.  
6. **Merge Step for Phase 4 Handoff:** Merge the SFT LoRA adapter into the base weights using `model.merge_and_unload()` and persist the standalone checkpoint to `./checkpoints/qwen-gsm8k-sft-merged`. Run a 10-example sanity check on `val.jsonl` before launching GRPO (and before post-GRPO cleanup) to verify exact format compliance and numeric outputs match the unmerged adapter.  
7. **MacBook Air / Apple Silicon MPS Guardrails:** When running locally on MPS, set environment variables `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` and `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.0` prior to importing torch, configure `dataloader_num_workers=0` and `dataloader_pin_memory=False` to prevent MPS memory paging hangs, and exclude `bitsandbytes` on MPS (QLoRA 4-bit NF4 is strictly an optional CUDA-only fallback).

```py
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

def audit_dataloader_masking(batch, tokenizer):
    labels = batch["labels"][0]
    input_ids = batch["input_ids"][0]
    masked_tokens = [tokenizer.decode([t]) for t, l in zip(input_ids, labels) if l == -100]
    unmasked_tokens = [tokenizer.decode([t]) for t, l in zip(input_ids, labels) if l != -100]
    assert len(masked_tokens) > 0, "Prompt tokens were not masked to -100!"
    assert len(unmasked_tokens) > 0, "No unmasked labels detected for training!"

sft_args = SFTConfig(
    output_dir="./checkpoints/qwen-gsm8k-sft",
    max_length=1024,
    learning_rate=2e-4,
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    bf16=torch.cuda.is_available(),
    logging_steps=10,
)

trainer = SFTTrainer(
    model=model,
    args=sft_args,
    peft_config=lora_config,
    processing_class=tokenizer,
)
```

## **Phase 4: Stage 2 — Reinforcement Learning via GRPO (`src/training/train_grpo.py` & `src/rewards/`)**

1. **Deterministic Reward Functions (`src/rewards/`)**  
   * **Format Reward (`format_reward.py`):** Trims completion whitespace and verifies strict `<think>...</think>` and `<answer>...</answer>` XML formatting (+0.2 if valid and non-empty; 0.0 otherwise).  
   * **Accuracy Reward (`accuracy_reward.py`):** Extracts `<answer>...</answer>` and checks numeric equivalence against `gold_answer` via `math-verify` with a 1e-5 float tolerance fallback (+1.0 on match; 0.0 otherwise).  
2. **Checkpoint Handoff & Reference Model Setup**  
   * **Starting checkpoint:** Loads `./checkpoints/qwen-gsm8k-sft-merged` and attaches a fresh LoRA adapter (r=16, lora\_alpha=32, `lora_dropout=0.05` across linear projection layers) for GRPO policy exploration.  
   * **Reference model:** Wires `ref_model` as a frozen copy of `./checkpoints/qwen-gsm8k-sft-merged` when `beta=0.04`, or sets `beta=0.0` for reference-free rollouts without allocating a separate reference model.  
3. **GRPOTrainer & GRPOConfig Execution**  
   * **Chat & batch settings:** Passes tokenizer via `processing_class` so chat templates are applied natively, with `learning_rate=1e-6`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `num_generations=4` (G=4 rollouts per prompt), `max_prompt_length=512`, `max_completion_length=512`, `max_steps=300`, `logging_steps=10`, and `save_steps=50`.  
4. **20-Step Smoke Test**  
   * **What it validates:** Confirms non-zero group reward variance (sigma \> 0), no OOM or allocation errors, and expected advantage clipping before running all 300 steps (especially on Apple Silicon MPS).  
5. **Full Training Run**  
   * **Execution & save:** Runs 300 gradient steps and saves the final GRPO weights to `./checkpoints/qwen-gsm8k-grpo`.  
6. **Artifact Retention & Cleanup**  
   * **Retained artifacts:** Keeps the cached base model (`Qwen/Qwen2.5-1.5B-Instruct`), the primary SFT adapter (`./checkpoints/qwen-gsm8k-sft`), and the final GRPO weights (`./checkpoints/qwen-gsm8k-grpo`).  
   * **Cleanup order:** Prunes intermediate `checkpoint-*` folders from `save_steps=50`, and deletes `./checkpoints/qwen-gsm8k-sft-merged` only after GRPO finishes and `test.jsonl` evaluation metrics are finalized and logged.

```py
import re
import torch
from math_verify import parse, verify
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

def format_reward(completions, **kwargs) -> list[float]:
    pattern = re.compile(r"^<think>[\s\S]*?</think>\s*<answer>[\s\S]*?</answer>$")
    rewards = []
    for c in completions:
        content = c[0]["content"].strip() if isinstance(c, list) else str(c).strip()
        rewards.append(0.2 if pattern.match(content) else 0.0)
    return rewards

def accuracy_reward(completions, gold_answer=None, **kwargs) -> list[float]:
    targets = gold_answer if gold_answer is not None else kwargs.get("answer", [])
    rewards = []
    for c, gold in zip(completions, targets):
        content = c[0]["content"].strip() if isinstance(c, list) else str(c).strip()
        match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        score = 0.0
        if pred:
            try:
                if verify(parse(pred), parse(gold)):
                    score = 1.0
            except Exception:
                try:
                    if abs(float(pred.replace(",", "")) - float(gold.replace(",", ""))) < 1e-5:
                        score = 1.0
                except ValueError:
                    if pred.lower() == gold.lower():
                        score = 1.0
        rewards.append(score)
    return rewards

sft_merged_path = "./checkpoints/qwen-gsm8k-sft-merged"
tokenizer = AutoTokenizer.from_pretrained(sft_merged_path)
model = AutoModelForCausalLM.from_pretrained(
    sft_merged_path,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
)

grpo_lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./checkpoints/qwen-gsm8k-grpo",
    learning_rate=1e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=4,          # Group size G = 4
    max_prompt_length=512,
    max_completion_length=512,
    beta=0.04,
    max_steps=300,
    logging_steps=10,
    save_steps=50,
)

# Optional ref_model when beta > 0; omitted or None if beta=0.0
ref_model = AutoModelForCausalLM.from_pretrained(
    sft_merged_path,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
) if grpo_args.beta > 0 else None

grpo_trainer = GRPOTrainer(
    model=model,
    ref_model=ref_model,
    reward_funcs=[format_reward, accuracy_reward],
    args=grpo_args,
    train_dataset=grpo_dataset,
    peft_config=grpo_lora_config,
    processing_class=tokenizer,
)

grpo_trainer.train()
grpo_trainer.save_model("./checkpoints/qwen-gsm8k-grpo")
```

## **Phase 5: Final Evaluation, Error Analysis & Reporting**

1. Run identical evaluation suites across Base (`Qwen/Qwen2.5-1.5B-Instruct`), SFT (base \+ `./checkpoints/qwen-gsm8k-sft`, or `./checkpoints/qwen-gsm8k-sft-merged` prior to cleanup), and GRPO (`./checkpoints/qwen-gsm8k-grpo`) on the untouched 1,319-row `test.jsonl` split.  
2. Compute final metrics: Greedy Exact Match (T=0), Sampled Pass@1 (T=0.7), Sampled Pass@4 (T=0.7), Format Compliance %, Average Completion Length (tokens), and Compute Budget (peak VRAM / wall-clock time).  
3. Generate a model diff table tracking performance switches (`SFT failure → GRPO success` and `SFT success → GRPO regression`).  
4. Compile findings, architecture designs, training runs, and run commands into the root `README.md`.

# **5\. Observability, Telemetry & Metrics Guide**

## **5.1 Evaluation & Telemetry Metrics Definitions**

**Primary Headline Metrics:** For evaluation and final checkpoint comparison, **Exact Match Accuracy / Pass@1** serve as the primary headline benchmarks determining mathematical reasoning improvements across training stages.

| Metric / Diagnostic | Definition, Operational Role & Analysis Breakdown |
| :---- | :---- |
| **Exact Match Accuracy** (Headline) | Percentage of correct final answers via deterministic decoding (Greedy EM at T=0.0). Primary measure of model instinct and default problem-solving ability without sampling variance. |
| **Pass@1** (Headline) | Probability that a single sampled completion is mathematically correct (sampled at T=0.7). |
| **Pass@k** | Probability that at least one of k generated answers is correct (e.g., Pass@4 sampled at T=0.7) to evaluate the model reasoning ceiling and solution coverage under exploration. |
| **Format Compliance & Structural Slices** | Percentage of completions strictly adhering to schema constraints using valid, non-empty \<think\> and \<answer\> tags. Tracks conditional accuracy (rate of mathematical correctness once properly formatted) alongside the format-valid-but-wrong rate as a direct diagnostic for reward hacking. |
| **Response Length & Truncation** | Mean token count per generation analyzed separately across correct and incorrect solutions to diagnose verbosity drift and length exploitation, monitored alongside clipped\_ratio to track cutoffs at the context limit. |
| **Telemetry Diagnostics** | SFT cross-entropy loss and validation loss operate on an entirely different scale than GRPO verifier rewards and cannot be directly compared. Optimization signals like KL divergence (drift from the reference model) and policy entropy (generation diversity) serve as training stability health checks rather than final performance grades. |

## **5.2 Post-Training Telemetry Dashboard Structure**

```
               Post-Training Telemetry Dashboard Structure
┌──────────────────────────────┬──────────────────────────────┬──────────────────────────────┐
│         SFT Tracking         │        GRPO RL Tracking      │       Hardware Profiling     │
├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
│ • train/loss & eval/loss     │ • reward/mean                │ • step_time (seconds/step)   │
│ • token_accuracy             │ • rewards/format_reward/mean │ • tokens/second throughput   │
│ • perplexity                 │ • rewards/accuracy_reward/mean│ • peak_vram_allocated_gb    │
│ • grad_norm                  │ • reward_std                 │ • gpu_utilization_pct        │
│ • learning_rate              │ • frac_reward_zero_std       │                              │
│                              │ • completions/mean_length    │                              │
│                              │ • completions/clipped_ratio  │                              │
│                              │ • policy_kl & entropy        │                              │
└──────────────────────────────┴──────────────────────────────┴──────────────────────────────┘
```

* **Critical Diagnostic Trigger (`frac_reward_zero_std`):** Tracks the share of prompt groups where all G completions receive identical reward scores (σ \= 0). If this metric approaches 1.0, group-relative advantages collapse (A\_i → 0), and policy updates stall. Address this by tuning generation temperature or expanding group size G.  
* **Ecosystem Scope & Hardware Profiling:** The canonical implementation stack is strictly standard PyTorch \+ TRL \+ PEFT, deliberately skipping unsloth, vLLM, and multi-node RL orchestration to maintain clean reproducibility for a solo 1.5B run. Hardware profiling benchmarks memory consumption and execution runtime on local Apple Silicon MPS.

# **6\. Final Comparison Table Template**

| Evaluation Dimension | Base (Qwen2.5-1.5B-Instruct) | \+ SFT Adapter | \+ GRPO Adapter |
| :---- | :---- | :---- | :---- |
| **Greedy Exact Match (T=0, %)** | Pending Final Run | Pending Final Run | Pending Final Run |
| **Sampled Pass@1 (T=0.7, %)** | Pending Final Run | Pending Final Run | Pending Final Run |
| **Sampled Pass@4 (T=0.7, %)** | Pending Final Run | Pending Final Run | Pending Final Run |
| **Format Compliance (%)** | Pending Final Run | Pending Final Run | Pending Final Run |
| **Mean Completion Length (Tokens)** | Pending Final Run | Pending Final Run | Pending Final Run |
| **Peak VRAM / Wall Time** | Baseline Reference | Pending Run Log | Pending Run Log |

