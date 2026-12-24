"""Phase 4: Stage 2 GRPO from the merged SFT checkpoint with a fresh LoRA adapter.

    uv run python -m src.training.train_grpo --max-steps 20      # smoke test (checks reward variance)
    uv run python -m src.training.train_grpo                     # full 300-step run
    uv run python -m src.training.train_grpo --reference-free    # beta=0.0, no reference model (ref_model=None)
    uv run python -m src.training.train_grpo --dtype float16     # OOM recovery only (fp16 AMP stays off)

Reference model: with beta=0.04 the KL reference is the *frozen* SFT-merged weights. Because the policy is a
LoRA adapter on top of those weights, TRL computes reference log-probs by disabling the adapter, so no second
copy of the model is allocated. `--reference-free` sets beta=0.0 and skips reference log-probs entirely.
"""

from __future__ import annotations

from src.utils.runtime import configure_mps_env

configure_mps_env()

import argparse  # noqa: E402
import inspect  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

from src.rewards.accuracy_reward import accuracy_reward  # noqa: E402
from src.rewards.format_reward import format_reward  # noqa: E402
from src.training.common import (  # noqa: E402
    GRPO_OUTPUT_DIR,
    MPS_SAFE_TRAINER_DEFAULTS,
    SFT_MERGED_DIR,
    build_lora_config,
    build_trainer_config,
    configure_reporting,
    load_stage_overrides,
    log_history_tail,
    write_run_summary,
)
from src.utils.io import read_jsonl  # noqa: E402
from src.utils.runtime import DTYPE_CHOICES, peak_memory_gb, resolve_device, resolve_dtype  # noqa: E402

GRPO_TRAINING_DEFAULTS: dict[str, Any] = {
    "output_dir": GRPO_OUTPUT_DIR,
    "learning_rate": 1e-6,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "num_generations": 4,
    # Removed from GRPOConfig in TRL 1.x; still enforced here by filtering over-long prompts.
    "max_prompt_length": 512,
    "max_completion_length": 512,
    "beta": 0.04,
    "scale_rewards": "group",
    "max_steps": 300,
    "logging_steps": 10,
    "save_steps": 50,
    "report_to": "none",
    "seed": 42,
    **MPS_SAFE_TRAINER_DEFAULTS,
}
ZERO_STD_WARNING_THRESHOLD = 0.9


class RewardVarianceMonitor(TrainerCallback):
    """Tracks group reward variance; warns when `frac_reward_zero_std` nears 1.0 (advantages collapse)."""

    def __init__(self) -> None:
        self.reward_std: list[float] = []
        self.frac_zero_std: list[float] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "reward_std" in logs:
            self.reward_std.append(float(logs["reward_std"]))
        if "frac_reward_zero_std" in logs:
            frac = float(logs["frac_reward_zero_std"])
            self.frac_zero_std.append(frac)
            if frac >= ZERO_STD_WARNING_THRESHOLD:
                print(
                    f"[grpo] WARNING step {state.global_step}: frac_reward_zero_std={frac:.2f}; group advantages "
                    "are collapsing (raise temperature or num_generations)."
                )

    def verdict(self) -> dict[str, Any]:
        if self.frac_zero_std:
            nonzero = any(frac < 1.0 for frac in self.frac_zero_std)
        else:
            nonzero = any(s > 0 for s in self.reward_std)
        return {
            "logged_reward_std": self.reward_std,
            "logged_frac_reward_zero_std": self.frac_zero_std,
            "nonzero_reward_variance": nonzero,
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/grpo_config.yaml", help="YAML overrides (training:/lora:).")
    p.add_argument("--model-path", default=SFT_MERGED_DIR, help="Merged SFT checkpoint (policy init + reference).")
    p.add_argument("--train-file", default="data/processed/grpo_train.jsonl")
    p.add_argument("--output-dir", default=None, help=f"Default {GRPO_OUTPUT_DIR}.")
    p.add_argument("--max-steps", type=int, default=None, help="e.g. 20 for the smoke test (default 300).")
    p.add_argument("--beta", type=float, default=None, help="KL coefficient (default 0.04).")
    p.add_argument("--reference-free", action="store_true", help="beta=0.0 and ref_model=None.")
    p.add_argument("--dtype", default=None, choices=DTYPE_CHOICES, help="Weight dtype override for OOM recovery.")
    p.add_argument("--limit", type=int, default=None, help="Use only the first N GRPO prompts.")
    p.add_argument("--report-to", default=None, help="e.g. wandb (default from config: none).")
    return p


def summary_path(output_dir: str) -> str:
    """Keep the main run's summary name stable; ablations with their own --output-dir get their own file."""
    if Path(output_dir).resolve() == Path(GRPO_OUTPUT_DIR).resolve():
        return "reports/grpo_train_summary.json"
    return f"reports/{Path(output_dir).name}_train_summary.json"


def resolve_training_kwargs(args: argparse.Namespace, dtype: torch.dtype) -> tuple[dict[str, Any], dict]:
    training_overrides, lora_overrides = load_stage_overrides(args.config)
    kwargs = {**GRPO_TRAINING_DEFAULTS, **training_overrides}
    for key, value in (("output_dir", args.output_dir), ("max_steps", args.max_steps), ("beta", args.beta)):
        if value is not None:
            kwargs[key] = value
    if args.reference_free:
        kwargs["beta"] = 0.0
    if args.report_to:
        kwargs["report_to"] = args.report_to
    kwargs["fp16"] = False
    kwargs["bf16"] = bool(torch.cuda.is_available() and dtype == torch.bfloat16)
    configure_reporting(kwargs)
    return kwargs, lora_overrides


def prompt_token_length(prompt: list[dict[str, str]], tokenizer) -> int:
    text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_grpo_dataset(path: str, tokenizer, max_prompt_length: int, limit: int | None):
    from datasets import Dataset

    rows = read_jsonl(path, limit=limit)
    kept = [
        {"prompt": r["prompt"], "gold_answer": r["gold_answer"]}
        for r in rows
        if prompt_token_length(r["prompt"], tokenizer) <= max_prompt_length
    ]
    if len(kept) < len(rows):
        print(f"[grpo] dropped {len(rows) - len(kept)} prompts longer than max_prompt_length={max_prompt_length}")
    return Dataset.from_list(kept)


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    args = build_parser().parse_args(argv)
    device = resolve_device()
    dtype = resolve_dtype(args.dtype)
    kwargs, lora_overrides = resolve_training_kwargs(args, dtype)
    reference = "none (beta=0.0, ref_model=None)" if kwargs["beta"] == 0.0 else "frozen SFT-merged (adapter disabled)"
    print(f"[grpo] device={device} dtype={dtype} beta={kwargs['beta']} reference={reference}")
    print(f"[grpo] policy init={args.model_path} -> {kwargs['output_dir']} (max_steps={kwargs['max_steps']})")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=dtype)
    train_dataset = build_grpo_dataset(args.train_file, tokenizer, kwargs["max_prompt_length"], args.limit)

    grpo_args, _ = build_trainer_config(GRPOConfig, kwargs)
    monitor = RewardVarianceMonitor()
    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        reward_funcs=[format_reward, accuracy_reward],
        args=grpo_args,
        train_dataset=train_dataset,
        peft_config=build_lora_config(lora_overrides),
        processing_class=tokenizer,
        callbacks=[monitor],
    )
    if kwargs["beta"] == 0.0 and "ref_model" in inspect.signature(GRPOTrainer.__init__).parameters:
        trainer_kwargs["ref_model"] = None
    trainer = GRPOTrainer(**trainer_kwargs)

    start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - start
    trainer.save_model(kwargs["output_dir"])
    tokenizer.save_pretrained(kwargs["output_dir"])

    verdict = monitor.verdict()
    write_run_summary(
        summary_path(kwargs["output_dir"]),
        {
            "stage": "grpo",
            "policy_init": args.model_path,
            "adapter_dir": kwargs["output_dir"],
            "reference": reference,
            "device": device,
            "dtype": str(dtype),
            "train_prompts": len(train_dataset),
            "global_steps": trainer.state.global_step,
            "wall_time_sec": round(wall, 1),
            "peak_memory_gb": peak_memory_gb(device),
            "config": {k: v for k, v in kwargs.items() if k != "report_to"},
            "reward_variance": verdict,
            "log_history_tail": log_history_tail(trainer.state.log_history),
        },
    )
    if not (verdict["logged_reward_std"] or verdict["logged_frac_reward_zero_std"]):
        print("[grpo] WARNING: no reward statistics were logged (max_steps < logging_steps?); variance not verified.")
    elif not verdict["nonzero_reward_variance"]:
        print("[grpo] FAILED: every prompt group had zero reward variance -> no learning signal.")
        sys.exit(1)
    print(f"[grpo] done in {wall / 60:.1f} min; adapter saved to {kwargs['output_dir']}")


if __name__ == "__main__":
    main()
