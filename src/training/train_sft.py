"""Phase 3: Stage 1 SFT with standard LoRA (FP32 on MPS, BF16 on CUDA), then merge for the GRPO handoff.

    uv run python -m src.training.train_sft --audit-only   # label-masking / <|im_end|> gate, no training
    uv run python -m src.training.train_sft                # audit -> train -> save adapter -> merge -> sanity
    uv run python -m src.training.train_sft --merge-only   # re-merge an existing adapter + sanity check
    uv run python -m src.training.train_sft --sanity-only  # re-run the 10-example adapter-vs-merged check

Artifacts: LoRA adapter -> ./checkpoints/qwen-gsm8k-sft, merged weights -> ./checkpoints/qwen-gsm8k-sft-merged.
"""

from __future__ import annotations

from src.utils.runtime import configure_mps_env

configure_mps_env()

import argparse  # noqa: E402
import gc  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from src.training.common import (  # noqa: E402
    BASE_MODEL_ID,
    MPS_SAFE_TRAINER_DEFAULTS,
    SFT_ADAPTER_DIR,
    SFT_MERGED_DIR,
    build_lora_config,
    build_trainer_config,
    configure_reporting,
    load_stage_overrides,
    log_history_tail,
    write_run_summary,
)
from src.training.sft_audit import audit_batch, tokenize_sft_example  # noqa: E402
from src.utils.io import read_jsonl, write_json  # noqa: E402
from src.utils.runtime import default_dtype, peak_memory_gb, resolve_device  # noqa: E402

SFT_TRAINING_DEFAULTS = {
    "output_dir": SFT_ADAPTER_DIR,
    "max_length": 1024,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "num_train_epochs": 2,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "logging_steps": 10,
    "save_strategy": "epoch",
    "report_to": "none",
    "seed": 42,
    **MPS_SAFE_TRAINER_DEFAULTS,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/sft_config.yaml", help="YAML overrides (training:/lora:).")
    p.add_argument("--model", default=BASE_MODEL_ID)
    p.add_argument("--train-file", default="data/processed/sft_train.jsonl")
    p.add_argument("--val-file", default="data/processed/val.jsonl")
    p.add_argument("--output-dir", default=None, help=f"Adapter dir (default {SFT_ADAPTER_DIR}).")
    p.add_argument("--merged-dir", default=SFT_MERGED_DIR)
    p.add_argument("--limit", type=int, default=None, help="Use only the first N SFT rows (smoke runs).")
    p.add_argument("--max-steps", type=int, default=None, help="Override epochs with a fixed step budget.")
    p.add_argument("--report-to", default=None, help="e.g. wandb (default from config: none).")
    p.add_argument("--num-sanity", type=int, default=10, help="val.jsonl rows for the merge sanity check.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true", help="Run the label-masking/EOS audit and exit.")
    mode.add_argument("--merge-only", action="store_true", help="Skip training; merge the saved adapter.")
    mode.add_argument("--sanity-only", action="store_true", help="Only compare adapter vs merged outputs.")
    p.add_argument("--skip-merge", action="store_true", help="Train and save the adapter without merging.")
    return p


def resolve_training_kwargs(args: argparse.Namespace) -> tuple[dict, dict]:
    training_overrides, lora_overrides = load_stage_overrides(args.config)
    kwargs = {**SFT_TRAINING_DEFAULTS, **training_overrides}
    kwargs["bf16"] = torch.cuda.is_available()
    if args.output_dir:
        kwargs["output_dir"] = args.output_dir
    if args.max_steps is not None:
        kwargs["max_steps"] = args.max_steps
    if args.report_to:
        kwargs["report_to"] = args.report_to
    configure_reporting(kwargs)
    return kwargs, lora_overrides


def build_sft_dataset(path: str, tokenizer, max_length: int, limit: int | None):
    from datasets import Dataset

    rows = read_jsonl(path, limit=limit)
    features = [tokenize_sft_example(r["messages"], tokenizer) for r in rows]
    kept = [f for f in features if len(f["input_ids"]) <= max_length]
    dropped = len(features) - len(kept)
    if dropped:
        print(f"[sft] dropped {dropped} rows longer than max_length={max_length} (truncation would cut EOS)")
    return Dataset.from_list(kept), dropped


def run_audit(trainer, tokenizer) -> list[dict]:
    """Hard gate: decode the first real dataloader batch and check masking + EOS on every row."""
    batch = next(iter(trainer.get_train_dataloader()))
    reports = audit_batch(batch, tokenizer)
    first = reports[0]
    print(f"[audit] PASSED on {len(reports)} rows of the first training batch")
    print(f"[audit] row0: {first['num_masked']} masked prompt tokens, {first['num_active']} active labels")
    print(f"[audit] row0 completion head: {first['completion_head']!r}")
    print(f"[audit] row0 completion tail: {first['completion_tail']!r}")
    return reports


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def train(args: argparse.Namespace) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    kwargs, lora_overrides = resolve_training_kwargs(args)
    device = resolve_device()
    dtype = default_dtype()
    print(f"[sft] device={device} dtype={dtype} output_dir={kwargs['output_dir']}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    train_dataset, dropped = build_sft_dataset(args.train_file, tokenizer, kwargs["max_length"], args.limit)

    sft_args, _ = build_trainer_config(SFTConfig, kwargs)
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        peft_config=build_lora_config(lora_overrides),
        processing_class=tokenizer,
    )

    audit = run_audit(trainer, tokenizer)
    write_json({"passed": True, "rows": audit}, "reports/sft_label_audit.json")
    if args.audit_only:
        return kwargs["output_dir"]

    start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - start
    trainer.save_model(kwargs["output_dir"])
    tokenizer.save_pretrained(kwargs["output_dir"])
    write_run_summary(
        "reports/sft_train_summary.json",
        {
            "stage": "sft",
            "model": args.model,
            "adapter_dir": kwargs["output_dir"],
            "device": device,
            "dtype": str(dtype),
            "train_rows": len(train_dataset),
            "dropped_overlength_rows": dropped,
            "global_steps": trainer.state.global_step,
            "wall_time_sec": round(wall, 1),
            "peak_memory_gb": peak_memory_gb(device),
            "config": {k: v for k, v in kwargs.items() if k != "report_to"},
            "log_history_tail": log_history_tail(trainer.state.log_history),
        },
    )
    del trainer, model
    _release_memory()
    return kwargs["output_dir"]


def merge_adapter(base_model: str, adapter_dir: str, merged_dir: str) -> None:
    """`merge_and_unload()` the SFT LoRA into the base weights and save a standalone checkpoint."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[merge] {base_model} + {adapter_dir} -> {merged_dir}")
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=default_dtype())
    merged = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    merged.save_pretrained(merged_dir)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(merged_dir)
    del merged, model
    _release_memory()


def sanity_check(base_model: str, adapter_dir: str, merged_dir: str, val_file: str, n: int) -> dict:
    """Greedy-decode n val rows with the unmerged adapter and with the merged checkpoint; compare."""
    from src.evaluation.generation import generate_completions, load_model_and_tokenizer
    from src.evaluation.metrics import score_completion

    device = resolve_device()
    rows = read_jsonl(val_file, limit=n)
    prompts = [r["prompt"] for r in rows]
    outputs = {}
    for label, path, adapters, merge in (
        ("adapter", base_model, [adapter_dir], False),
        ("merged", merged_dir, [], True),
    ):
        model, tokenizer = load_model_and_tokenizer(
            path, adapters, dtype=default_dtype(), device=device, tokenizer_path=base_model, merge_adapters=merge
        )
        gens = generate_completions(model, tokenizer, prompts, temperature=0.0, device=device)
        outputs[label] = [score_completion(g[0]["text"], r["gold_answer"]) for g, r in zip(gens, rows, strict=True)]
        del model, tokenizer
        _release_memory()

    mismatches = []
    for i, (a, m) in enumerate(zip(outputs["adapter"], outputs["merged"], strict=True)):
        if a["format_valid"] != m["format_valid"] or a["strict_pred"] != m["strict_pred"]:
            mismatches.append({"index": i, "adapter": a["completion"], "merged": m["completion"]})
    report = {
        "num_examples": len(rows),
        "adapter_format_compliance": sum(s["format_valid"] for s in outputs["adapter"]) / max(len(rows), 1),
        "merged_format_compliance": sum(s["format_valid"] for s in outputs["merged"]) / max(len(rows), 1),
        "adapter_correct": sum(s["strict_correct"] for s in outputs["adapter"]),
        "merged_correct": sum(s["strict_correct"] for s in outputs["merged"]),
        "mismatches": mismatches,
        "passed": not mismatches,
    }
    write_json(report, "reports/sft_merge_sanity.json")
    status = "PASSED" if report["passed"] else f"FAILED ({len(mismatches)} mismatches)"
    print(
        f"[sanity] {status}: format {report['adapter_format_compliance']:.0%} (adapter) vs "
        f"{report['merged_format_compliance']:.0%} (merged); correct {report['adapter_correct']} vs "
        f"{report['merged_correct']} of {len(rows)}"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    adapter_dir = args.output_dir or resolve_training_kwargs(args)[0]["output_dir"]

    if not (args.merge_only or args.sanity_only):
        adapter_dir = train(args)
        if args.audit_only:
            return
    if args.skip_merge:
        return
    if not args.sanity_only:
        merge_adapter(args.model, adapter_dir, args.merged_dir)
    if not Path(args.merged_dir).exists():
        sys.exit(f"[sanity] merged checkpoint not found: {args.merged_dir}")
    report = sanity_check(args.model, adapter_dir, args.merged_dir, args.val_file, args.num_sanity)
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
