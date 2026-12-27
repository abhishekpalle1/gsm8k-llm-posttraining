"""Rejection-sampling Fine-Tuning (RFT) data: keep the model's own strict-correct rollouts as SFT targets.

    uv run python -m src.data.build_rft_data            # sft_train.jsonl -> data/processed/rft_train.jsonl
    uv run python -m src.data.build_rft_data --limit 20 \
        --output data/processed/rft_smoke.jsonl --summary reports/rft_smoke_summary.json

For every prompt, K completions are sampled from `--model` at temperature T with plain temperature sampling
(top_p=1, top_k off, no repetition penalty; the same GenerationConfig as `src.evaluation.generation`).
A completion is a *winner* only if it is strict-correct, i.e. `has_valid_format(text)` and
`is_correct(extract_strict_answer(text), gold_answer)`, and it stopped on EOS (clipped rollouts are dropped).

Selection: up to `--max-per-prompt` distinct winners are kept per prompt, in generation order. The K samples are
i.i.d. draws, so "first" is an unbiased (seeded) random pick that does not favour shorter or longer traces.

Winners are written as `{"messages": [system, user, assistant]}` rows (the format `src.training.train_sft`
reads), with the prompt rebuilt by `src.data.prepare_data.build_prompt` so the system prompt is identical
to SFT/GRPO/evaluation. Input rows may be SFT rows (`{"messages": [...]}`, gold read from the assistant
`<answer>`) or prompt rows (`{"prompt": [...], "gold_answer": ...}`, e.g. grpo_train.jsonl).
"""

from __future__ import annotations

from src.utils.runtime import configure_mps_env

configure_mps_env()

import argparse  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

from src.data.prepare_data import SYSTEM_PROMPT, build_prompt  # noqa: E402
from src.evaluation.answer_extractor import extract_strict_answer, has_valid_format, is_correct  # noqa: E402
from src.utils.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from src.utils.runtime import DTYPE_CHOICES  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SELECTION_POLICY = "first distinct strict winners in generation order (i.i.d. samples, seeded)"

GenerateFn = Callable[[list[list[dict[str, str]]]], list[list[dict[str, Any]]]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL_ID, help="HF id or local path of the sampling policy.")
    p.add_argument("--data", default="data/processed/sft_train.jsonl", help="SFT rows or prompt+gold_answer rows.")
    p.add_argument("--output", default="data/processed/rft_train.jsonl")
    p.add_argument("--summary", default="reports/rft_data_summary.json")
    p.add_argument("--num-samples", "-K", type=int, default=4, help="Completions sampled per prompt (K).")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=None, help="Use only the first N rows (smoke runs).")
    p.add_argument("--max-per-prompt", type=int, default=1, help="Max distinct winners kept per prompt.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8, help="Prompts per generate() call (each x K sequences).")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPE_CHOICES])
    p.add_argument(
        "--baseline-summary",
        default="reports/baseline_summary.json",
        help="Optional eval summary whose greedy mean completion length is copied into the RFT summary.",
    )
    return p


def load_examples(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize SFT rows or prompt rows to `{question, gold_answer, prompt, reference_completion}`."""
    examples = []
    for i, row in enumerate(rows):
        reference = None
        if "messages" in row:
            messages = row["messages"]
            reference = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), None)
            gold = row.get("gold_answer") or (extract_strict_answer(reference) if reference else "")
        elif "prompt" in row:
            messages = row["prompt"]
            gold = row.get("gold_answer", "")
        else:
            raise ValueError(f"Row {i} has neither 'messages' nor 'prompt'")
        question = next((m["content"] for m in messages if m["role"] == "user"), "")
        if not question or gold in (None, ""):
            raise ValueError(f"Row {i} needs a user question and a gold answer")
        examples.append(
            {
                "question": question,
                "gold_answer": str(gold),
                "prompt": build_prompt(question),
                "reference_completion": reference,
            }
        )
    return examples


def is_strict_winner(completion: dict[str, Any], gold_answer: str) -> bool:
    """Valid XML, correct `<answer>`, and stopped on EOS (the same bar as `greedy_em_strict`, plus no clipping)."""
    text = completion.get("text", "")
    if completion.get("clipped", False) or not has_valid_format(text):
        return False
    return is_correct(extract_strict_answer(text), gold_answer)


def select_winners(completions: Sequence[dict[str, Any]], gold_answer: str, max_per_prompt: int) -> list[dict]:
    """Up to `max_per_prompt` distinct strict winners, in generation order, with surrounding whitespace removed."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for completion in completions:
        if len(kept) >= max_per_prompt:
            break
        if not is_strict_winner(completion, gold_answer):
            continue
        # Stripped so the SFT audit sees `<think>` first and `</answer>` directly before `<|im_end|>`.
        text = completion["text"].strip()
        if text in seen:
            continue
        seen.add(text)
        kept.append({**completion, "text": text})
    return kept


def to_sft_row(example: dict[str, Any], completion_text: str) -> dict[str, Any]:
    return {"messages": [*example["prompt"], {"role": "assistant", "content": completion_text}]}


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def build_rft_rows(
    examples: Sequence[dict[str, Any]],
    generate_fn: GenerateFn,
    *,
    max_per_prompt: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample, filter and select; return `(sft_rows, stats)`."""
    if max_per_prompt < 1:
        raise ValueError("max_per_prompt must be >= 1")
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "total_samples": 0,
        "valid_format_samples": 0,
        "strict_correct_samples": 0,
        "clipped_samples": 0,
        "prompts_with_winner": 0,
    }
    sample_tokens: list[int] = []
    winner_tokens: list[int] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        groups = generate_fn([ex["prompt"] for ex in chunk])
        if len(groups) != len(chunk):
            raise ValueError(f"generate_fn returned {len(groups)} groups for {len(chunk)} prompts")
        for example, group in zip(chunk, groups, strict=True):
            gold = example["gold_answer"]
            for completion in group:
                text = completion.get("text", "")
                stats["total_samples"] += 1
                stats["clipped_samples"] += int(bool(completion.get("clipped", False)))
                sample_tokens.append(completion.get("num_tokens", 0))
                if has_valid_format(text):
                    stats["valid_format_samples"] += 1
                    if is_correct(extract_strict_answer(text), gold):
                        stats["strict_correct_samples"] += 1
            winners = select_winners(group, gold, max_per_prompt)
            if winners:
                stats["prompts_with_winner"] += 1
            for winner in winners:
                rows.append(to_sft_row(example, winner["text"]))
                winner_tokens.append(winner.get("num_tokens", 0))
        print(f"[rft] {min(start + batch_size, len(examples))}/{len(examples)} prompts | {len(rows)} rows kept")

    num_prompts = len(examples)
    total = stats["total_samples"]
    stats.update(
        num_prompts=num_prompts,
        rows_written=len(rows),
        coverage_strict_pass_at_k=stats["prompts_with_winner"] / num_prompts if num_prompts else 0.0,
        sample_format_rate=stats["valid_format_samples"] / total if total else 0.0,
        sample_strict_accuracy=stats["strict_correct_samples"] / total if total else 0.0,
        mean_sample_tokens=_mean(sample_tokens),
        mean_winner_tokens=_mean(winner_tokens),
    )
    return rows, stats


def _load_model(args: argparse.Namespace):
    """Seed, resolve device/dtype and load the sampling policy. Returns `(model, tokenizer, device, dtype)`."""
    import random

    import torch

    from src.evaluation.generation import load_model_and_tokenizer
    from src.utils.runtime import resolve_device, resolve_dtype

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype)
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=dtype, device=device)
    return model, tokenizer, device, dtype


def _make_generate_fn(model, tokenizer, args: argparse.Namespace, device: str) -> GenerateFn:
    from src.evaluation.generation import generate_completions

    def generate(prompts: list[list[dict[str, str]]]) -> list[list[dict[str, Any]]]:
        return generate_completions(
            model,
            tokenizer,
            prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            num_return_sequences=args.num_samples,
            batch_size=args.batch_size,
            device=device,
        )

    return generate


def _peak_memory_gb(device: str) -> float | None:
    try:
        from src.utils.runtime import peak_memory_gb

        return peak_memory_gb(device)
    except ImportError:
        return None


def _baseline_mean_length(path: str | None) -> float | None:
    import json
    from pathlib import Path

    if not path or not Path(path).exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("greedy", {}).get("mean_completion_length")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_samples < 1:
        raise ValueError("--num-samples must be >= 1")
    if args.max_per_prompt < 1:
        raise ValueError("--max-per-prompt must be >= 1")
    examples = load_examples(read_jsonl(args.data, limit=args.limit))
    print(
        f"[rft] {len(examples)} prompts from {args.data} | model={args.model} K={args.num_samples} "
        f"T={args.temperature} max_per_prompt={args.max_per_prompt}"
    )

    start = time.perf_counter()
    model, tokenizer, device, dtype = _load_model(args)
    print(f"[rft] device={device} dtype={dtype}")
    generate_fn = _make_generate_fn(model, tokenizer, args, device)
    rows, stats = build_rft_rows(examples, generate_fn, max_per_prompt=args.max_per_prompt, batch_size=args.batch_size)
    wall_time = round(time.perf_counter() - start, 1)

    reference_tokens = [
        len(tokenizer(ex["reference_completion"], add_special_tokens=False)["input_ids"])
        for ex in examples
        if ex["reference_completion"]
    ]
    write_jsonl(rows, args.output)
    count_keys = (
        "num_prompts",
        "prompts_with_winner",
        "rows_written",
        "total_samples",
        "valid_format_samples",
        "strict_correct_samples",
        "clipped_samples",
    )
    summary = {
        "counts": {key: stats[key] for key in count_keys},
        "rates": {
            "coverage_strict_pass_at_k": stats["coverage_strict_pass_at_k"],
            "sample_format_rate": stats["sample_format_rate"],
            "sample_strict_accuracy": stats["sample_strict_accuracy"],
        },
        "lengths_tokens": {
            "mean_winner_tokens": stats["mean_winner_tokens"],
            "mean_sample_tokens": stats["mean_sample_tokens"],
            "mean_reference_target_tokens": _mean(reference_tokens),
            "baseline_greedy_mean_completion_length": _baseline_mean_length(args.baseline_summary),
        },
        "run": {
            "model": args.model,
            "data": args.data,
            "output": args.output,
            "system_prompt": SYSTEM_PROMPT,
            "num_samples": args.num_samples,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "max_per_prompt": args.max_per_prompt,
            "selection": SELECTION_POLICY,
            "seed": args.seed,
            "limit": args.limit,
            "device": device,
            "dtype": str(dtype),
            "wall_time_sec": wall_time,
            "peak_memory_gb": _peak_memory_gb(device),
        },
    }
    write_json(summary, args.summary)
    print(f"[rft] wrote {stats['rows_written']} rows -> {args.output} and summary -> {args.summary}")
    return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    summary = run(build_parser().parse_args(argv))
    counts, rates, lengths = summary["counts"], summary["rates"], summary["lengths_tokens"]
    print(
        f"  coverage (strict pass@K): {counts['prompts_with_winner']}/{counts['num_prompts']} "
        f"= {rates['coverage_strict_pass_at_k']:.4f}"
    )
    print(f"  sample strict accuracy: {rates['sample_strict_accuracy']:.4f}")
    print(
        f"  mean winner tokens: {lengths['mean_winner_tokens']} "
        f"(reference target: {lengths['mean_reference_target_tokens']})"
    )
    return summary


if __name__ == "__main__":
    main()
