"""Phase 2/5 evaluation harness.

    uv run python -m src.evaluation.evaluate --name baseline
    uv run python -m src.evaluation.evaluate --name sft --adapter ./checkpoints/qwen-gsm8k-sft
    uv run python -m src.evaluation.evaluate --name grpo \
        --model ./checkpoints/qwen-gsm8k-sft-merged --adapter ./checkpoints/qwen-gsm8k-grpo

Greedy EM is decoded at T=0.0; Pass@1 / Pass@4 use 4 samples per prompt at T=0.7.
Writes reports/<name>_eval.jsonl (per-example, gitignored) and reports/<name>_summary.json.
"""

from __future__ import annotations

from src.utils.runtime import configure_mps_env

configure_mps_env()

import argparse  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from src.evaluation.generation import generate_completions, load_model_and_tokenizer  # noqa: E402
from src.evaluation.metrics import aggregate_greedy, aggregate_sampled, score_completion  # noqa: E402
from src.utils.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from src.utils.runtime import DTYPE_CHOICES, peak_memory_gb, resolve_device, resolve_dtype  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL_ID, help="HF id or local path of the (merged) base weights.")
    p.add_argument(
        "--adapter", action="append", default=[], help="LoRA adapter dir; repeat to stack (merged in order)."
    )
    p.add_argument("--data", default="data/processed/test.jsonl")
    p.add_argument("--name", default="baseline", help="Report prefix, e.g. baseline / sft / grpo.")
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows (smoke runs).")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--num-samples", type=int, default=4, help="Samples per prompt for Pass@k.")
    p.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for Pass@k.")
    p.add_argument("--no-sampling", action="store_true", help="Greedy metrics only (skip Pass@k).")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPE_CHOICES])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--min-format-compliance",
        type=float,
        default=None,
        help="Exit non-zero if greedy format compliance is below this fraction (Phase 3 exit gate: 0.9).",
    )
    return p


def run(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype)
    rows = read_jsonl(args.data, limit=args.limit)
    prompts = [r["prompt"] for r in rows]
    golds = [r["gold_answer"] for r in rows]
    print(f"[evaluate] {len(rows)} rows from {args.data} | model={args.model} adapters={args.adapter}")
    print(f"[evaluate] device={device} dtype={dtype}")

    start = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter, dtype=dtype, device=device)
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, device=device)

    greedy = generate_completions(model, tokenizer, prompts, temperature=0.0, **gen_kwargs)
    greedy_scored = [
        score_completion(g[0]["text"], gold, g[0]["num_tokens"], g[0]["clipped"])
        for g, gold in zip(greedy, golds, strict=True)
    ]
    summary = {"greedy": aggregate_greedy(greedy_scored)}

    sampled_scored: list[list[dict]] = [[] for _ in rows]
    if not args.no_sampling and args.num_samples > 0:
        sampled = generate_completions(
            model,
            tokenizer,
            prompts,
            temperature=args.temperature,
            num_return_sequences=args.num_samples,
            **gen_kwargs,
        )
        sampled_scored = [
            [score_completion(s["text"], gold, s["num_tokens"], s["clipped"]) for s in group]
            for group, gold in zip(sampled, golds, strict=True)
        ]
        ks = [k for k in (1, 4) if k <= args.num_samples]
        summary["sampled"] = aggregate_sampled(sampled_scored, ks=ks)

    summary["run"] = {
        "name": args.name,
        "model": args.model,
        "adapters": args.adapter,
        "data": args.data,
        "num_examples": len(rows),
        "device": device,
        "dtype": str(dtype),
        "max_new_tokens": args.max_new_tokens,
        "sample_temperature": args.temperature,
        "wall_time_sec": round(time.perf_counter() - start, 1),
        "peak_memory_gb": peak_memory_gb(device),
    }

    out_dir = Path(args.output_dir)
    records = [
        {
            "index": i,
            "question": prompts[i][-1]["content"],
            "gold_answer": golds[i],
            "greedy": greedy_scored[i],
            "samples": sampled_scored[i],
        }
        for i in range(len(rows))
    ]
    write_jsonl(records, out_dir / f"{args.name}_eval.jsonl")
    write_json(summary, out_dir / f"{args.name}_summary.json")
    print(f"[evaluate] wrote {out_dir / (args.name + '_eval.jsonl')} and {args.name}_summary.json")
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = run(args)
    for section in ("greedy", "sampled"):
        for key, value in summary.get(section, {}).items():
            print(f"  {section}.{key}: {value:.4f}" if isinstance(value, float) else f"  {section}.{key}: {value}")
    if args.min_format_compliance is not None:
        compliance = summary["greedy"]["format_compliance"]
        if compliance < args.min_format_compliance:
            print(f"[evaluate] GATE FAILED: format compliance {compliance:.3f} < {args.min_format_compliance}")
            sys.exit(1)
        print(f"[evaluate] GATE PASSED: format compliance {compliance:.3f} >= {args.min_format_compliance}")


if __name__ == "__main__":
    main()
