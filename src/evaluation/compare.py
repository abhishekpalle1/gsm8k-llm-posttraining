"""Phase 5: per-example model diff and the final comparison table.

    uv run python -m src.evaluation.compare diff reports/sft_eval.jsonl reports/grpo_eval.jsonl --labels SFT GRPO
    uv run python -m src.evaluation.compare table reports/baseline_summary.json \
        reports/sft_summary.json reports/grpo_summary.json --labels Base SFT GRPO
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.utils.io import read_jsonl, write_jsonl


def diff_reports(
    a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], key: str = "correct"
) -> dict[str, list[int]]:
    """Bucket example indices by greedy correctness transition from report `a` to report `b`."""
    if len(a) != len(b):
        raise ValueError(f"Reports cover different example counts: {len(a)} vs {len(b)}")
    buckets: dict[str, list[int]] = {"both_correct": [], "fixed": [], "regressed": [], "both_wrong": []}
    for ra, rb in zip(a, b, strict=True):
        if ra["gold_answer"] != rb["gold_answer"]:
            raise ValueError(f"Example {ra['index']} differs between reports; were they run on the same split?")
        ca, cb = ra["greedy"][key], rb["greedy"][key]
        bucket = "both_correct" if ca and cb else "fixed" if cb else "regressed" if ca else "both_wrong"
        buckets[bucket].append(ra["index"])
    return buckets


def _fmt(value: Any, pct: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}" if pct else f"{value:.1f}"


def comparison_table(summaries: Sequence[dict[str, Any]], labels: Sequence[str]) -> str:
    rows = [
        ("Greedy Exact Match (T=0, %)", lambda s: _fmt(s["greedy"]["greedy_em"])),
        ("Greedy EM, strict format (%)", lambda s: _fmt(s["greedy"]["greedy_em_strict"])),
        ("Sampled Pass@1 (T=0.7, %)", lambda s: _fmt(s.get("sampled", {}).get("pass@1"))),
        ("Sampled Pass@4 (T=0.7, %)", lambda s: _fmt(s.get("sampled", {}).get("pass@4"))),
        ("Format Compliance (%)", lambda s: _fmt(s["greedy"]["format_compliance"])),
        ("Conditional Accuracy (%)", lambda s: _fmt(s["greedy"]["conditional_accuracy"])),
        ("Format-Valid-but-Wrong (%)", lambda s: _fmt(s["greedy"]["format_valid_but_wrong_rate"])),
        ("Mean Completion Length (tokens)", lambda s: _fmt(s["greedy"]["mean_completion_length"], pct=False)),
        ("Clipped Ratio (%)", lambda s: _fmt(s["greedy"]["clipped_ratio"])),
        (
            "Peak Memory (GB) / Eval Wall Time (min)",
            lambda s: (
                f"{_fmt(s['run'].get('peak_memory_gb'), pct=False)} / {_fmt(s['run']['wall_time_sec'] / 60, pct=False)}"
            ),
        ),
    ]
    lines = ["| Evaluation Dimension | " + " | ".join(labels) + " |", "| :--- |" + " :--- |" * len(labels)]
    lines += [f"| {name} | " + " | ".join(fn(s) for s in summaries) + " |" for name, fn in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("diff", help="Correctness transitions between two *_eval.jsonl reports.")
    d.add_argument("report_a")
    d.add_argument("report_b")
    d.add_argument("--labels", nargs=2, default=["A", "B"])
    d.add_argument("--strict", action="store_true", help="Use strict (format-required) correctness.")
    d.add_argument("--output", default=None, help="Optional JSONL of changed examples.")
    t = sub.add_parser("table", help="Markdown comparison table from *_summary.json files.")
    t.add_argument("summaries", nargs="+")
    t.add_argument("--labels", nargs="+", default=None)
    args = parser.parse_args(argv)

    if args.command == "diff":
        a, b = read_jsonl(args.report_a), read_jsonl(args.report_b)
        buckets = diff_reports(a, b, key="strict_correct" if args.strict else "correct")
        la, lb = args.labels
        print("| Transition | Count |\n| :--- | ---: |")
        print(f"| {la} correct & {lb} correct | {len(buckets['both_correct'])} |")
        print(f"| {la} failure -> {lb} success | {len(buckets['fixed'])} |")
        print(f"| {la} success -> {lb} regression | {len(buckets['regressed'])} |")
        print(f"| both wrong | {len(buckets['both_wrong'])} |")
        if args.output:
            changed = [
                {
                    "index": i,
                    "transition": name,
                    "question": a[i]["question"],
                    "gold_answer": a[i]["gold_answer"],
                    la: a[i]["greedy"]["completion"],
                    lb: b[i]["greedy"]["completion"],
                }
                for name in ("fixed", "regressed")
                for i in buckets[name]
            ]
            write_jsonl(changed, args.output)
    else:
        summaries = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.summaries]
        labels = args.labels or [s["run"]["name"] for s in summaries]
        print(comparison_table(summaries, labels))


if __name__ == "__main__":
    main()
