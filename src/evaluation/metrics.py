"""Per-completion scoring and aggregate metrics.

Correctness is reported in two modes:
  * flexible - answer parsed by `extract_flexible_answer` (fair to the unformatted base model; headline EM)
  * strict   - answer must come from a well-formed `<think>/<answer>` completion (what GRPO is rewarded for)
"""

from __future__ import annotations

from collections.abc import Sequence
from math import comb
from statistics import mean
from typing import Any

from src.evaluation.answer_extractor import (
    extract_flexible_answer,
    extract_strict_answer,
    has_valid_format,
    is_correct,
)


def score_completion(text: str, gold: str, num_tokens: int | None = None, clipped: bool = False) -> dict[str, Any]:
    format_valid = has_valid_format(text)
    strict_pred = extract_strict_answer(text)
    flexible_pred = extract_flexible_answer(text)
    return {
        "completion": text,
        "format_valid": format_valid,
        "strict_pred": strict_pred,
        "flexible_pred": flexible_pred,
        "correct": is_correct(flexible_pred, gold),
        "strict_correct": format_valid and is_correct(strict_pred, gold),
        "num_tokens": num_tokens if num_tokens is not None else len(text.split()),
        "clipped": bool(clipped),
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021) from n samples with c correct."""
    if n < k:
        raise ValueError(f"Need at least k={k} samples, got n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def _rate(values: Sequence[bool]) -> float:
    return float(mean(values)) if values else 0.0


def _mean_or_none(values: Sequence[float]) -> float | None:
    return float(mean(values)) if values else None


def aggregate_greedy(scored: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Greedy (T=0.0) metrics over one scored completion per example."""
    n = len(scored)
    formatted = [s for s in scored if s["format_valid"]]
    lengths = [s["num_tokens"] for s in scored]
    return {
        "num_examples": n,
        "greedy_em": _rate([s["correct"] for s in scored]),
        "greedy_em_strict": _rate([s["strict_correct"] for s in scored]),
        "format_compliance": _rate([s["format_valid"] for s in scored]),
        "conditional_accuracy": _rate([s["strict_correct"] for s in formatted]) if formatted else None,
        "format_valid_but_wrong_rate": _rate([s["format_valid"] and not s["strict_correct"] for s in scored]),
        "mean_completion_length": _mean_or_none(lengths),
        "mean_length_correct": _mean_or_none([s["num_tokens"] for s in scored if s["correct"]]),
        "mean_length_incorrect": _mean_or_none([s["num_tokens"] for s in scored if not s["correct"]]),
        "clipped_ratio": _rate([s["clipped"] for s in scored]),
    }


def aggregate_sampled(samples: Sequence[Sequence[dict[str, Any]]], ks: Sequence[int] = (1, 4)) -> dict[str, Any]:
    """Pass@k (T=0.7) over `samples[i]` = the n scored completions for example i."""
    if not samples:
        return {}
    flat = [s for group in samples for s in group]
    out: dict[str, Any] = {"samples_per_example": len(samples[0])}
    for key, suffix in (("correct", ""), ("strict_correct", "_strict")):
        for k in ks:
            out[f"pass@{k}{suffix}"] = float(
                mean(pass_at_k(len(group), sum(s[key] for s in group), k) for group in samples)
            )
    out["sampled_format_compliance"] = _rate([s["format_valid"] for s in flat])
    out["sampled_mean_completion_length"] = _mean_or_none([s["num_tokens"] for s in flat])
    out["sampled_clipped_ratio"] = _rate([s["clipped"] for s in flat])
    return out
