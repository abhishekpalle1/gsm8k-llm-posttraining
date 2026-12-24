"""Accuracy reward: +1.0 when the `<answer>` value matches `gold_answer` (math-verify or 1e-5 tolerance)."""

from __future__ import annotations

from typing import Any

from src.evaluation.answer_extractor import extract_strict_answer, is_correct
from src.rewards.format_reward import completion_to_text

ACCURACY_REWARD = 1.0


def accuracy_reward(completions: list[Any], gold_answer: list[str] | None = None, **kwargs: Any) -> list[float]:
    """`gold_answer` is forwarded by GRPOTrainer from the dataset column of the same name."""
    targets = gold_answer if gold_answer is not None else kwargs.get("answer")
    if targets is None:
        raise ValueError("accuracy_reward requires a `gold_answer` column in the training dataset")
    if len(targets) != len(completions):
        raise ValueError(f"Got {len(completions)} completions but {len(targets)} gold answers")
    rewards = []
    for completion, gold in zip(completions, targets, strict=True):
        pred = extract_strict_answer(completion_to_text(completion))
        rewards.append(ACCURACY_REWARD if is_correct(pred, gold) else 0.0)
    return rewards
