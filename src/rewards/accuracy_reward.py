"""Accuracy reward: +1.0 when the completion has valid `<think>`/`<answer>` XML and the `<answer>` value matches
`gold_answer` (math-verify or 1e-5 tolerance). Invalid XML earns 0.0, matching the strict evaluation metric."""

from __future__ import annotations

from typing import Any

from src.evaluation.answer_extractor import extract_strict_answer, has_valid_format, is_correct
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
        text = completion_to_text(completion)
        if not has_valid_format(text):
            rewards.append(0.0)
            continue
        rewards.append(ACCURACY_REWARD if is_correct(extract_strict_answer(text), gold) else 0.0)
    return rewards
