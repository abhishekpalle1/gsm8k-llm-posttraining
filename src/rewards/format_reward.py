"""Format reward: +0.2 for a well-formed, non-empty `<think>...</think><answer>...</answer>` completion."""

from __future__ import annotations

from typing import Any

from src.evaluation.answer_extractor import has_valid_format

FORMAT_REWARD = 0.2


def completion_to_text(completion: Any) -> str:
    """Normalize a TRL completion (plain string or conversational message list) to stripped text."""
    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        return str(last.get("content", "") if isinstance(last, dict) else last).strip()
    if isinstance(completion, dict):
        return str(completion.get("content", "")).strip()
    return str(completion).strip()


def format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    return [FORMAT_REWARD if has_valid_format(completion_to_text(c)) else 0.0 for c in completions]
