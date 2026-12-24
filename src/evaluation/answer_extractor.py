"""Answer extraction and numeric verification shared by evaluation and GRPO rewards."""

from __future__ import annotations

import re

try:
    from math_verify import parse, verify
except ImportError:  # pragma: no cover - exercised only when math-verify is not installed
    parse = verify = None

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_FORMAT_RE = re.compile(r"^<think>([\s\S]*?)</think>\s*<answer>([\s\S]*?)</answer>$")
_TAGS = ("<think>", "</think>", "<answer>", "</answer>")
_NUMBER_RE = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
FLOAT_TOLERANCE = 1e-5


def extract_strict_answer(text: str) -> str:
    """Inner text of the first `<answer>...</answer>` block, or `""`."""
    match = _ANSWER_RE.search(text or "")
    return match.group(1).strip() if match else ""


def extract_flexible_answer(text: str) -> str:
    """Strict answer if present, else the number after `####`, else the last number in the text."""
    text = text or ""
    strict = extract_strict_answer(text)
    if strict:
        return strict
    if "####" in text:
        tail = text.split("####")[-1]
        numbers = _NUMBER_RE.findall(tail)
        return numbers[0].replace(",", "") if numbers else tail.replace(",", "").strip()
    numbers = _NUMBER_RE.findall(text)
    return numbers[-1].replace(",", "") if numbers else ""


def has_valid_format(text: str) -> bool:
    """Whole (trimmed) completion is `<think>non-empty</think> <answer>non-empty</answer>` with no stray tags."""
    match = _FORMAT_RE.match((text or "").strip())
    if not match:
        return False
    think, answer = match.group(1), match.group(2)
    if not think.strip() or not answer.strip():
        return False
    return not any(tag in think or tag in answer for tag in _TAGS)


def _to_float(value: str) -> float:
    cleaned = value.strip().replace(",", "").replace("$", "").rstrip(".").strip()
    return float(cleaned)


def is_correct(pred: str, gold: str) -> bool:
    """Numeric equivalence via math-verify, with a |pred - gold| < 1e-5 float fallback."""
    if not pred or gold is None:
        return False
    pred, gold = str(pred), str(gold)
    if parse is not None:
        try:
            if verify(parse(gold), parse(pred)):
                return True
        except Exception:
            pass
    try:
        return abs(_to_float(pred) - _to_float(gold)) < FLOAT_TOLERANCE
    except ValueError:
        return pred.strip().lower() == gold.strip().lower()
