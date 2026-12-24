"""SFT tokenization with explicit prompt masking, plus the label-masking / EOS acceptance audit.

Kept free of torch / transformers imports so the audit logic is unit-testable offline with a fake tokenizer.
Tensors are accepted anywhere a list is (they are converted with `.tolist()`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

IGNORE_INDEX = -100
EOS_TOKEN = "<|im_end|>"
ANSWER_CLOSE = "</answer>"


def _as_list(values: Any) -> list[int]:
    return values.tolist() if hasattr(values, "tolist") else list(values)


def tokenize_sft_example(
    messages: Sequence[dict[str, str]], tokenizer, eos_token: str = EOS_TOKEN
) -> dict[str, list[int]]:
    """Tokenize a `{"messages": [system, user, assistant]}` record into `input_ids` + `labels`.

    The prompt (everything up to and including `<|im_start|>assistant\\n`) is labelled -100; the assistant
    reply through its terminating `<|im_end|>` keeps active labels. The chat-template newline after the
    final `<|im_end|>` is dropped so the sequence ends on the stop token.
    """
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("The last SFT message must be the assistant target")
    prompt_text = tokenizer.apply_chat_template(list(messages[:-1]), tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(list(messages), tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template rendering of the prompt is not a prefix of the full conversation")
    completion_text = full_text[len(prompt_text) :]
    eos_at = completion_text.rfind(eos_token)
    if eos_at == -1:
        raise ValueError(f"Rendered assistant turn does not contain {eos_token!r}")
    completion_text = completion_text[: eos_at + len(eos_token)]

    prompt_ids = _as_list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    completion_ids = _as_list(tokenizer(completion_text, add_special_tokens=False)["input_ids"])
    return {
        "input_ids": prompt_ids + completion_ids,
        "labels": [IGNORE_INDEX] * len(prompt_ids) + completion_ids,
    }


def audit_example(
    input_ids: Any,
    labels: Any,
    tokenizer,
    attention_mask: Any | None = None,
    eos_token: str = EOS_TOKEN,
    answer_close: str = ANSWER_CLOSE,
) -> dict[str, Any]:
    """Hard acceptance gate for one (possibly right-padded) training row. Raises AssertionError on failure."""
    ids, labs = _as_list(input_ids), _as_list(labels)
    if attention_mask is not None:
        length = int(sum(_as_list(attention_mask)))
        ids, labs = ids[:length], labs[:length]
    assert len(ids) == len(labs), "input_ids and labels have different lengths"

    active = [i for i, label in enumerate(labs) if label != IGNORE_INDEX]
    masked = len(labs) - len(active)
    assert masked > 0, "Prompt tokens were not masked to -100!"
    assert active, "No unmasked labels detected for training!"
    first, last = active[0], active[-1]
    assert active == list(range(first, last + 1)), "Active labels are not one contiguous completion span"
    assert all(labs[i] == IGNORE_INDEX for i in range(first)), "Prompt region has active labels"
    assert all(labs[i] == ids[i] for i in active), "Active labels do not match input_ids"

    completion = tokenizer.decode([ids[i] for i in active])
    assert completion.lstrip().startswith("<think>"), f"Completion does not start with <think>: {completion[:40]!r}"

    eos_id = tokenizer.convert_tokens_to_ids(eos_token)
    eos_positions = [i for i in active if ids[i] == eos_id]
    assert eos_positions, f"{eos_token} is missing or masked in the labels"
    eos_pos = eos_positions[-1]
    assert eos_pos == last, f"Active labels continue past the final {eos_token}"
    before_eos = tokenizer.decode(ids[first:eos_pos])
    assert before_eos.endswith(answer_close), f"{eos_token} does not directly follow {answer_close}"

    return {
        "num_tokens": len(ids),
        "num_masked": masked,
        "num_active": len(active),
        "completion_start": first,
        "eos_position": eos_pos,
        "completion_head": completion[:80],
        "completion_tail": tokenizer.decode(ids[max(first, eos_pos - 6) : eos_pos + 1]),
    }


def audit_batch(batch: dict[str, Any], tokenizer, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Audit every row of a collated dataloader batch (`input_ids`, `labels`, optional `attention_mask`)."""
    input_ids = _as_list(batch["input_ids"])
    labels = _as_list(batch["labels"])
    masks = _as_list(batch["attention_mask"]) if batch.get("attention_mask") is not None else None
    rows = range(len(input_ids) if max_rows is None else min(max_rows, len(input_ids)))
    return [audit_example(input_ids[r], labels[r], tokenizer, attention_mask=masks[r] if masks else None) for r in rows]
