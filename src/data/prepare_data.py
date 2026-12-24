"""Phase 1: build the deterministic GSM8K split ledger.

    uv run python -m src.data.prepare_data            # -> data/processed/{val,sft_train,grpo_train,test}.jsonl

Shuffled `train` (seed=42) is sliced into disjoint partitions:
    val.jsonl        [0:300]      (300)   prompt + gold_answer
    sft_train.jsonl  [300:2300]   (2000)  {"messages": [system, user, assistant]}
    grpo_train.jsonl [2300:7473]  (5173)  {"prompt": [system, user], "gold_answer": ...}
`test` (1319) is kept untouched and only used for final evaluation.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.utils.io import write_json, write_jsonl

DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
SEED = 42

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put your reasoning inside <think></think> tags "
    "and only the final numeric answer inside <answer></answer> tags."
)

VAL_RANGE = (0, 300)
SFT_RANGE = (300, 2300)
GRPO_START = 2300
EXPECTED_TRAIN_ROWS = 7473
EXPECTED_TEST_ROWS = 1319

_CALCULATOR_MARKER = re.compile(r"<<.*?>>")


def clean_reasoning(answer: str) -> str:
    """Reasoning text before `####` with `<<expr=res>>` calculator markers removed."""
    thought = answer.split("####")[0]
    return _CALCULATOR_MARKER.sub("", thought).strip()


def extract_gold_answer(answer: str) -> str:
    """Canonical gold answer: text after `####`, whitespace and thousands separators removed."""
    if "####" not in answer:
        raise ValueError(f"GSM8K answer has no '####' delimiter: {answer[-80:]!r}")
    return answer.split("####")[-1].replace(",", "").strip()


def build_prompt(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


def parse_record(example: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(sft_record, prompt_record)` for one raw GSM8K row."""
    gold = extract_gold_answer(example["answer"])
    assistant_content = f"<think>\n{clean_reasoning(example['answer'])}\n</think>\n<answer>{gold}</answer>"
    prompt = build_prompt(example["question"])
    sft_record = {"messages": [*prompt, {"role": "assistant", "content": assistant_content}]}
    prompt_record = {"prompt": prompt, "gold_answer": gold}
    return sft_record, prompt_record


def _load_gsm8k():
    from datasets import load_dataset

    return load_dataset(DATASET_ID, DATASET_CONFIG)


def prepare_dataset(
    output_dir: str | Path = "data/processed",
    seed: int = SEED,
    raw_dir: str | Path | None = "data/raw",
    dataset_loader: Callable[[], Any] = _load_gsm8k,
) -> dict[str, Any]:
    """Write the four processed splits and return the split ledger."""
    out_path = Path(output_dir)
    dataset = dataset_loader()
    raw_train, test_data = dataset["train"], dataset["test"]

    if raw_dir is not None:
        for name, split in (("train", raw_train), ("test", test_data)):
            rows = ({"question": ex["question"], "answer": ex["answer"]} for ex in split)
            write_jsonl(rows, Path(raw_dir) / f"{name}.jsonl")

    train_data = raw_train.shuffle(seed=seed)
    n_train = len(train_data)
    if n_train != EXPECTED_TRAIN_ROWS or len(test_data) != EXPECTED_TEST_ROWS:
        print(
            f"[prepare_data] WARNING: expected {EXPECTED_TRAIN_ROWS}/{EXPECTED_TEST_ROWS} train/test rows, "
            f"got {n_train}/{len(test_data)}."
        )

    val_split = train_data.select(range(*VAL_RANGE))
    sft_split = train_data.select(range(*SFT_RANGE))
    grpo_split = train_data.select(range(GRPO_START, n_train))

    splits = {
        "val": [parse_record(ex)[1] for ex in val_split],
        "sft_train": [parse_record(ex)[0] for ex in sft_split],
        "grpo_train": [parse_record(ex)[1] for ex in grpo_split],
        "test": [parse_record(ex)[1] for ex in test_data],
    }

    questions = {name: {_question_of(r) for r in records} for name, records in splits.items() if name != "test"}
    names = list(questions)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = questions[a] & questions[b]
            if overlap:
                raise AssertionError(f"Split leakage between {a} and {b}: {len(overlap)} shared questions")

    for name, records in splits.items():
        write_jsonl(records, out_path / f"{name}.jsonl")

    ledger = {
        "dataset": f"{DATASET_ID}:{DATASET_CONFIG}",
        "seed": seed,
        "system_prompt": SYSTEM_PROMPT,
        "ranges": {
            "val": list(VAL_RANGE),
            "sft_train": list(SFT_RANGE),
            "grpo_train": [GRPO_START, n_train],
            "test": "dataset['test'] (untouched)",
        },
        "counts": {name: len(records) for name, records in splits.items()},
    }
    write_json(ledger, out_path / "split_ledger.json")
    return ledger


def _question_of(record: dict[str, Any]) -> str:
    messages = record.get("messages") or record["prompt"]
    return next(m["content"] for m in messages if m["role"] == "user")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--raw-dir", default="data/raw", help="Where to snapshot raw rows ('' to skip).")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    ledger = prepare_dataset(args.output_dir, seed=args.seed, raw_dir=args.raw_dir or None)
    for name, count in ledger["counts"].items():
        print(f"{name:>10}: {count} rows -> {Path(args.output_dir) / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
