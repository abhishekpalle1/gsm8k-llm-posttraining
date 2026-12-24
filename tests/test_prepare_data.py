import json
import random

import pytest

from src.data import prepare_data
from src.data.prepare_data import SYSTEM_PROMPT, clean_reasoning, extract_gold_answer, parse_record


class FakeDataset:
    """Minimal stand-in for `datasets.Dataset` (shuffle / select / len / iter)."""

    def __init__(self, rows, shuffle_seeds=None):
        self.rows = list(rows)
        self.shuffle_seeds = shuffle_seeds if shuffle_seeds is not None else []

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def shuffle(self, seed):
        self.shuffle_seeds.append(seed)
        rows = self.rows[:]
        random.Random(seed).shuffle(rows)
        return FakeDataset(rows, self.shuffle_seeds)

    def select(self, indices):
        return FakeDataset([self.rows[i] for i in indices], self.shuffle_seeds)


def _fake_row(i: int, split: str) -> dict[str, str]:
    value = 1000 + i
    return {
        "question": f"{split} question {i}: what is {value} + 0?",
        "answer": f"Add zero: <<{value}+0={value}>>{value}.\n#### {value:,}",
    }


@pytest.fixture
def fake_loader():
    train = FakeDataset(_fake_row(i, "train") for i in range(7473))
    test = FakeDataset(_fake_row(i, "test") for i in range(1319))
    return lambda: {"train": train, "test": test}


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _question(record):
    messages = record.get("messages") or record["prompt"]
    return next(m["content"] for m in messages if m["role"] == "user")


def test_clean_reasoning_strips_calculator_markers(raw_gsm8k_row):
    cleaned = clean_reasoning(raw_gsm8k_row["answer"])
    assert "<<" not in cleaned and ">>" not in cleaned and "####" not in cleaned
    assert cleaned.endswith("so she drank 42 ounces.")


@pytest.mark.parametrize(
    ("answer", "gold"),
    [("... #### 42", "42"), ("... ####  1,234 ", "1234"), ("... #### -5", "-5"), ("... #### 2,500.5", "2500.5")],
)
def test_extract_gold_answer_normalizes(answer, gold):
    assert extract_gold_answer(answer) == gold


def test_extract_gold_answer_requires_delimiter():
    with pytest.raises(ValueError):
        extract_gold_answer("no delimiter here")


def test_parse_record_builds_sft_and_grpo_schemas(raw_gsm8k_row):
    sft, grpo = parse_record(raw_gsm8k_row)
    assert [m["role"] for m in sft["messages"]] == ["system", "user", "assistant"]
    assert sft["messages"][0]["content"] == SYSTEM_PROMPT == grpo["prompt"][0]["content"]
    assert sft["messages"][:2] == grpo["prompt"]
    assistant = sft["messages"][2]["content"]
    assert assistant.startswith("<think>\nThe ratio parts total 20 parts.")
    assert assistant.endswith("\n</think>\n<answer>42</answer>")
    assert grpo == {"prompt": grpo["prompt"], "gold_answer": "42"}


def test_prepare_dataset_writes_disjoint_seeded_splits(tmp_path, fake_loader):
    out = tmp_path / "processed"
    ledger = prepare_data.prepare_dataset(out, seed=42, raw_dir=tmp_path / "raw", dataset_loader=fake_loader)

    expected = {"val": 300, "sft_train": 2000, "grpo_train": 5173, "test": 1319}
    assert ledger["counts"] == expected
    splits = {name: _read(out / f"{name}.jsonl") for name in expected}
    assert {name: len(rows) for name, rows in splits.items()} == expected
    assert fake_loader()["train"].shuffle_seeds == [42]

    questions = {name: {_question(r) for r in rows} for name, rows in splits.items()}
    assert not questions["val"] & questions["sft_train"]
    assert not questions["val"] & questions["grpo_train"]
    assert not questions["sft_train"] & questions["grpo_train"]
    assert len(questions["val"] | questions["sft_train"] | questions["grpo_train"]) == 7473

    shuffled = fake_loader()["train"].rows[:]
    random.Random(42).shuffle(shuffled)
    assert [_question(r) for r in splits["val"]] == [row["question"] for row in shuffled[:300]]
    expected_test = [f"test question {i}: what is {1000 + i} + 0?" for i in range(1319)]
    assert [_question(r) for r in splits["test"]] == expected_test

    assert set(splits["sft_train"][0]) == {"messages"}
    for name in ("val", "grpo_train", "test"):
        assert set(splits[name][0]) == {"prompt", "gold_answer"}
        assert all("," not in r["gold_answer"] for r in splits[name])
    assert (tmp_path / "raw" / "train.jsonl").exists() and (out / "split_ledger.json").exists()
