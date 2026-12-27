import json

import pytest

from src.data import build_rft_data as rft
from src.data.prepare_data import SYSTEM_PROMPT, build_prompt, parse_record
from src.training.sft_audit import audit_example, tokenize_sft_example

RIGHT = "<think>\n7 + 13 = 20 parts; 7/20 * 120 = 42.\n</think>\n<answer>42</answer>"
RIGHT_ALT = "<think>\n120 / 20 = 6 per part; 6 * 7 = 42.\n</think>\n<answer>42</answer>"
WRONG = "<think>\n6 * 6 = 36.\n</think>\n<answer>36</answer>"


def _c(text: str, clipped: bool = False) -> dict:
    return {"text": text, "num_tokens": len(text), "clipped": clipped}


@pytest.fixture
def example(raw_gsm8k_row):
    return rft.load_examples([parse_record(raw_gsm8k_row)[0]])[0]


@pytest.mark.parametrize(
    ("completion", "kept"),
    [
        (_c(RIGHT), True),
        (_c("\n" + RIGHT + "\n"), True),
        (_c(RIGHT + " Hope this helps!"), False),
        (_c("<think>a</think><think>b</think><answer>42</answer>"), False),
        (_c("The answer is 42."), False),
        (_c(WRONG), False),
        (_c(RIGHT, clipped=True), False),
    ],
)
def test_winner_filter_requires_valid_xml_right_answer_and_eos(completion, kept):
    assert rft.is_strict_winner(completion, "42") is kept
    assert len(rft.select_winners([completion], "42", max_per_prompt=1)) == int(kept)


@pytest.mark.parametrize(("cap", "expected"), [(1, [RIGHT]), (2, [RIGHT, RIGHT_ALT]), (5, [RIGHT, RIGHT_ALT])])
def test_max_per_prompt_cap_keeps_first_distinct_winners(cap, expected):
    group = [_c(WRONG), _c(RIGHT), _c(RIGHT + "\n"), _c(RIGHT_ALT)]
    assert [w["text"] for w in rft.select_winners(group, "42", max_per_prompt=cap)] == expected


def test_build_rft_rows_caps_and_counts(example):
    groups = {example["question"]: [_c(RIGHT), _c(RIGHT_ALT), _c(WRONG), _c(RIGHT + " extra")]}

    def generate(prompts):
        return [groups[p[-1]["content"]] for p in prompts]

    rows, stats = rft.build_rft_rows([example], generate, max_per_prompt=1, batch_size=8)
    assert [r["messages"][-1]["content"] for r in rows] == [RIGHT]
    assert stats["total_samples"] == 4
    assert stats["valid_format_samples"] == 3
    assert stats["strict_correct_samples"] == 2
    assert stats["prompts_with_winner"] == 1
    assert stats["coverage_strict_pass_at_k"] == 1.0
    with pytest.raises(ValueError):
        rft.build_rft_rows([example], generate, max_per_prompt=0, batch_size=8)


def test_load_examples_accepts_sft_and_prompt_rows(raw_gsm8k_row):
    sft_row, prompt_row = parse_record(raw_gsm8k_row)
    from_sft, from_prompt = rft.load_examples([sft_row, prompt_row])
    assert from_sft["gold_answer"] == from_prompt["gold_answer"] == "42"
    assert from_sft["prompt"] == from_prompt["prompt"] == build_prompt(raw_gsm8k_row["question"])
    assert from_sft["reference_completion"] == sft_row["messages"][-1]["content"]
    assert from_prompt["reference_completion"] is None
    with pytest.raises(ValueError):
        rft.load_examples([{"prompt": prompt_row["prompt"]}])


def test_cli_writes_sft_messages_rows_and_summary(tmp_path, monkeypatch, raw_gsm8k_row, fake_tokenizer):
    sft_row, _ = parse_record(raw_gsm8k_row)
    other = {"prompt": build_prompt("What is 3 + 4?"), "gold_answer": "7"}
    unsolved = {"prompt": build_prompt("What is 2 + 2?"), "gold_answer": "4"}
    data = tmp_path / "in.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in (sft_row, other, unsolved)) + "\n", encoding="utf-8")
    seven = "<think>\n3 + 4 = 7\n</think>\n<answer>7</answer>"
    groups = {
        raw_gsm8k_row["question"].strip(): [_c(WRONG), _c(RIGHT), _c(RIGHT_ALT), _c(RIGHT)],
        "What is 3 + 4?": [_c(seven + " done"), _c(" " + seven), _c(seven), _c(WRONG)],
        "What is 2 + 2?": [_c(WRONG)] * 4,
    }
    calls = []

    def fake_generate(prompts):
        calls.append(len(prompts))
        return [groups[p[-1]["content"]] for p in prompts]

    monkeypatch.setattr(rft, "_load_model", lambda args: (None, fake_tokenizer, "cpu", "float32"))
    monkeypatch.setattr(rft, "_make_generate_fn", lambda model, tok, args, device: fake_generate)

    out, summary_path = tmp_path / "rft.jsonl", tmp_path / "rft_summary.json"
    summary = rft.main(
        [
            "--data", str(data),
            "--output", str(out),
            "--summary", str(summary_path),
            "--baseline-summary", "",
            "--batch-size", "2",
        ]
    )  # fmt: skip

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert calls == [2, 1]
    assert len(rows) == 2
    for row in rows:
        assert list(row) == ["messages"]
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][0]["content"] == SYSTEM_PROMPT
        features = tokenize_sft_example(row["messages"], fake_tokenizer)
        audit_example(features["input_ids"], features["labels"], fake_tokenizer)
    assert [r["messages"][-1]["content"] for r in rows] == [RIGHT, seven]

    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert summary["counts"]["num_prompts"] == 3
    assert summary["counts"]["prompts_with_winner"] == 2
    assert summary["counts"]["rows_written"] == 2
    assert summary["counts"]["total_samples"] == 12
    assert summary["rates"]["coverage_strict_pass_at_k"] == pytest.approx(2 / 3)
    # The " " + seven winner keeps its generated token count; only the stored text is stripped.
    expected_mean = (len(RIGHT) + len(" " + seven)) / 2
    assert summary["lengths_tokens"]["mean_winner_tokens"] == pytest.approx(expected_mean, abs=0.01)
    assert summary["lengths_tokens"]["mean_reference_target_tokens"] == len(sft_row["messages"][-1]["content"])
    assert summary["run"]["device"] == "cpu"
    assert summary["run"]["max_per_prompt"] == 1
