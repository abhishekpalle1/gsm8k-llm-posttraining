import pytest

from src.data.prepare_data import parse_record
from src.training.sft_audit import IGNORE_INDEX, audit_batch, audit_example, tokenize_sft_example


@pytest.fixture
def sft_messages(raw_gsm8k_row):
    return parse_record(raw_gsm8k_row)[0]["messages"]


def test_tokenize_masks_prompt_and_keeps_eos_active(sft_messages, fake_tokenizer):
    features = tokenize_sft_example(sft_messages, fake_tokenizer)
    ids, labels = features["input_ids"], features["labels"]
    prompt_text = fake_tokenizer.apply_chat_template(sft_messages[:2], add_generation_prompt=True)
    n_prompt = len(fake_tokenizer.encode(prompt_text))

    assert labels[:n_prompt] == [IGNORE_INDEX] * n_prompt
    active = [i for i, label in zip(ids, labels, strict=True) if label != IGNORE_INDEX]
    assert fake_tokenizer.decode(active) == sft_messages[2]["content"] + "<|im_end|>"
    assert labels[-1] == ids[-1] == fake_tokenizer.convert_tokens_to_ids("<|im_end|>")

    report = audit_example(ids, labels, fake_tokenizer)
    assert report["num_masked"] == n_prompt
    assert report["eos_position"] == len(ids) - 1


def test_tokenize_requires_assistant_target(sft_messages, fake_tokenizer):
    with pytest.raises(ValueError):
        tokenize_sft_example(sft_messages[:2], fake_tokenizer)


def test_audit_rejects_unmasked_prompt(sft_messages, fake_tokenizer):
    ids = tokenize_sft_example(sft_messages, fake_tokenizer)["input_ids"]
    with pytest.raises(AssertionError, match="not masked"):
        audit_example(ids, list(ids), fake_tokenizer)


def test_audit_rejects_masked_eos(sft_messages, fake_tokenizer):
    features = tokenize_sft_example(sft_messages, fake_tokenizer)
    labels = features["labels"][:-1] + [IGNORE_INDEX]
    with pytest.raises(AssertionError, match="<\\|im_end\\|>"):
        audit_example(features["input_ids"], labels, fake_tokenizer)


def test_audit_rejects_truncated_eos(sft_messages, fake_tokenizer):
    features = tokenize_sft_example(sft_messages, fake_tokenizer)
    with pytest.raises(AssertionError, match="<\\|im_end\\|>"):
        audit_example(features["input_ids"][:-1], features["labels"][:-1], fake_tokenizer)


def test_audit_rejects_eos_not_after_answer(sft_messages, fake_tokenizer):
    messages = [*sft_messages[:2], {"role": "assistant", "content": sft_messages[2]["content"] + " Done."}]
    features = tokenize_sft_example(messages, fake_tokenizer)
    with pytest.raises(AssertionError, match="directly follow"):
        audit_example(features["input_ids"], features["labels"], fake_tokenizer)


def test_audit_batch_handles_right_padding(raw_gsm8k_row, fake_tokenizer):
    short_row = {"question": "What is 2 + 2?", "answer": "2 + 2 = <<2+2=4>>4.\n#### 4"}
    rows = [tokenize_sft_example(parse_record(r)[0]["messages"], fake_tokenizer) for r in (raw_gsm8k_row, short_row)]
    width = max(len(r["input_ids"]) for r in rows)
    pad_id = fake_tokenizer.pad_token_id
    batch = {
        "input_ids": [r["input_ids"] + [pad_id] * (width - len(r["input_ids"])) for r in rows],
        "labels": [r["labels"] + [IGNORE_INDEX] * (width - len(r["labels"])) for r in rows],
        "attention_mask": [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows],
    }
    reports = audit_batch(batch, fake_tokenizer)
    assert len(reports) == 2
    assert reports[1]["num_tokens"] == len(rows[1]["input_ids"]) < width
