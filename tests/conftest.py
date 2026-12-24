"""Offline test fixtures: no Hugging Face Hub, dataset, or model downloads are ever triggered."""

from __future__ import annotations

import os
import re

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
_SPECIAL_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")
_CHAR_OFFSET = 1000


class FakeChatTokenizer:
    """Character-level stand-in for the Qwen2.5 ChatML tokenizer (special tokens are single ids)."""

    eos_token = "<|im_end|>"
    pad_token = "<|endoftext|>"

    def __init__(self) -> None:
        self._special_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self._id_to_special = {i: tok for tok, i in self._special_to_id.items()}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert not tokenize, "tests only use text rendering"
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in _SPECIAL_RE.split(text):
            if piece in self._special_to_id:
                ids.append(self._special_to_id[piece])
            else:
                ids.extend(ord(ch) + _CHAR_OFFSET for ch in piece)
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if i in self._id_to_special:
                if not skip_special_tokens:
                    out.append(self._id_to_special[i])
            else:
                out.append(chr(i - _CHAR_OFFSET))
        return "".join(out)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special_to_id[token]

    @property
    def pad_token_id(self) -> int:
        return self._special_to_id[self.pad_token]


@pytest.fixture
def fake_tokenizer() -> FakeChatTokenizer:
    return FakeChatTokenizer()


@pytest.fixture
def raw_gsm8k_row() -> dict[str, str]:
    return {
        "question": "Katy drinks coffee in a ratio of 7 parts hot brew to 13 parts iced brew. If she consumed "
        "120 ounces total, how many ounces of hot brew did she drink?",
        "answer": "The ratio parts total <<7+13=20>>20 parts. Hot brew is 7/20 of the total, so she drank "
        "<<7/20*120=42>>42 ounces. #### 42",
    }
