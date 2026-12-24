"""Model loading and batched chat generation (HF `generate`, no vLLM).

Import this module only after `src.utils.runtime.configure_mps_env()` has run.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def load_model_and_tokenizer(
    model_path: str,
    adapters: Sequence[str] = (),
    dtype: torch.dtype | None = None,
    device: str = "cpu",
    tokenizer_path: str | None = None,
    merge_adapters: bool = True,
):
    """Load a causal LM, sequentially merging any LoRA adapters (e.g. SFT then GRPO) into it.

    With `merge_adapters=False` a single adapter is kept as an unmerged PeftModel (merge sanity checks).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    if adapters:
        from peft import PeftModel

        if not merge_adapters:
            if len(adapters) != 1:
                raise ValueError("merge_adapters=False supports exactly one adapter")
            model = PeftModel.from_pretrained(model, adapters[0])
        else:
            for adapter in adapters:
                model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.to(device)
    model.eval()
    return model, tokenizer


def eos_token_ids(model, tokenizer) -> list[int]:
    ids: set[int] = set()
    configured = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(configured, int):
        ids.add(configured)
    elif configured:
        ids.update(configured)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end != tokenizer.unk_token_id:
        ids.add(im_end)
    return sorted(ids)


def _finalize(token_ids: list[int], eos_ids: set[int], max_new_tokens: int, tokenizer) -> dict[str, Any]:
    stop = next((i for i, t in enumerate(token_ids) if t in eos_ids), None)
    kept = token_ids if stop is None else token_ids[:stop]
    return {
        "text": tokenizer.decode(kept, skip_special_tokens=True),
        "num_tokens": len(kept),
        "clipped": stop is None and len(token_ids) >= max_new_tokens,
    }


@torch.inference_mode()
def generate_completions(
    model,
    tokenizer,
    prompts: Sequence[list[dict[str, str]]],
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
    batch_size: int = 8,
    device: str = "cpu",
) -> list[list[dict[str, Any]]]:
    """Return, per prompt, `num_return_sequences` dicts with `text`, `num_tokens` and `clipped`.

    `temperature == 0` is pure greedy decoding; otherwise plain temperature sampling (top_p=1, top_k off,
    no repetition penalty) so Pass@k is not shaped by the checkpoint's default generation_config.
    """
    from transformers import GenerationConfig

    eos_ids = eos_token_ids(model, tokenizer)
    sampling = temperature > 0
    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=sampling,
        temperature=temperature if sampling else 1.0,
        top_p=1.0,
        top_k=0 if sampling else 50,
        repetition_penalty=1.0,
        num_return_sequences=num_return_sequences,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
    )

    texts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    eos_set = set(eos_ids)
    results: list[list[dict[str, Any]]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        output = model.generate(**enc, generation_config=gen_config)
        new_tokens = output[:, enc["input_ids"].shape[1] :].tolist()
        for i in range(len(chunk)):
            group = new_tokens[i * num_return_sequences : (i + 1) * num_return_sequences]
            results.append([_finalize(ids, eos_set, max_new_tokens, tokenizer) for ids in group])
    return results
