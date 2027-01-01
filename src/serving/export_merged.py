"""Export a standalone merged checkpoint for `vllm serve`: (merged) base weights + LoRA adapter(s) -> one directory.

    # Iteration 2 final model (RFT -> GRPO v1)
    uv run python -m src.serving.export_merged \
        --base ./checkpoints/qwen-gsm8k-rft-merged --adapter ./checkpoints/qwen-gsm8k-rft-grpo \
        --output-dir ./checkpoints/qwen-gsm8k-final-merged

    # validate paths / print the plan without loading torch
    uv run python -m src.serving.export_merged --dry-run

Adapters are merged in order (repeat --adapter) in float32 on CPU, then cast to --dtype (default bfloat16) and saved
as safetensors together with the tokenizer and a `serving_export.json` lineage manifest. An existing non-empty
--output-dir is never touched unless --overwrite is passed; even then the new export is written to a temporary
sibling and only swapped in after it was saved successfully.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.utils.io import write_json

DEFAULT_BASE = "./checkpoints/qwen-gsm8k-rft-merged"
DEFAULT_ADAPTER = "./checkpoints/qwen-gsm8k-rft-grpo"
DEFAULT_OUTPUT = "./checkpoints/qwen-gsm8k-final-merged"
MANIFEST_NAME = "serving_export.json"
WEIGHT_PATTERNS = ("*.safetensors", "config.json", "generation_config.json")
TOKENIZER_PATTERNS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)
HUB_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


class ExportError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_dir(path: str | Path, patterns: tuple[str, ...]) -> dict[str, Any] | None:
    """sha256 over (file name, file sha256) of the matching files; `None` if the directory or files are missing."""
    root = Path(path)
    if not root.is_dir():
        return None
    files = sorted({f for pattern in patterns for f in root.glob(pattern) if f.is_file()})
    if not files:
        return None
    combined = hashlib.sha256()
    per_file = {}
    for f in files:
        file_hash = _sha256_file(f)
        per_file[f.name] = file_hash
        combined.update(f.name.encode())
        combined.update(file_hash.encode())
    return {"sha256": combined.hexdigest(), "files": per_file}


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def validate_export_paths(
    base: str, adapters: list[str], output_dir: str | Path, overwrite: bool = False, tokenizer: str | None = None
) -> Path:
    """Fail fast (before any model loading) on missing inputs or an unsafe --output-dir."""
    output = Path(output_dir).resolve()
    if not adapters:
        raise ExportError("at least one --adapter is required")
    if not Path(base).exists() and not HUB_ID_RE.match(base):
        raise ExportError(f"--base {base!r} does not exist")
    for adapter in adapters:
        if not (Path(adapter) / "adapter_config.json").is_file():
            raise ExportError(f"--adapter {adapter!r} has no adapter_config.json")
    for source in [base, *adapters, *([tokenizer] if tokenizer else [])]:
        src = Path(source)
        if src.exists() and (_is_within(output, src.resolve()) or _is_within(src.resolve(), output)):
            raise ExportError(f"--output-dir {output} overlaps input {source!r}; refusing to export there")
    if output.exists():
        if not output.is_dir():
            raise ExportError(f"--output-dir {output} exists and is not a directory")
        if any(output.iterdir()) and not overwrite:
            raise ExportError(f"--output-dir {output} already exists and is not empty; pass --overwrite to replace it")
    return output


def _adapter_lineage(adapter: str) -> dict[str, Any]:
    import json

    with open(Path(adapter) / "adapter_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    return {
        "path": adapter,
        "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        "peft_type": cfg.get("peft_type"),
        "r": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "adapter_weights": fingerprint_dir(adapter, ("adapter_model.safetensors", "adapter_model.bin")),
    }


def export_merged(
    base: str,
    adapters: list[str],
    output_dir: str | Path,
    dtype: str = "bfloat16",
    overwrite: bool = False,
    tokenizer: str | None = None,
) -> dict[str, Any]:
    output = validate_export_paths(base, adapters, output_dir, overwrite=overwrite, tokenizer=tokenizer)

    from src.utils.runtime import configure_mps_env

    configure_mps_env()
    import peft
    import torch
    import transformers

    from src.evaluation.generation import load_model_and_tokenizer
    from src.utils.runtime import resolve_dtype

    save_dtype = resolve_dtype(dtype)
    print(f"[export] merging {adapters} into {base} (float32, cpu) -> {output} ({dtype})")
    model, tok = load_model_and_tokenizer(
        base, adapters, dtype=torch.float32, device="cpu", tokenizer_path=tokenizer, merge_adapters=True
    )
    model = model.to(dtype=save_dtype)

    tmp = output.parent / f".{output.name}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        manifest = {
            "created_at": datetime.now(UTC).isoformat(),
            "base": base,
            "base_weights": fingerprint_dir(base, WEIGHT_PATTERNS),
            "adapters": [_adapter_lineage(a) for a in adapters],
            "tokenizer_source": tokenizer or base,
            "merge_dtype": "float32",
            "saved_dtype": str(save_dtype).replace("torch.", ""),
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "weights": fingerprint_dir(tmp, WEIGHT_PATTERNS),
            "tokenizer": fingerprint_dir(tmp, TOKENIZER_PATTERNS),
        }
        write_json(manifest, tmp / MANIFEST_NAME)
        if output.exists():
            backup = output.parent / f".{output.name}.old-{os.getpid()}"
            output.rename(backup)
            tmp.rename(output)
            shutil.rmtree(backup)
        else:
            tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"[export] wrote {output} (weights sha256={manifest['weights']['sha256'][:12]}...)")
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=DEFAULT_BASE, help="Merged base weights (local dir or HF id).")
    p.add_argument(
        "--adapter", action="append", default=None, help=f"LoRA adapter; repeatable (default {DEFAULT_ADAPTER})."
    )
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    p.add_argument("--tokenizer", default=None, help="Tokenizer source (default: --base).")
    p.add_argument(
        "--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"], help="Saved weight dtype."
    )
    p.add_argument("--overwrite", action="store_true", help="Replace an existing non-empty --output-dir.")
    p.add_argument("--dry-run", action="store_true", help="Validate paths and print the plan without loading models.")
    args = p.parse_args(argv)
    adapters = args.adapter or [DEFAULT_ADAPTER]
    try:
        if args.dry_run:
            output = validate_export_paths(args.base, adapters, args.output_dir, args.overwrite, args.tokenizer)
            print(f"[export] dry run OK: {args.base} + {adapters} -> {output} ({args.dtype})")
            return
        export_merged(args.base, adapters, args.output_dir, args.dtype, args.overwrite, args.tokenizer)
    except ExportError as exc:
        print(f"[export] ERROR: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
